"""Tests for label-free scoring, the call contract and the generated module."""

import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from code_handoff import (
    SPECS,
    build,
    check,
    consistency,
    evaluate,
    load_calls,
    unique_fix,
)
from novelty import Novelty, learn_cutoff, rank_methods, review_weights


class NoveltyTests(unittest.TestCase):
    def test_neighbor_distance(self):
        # Reference directions are symmetric about zero.
        model = Novelty([[1, 0], [-1, 0]], k=1)
        np.testing.assert_allclose(model.score([[2, 0], [0, 1]]), [0, 1])

    def test_single_row_and_batch_match(self):
        rng = np.random.default_rng(5)
        ref = rng.normal(size=(24, 8))
        x = rng.normal(size=(5, 8))
        model = Novelty(ref)
        self.assertAlmostEqual(model.score(x[:1])[0], model.score(x)[0])
        self.assertTrue(np.isfinite(learn_cutoff(ref, np.arange(24) // 4)))
        with self.assertRaises(ValueError):
            model.score(np.zeros((1, 9)))

    def test_ties_are_shared(self):
        np.testing.assert_allclose(
            review_weights(np.array([2, 1, 1, 0]), 2), [1, 0.5, 0.5, 0]
        )

    def test_predictions_do_not_require_keys(self):
        ref = np.eye(8)
        result = rank_methods(ref, ref[:2], np.array([[1, 0], [2, 0]]))
        self.assertGreater(result["confidence"][0], result["confidence"][1])
        self.assertTrue(np.isfinite(result["novelty"]).all())


class CallTests(unittest.TestCase):
    def test_position_bias_without_answer_key(self):
        with patch("code_handoff.check", side_effect=AssertionError):
            self.assertEqual(consistency([2, 2, 2, 2]), (1, 0))
            self.assertEqual(consistency([3, 0, 1, 2]), (0, 1))

    def test_saved_handoffs_in_both_directions(self):
        for model, novelty, confidence, repairs in [
            ("qwen", (9, 4), (8, 1), 16),
            ("smol", (8, 3), (6, 2), 21),
        ]:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as directory:
                data = load_calls(Path(__file__).with_name(f"calls-{model}.npz"))
                output = Path(directory) / "module.py"
                with self.assertRaisesRegex(ValueError, "Stopped"):
                    build(data, output)
                self.assertFalse(output.exists())
                with contextlib.redirect_stdout(io.StringIO()) as log:
                    results = evaluate(data)
                    build(data, output, repair=True)
                self.assertEqual(results["novelty"], novelty)
                self.assertEqual(results["confidence"], confidence)
                self.assertIn(f"after {repairs} repairs", log.getvalue())
                self.assertTrue(output.is_file())

    def test_balanced_and_unique_checks(self):
        for i in range(0, len(SPECS) * 4, 4):
            self.assertEqual(
                sorted(unique_fix(j) for j in range(i, i + 4)), list(range(4))
            )
            self.assertEqual(
                {check(i, c) for c in range(4)},
                {"pass", "behavior mismatch", "missing function", "signature mismatch"},
            )

    def test_repair_refuses_ambiguity(self):
        with (
            patch("code_handoff.check", return_value="pass"),
            self.assertRaisesRegex(ValueError, "Manual review"),
        ):
            unique_fix(0)

    def test_stop_without_partial_output_and_repair(self):
        data = {"review": np.eye(4)[[(unique_fix(i) + 1) % 4 for i in range(96)]]}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "adapters.py"
            with self.assertRaisesRegex(ValueError, "Stopped"):
                build(data, output)
            self.assertFalse(output.exists())
            with contextlib.redirect_stdout(io.StringIO()):
                build(data, output, repair=True)
            with self.assertRaisesRegex(ValueError, "fresh"):
                build(data, output, repair=True)
            spec = importlib.util.spec_from_file_location("adapters", output)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            for name, _, *examples in SPECS:
                adapter = getattr(module, "call_" + name.replace(".", "_"))
                for x, y, expected in examples:
                    self.assertEqual(adapter(x, y), expected)
