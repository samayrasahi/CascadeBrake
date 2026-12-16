import contextlib
import io
import unittest

import numpy as np

from analysis_probe import evaluate, fit, load_run, review_mask, switches
from experiment import cases


class Tests(unittest.TestCase):
    def test_answers(self):
        import ast

        for family, code, options, truth in cases(100):
            expr = code[6:-1]
            if family == "sum":
                result = sum(map(int, expr.split("+")))
            else:
                result = ast.literal_eval(expr[:-3])[int(expr[-2])]
            self.assertEqual(options[truth], result)
            self.assertNotEqual(options[1 - truth], result)

    def test_probe(self):
        x = np.array([[-1.0, 2], [-2, 2], [1, 2], [2, 2]])
        w, b = fit(x, np.array([0, 0, 1, 1]))
        self.assertEqual((x @ w + b > 0).tolist(), [False, False, True, True])

    def test_labels(self):
        # harmful switch, pre-existing error, correct agreement, disagreement
        d = {
            "family": ["list"] * 4 + ["string"] * 4,
            "truth": [0] * 8,
            "solo": [0, 1, 0, 0] * 2,
            "peer": [1, 1, 0, 1] * 2,
            "answer": [1, 1, 0, 0] * 2,
            "margin": [1, 2, 3, 4] * 2,
            "x": [[1.0], [0.0], [0.0], [0.0]] * 2,
        }
        with contextlib.redirect_stdout(io.StringIO()) as log:
            evaluate({k: np.array(v) for k, v in d.items()})
        self.assertIn("[(1, 3), (1, 3)]", log.getvalue())
        self.assertIn("probe: review 1/3, catch 1/1", log.getvalue())

    def test_published_runs(self):
        for path, count, agreed, harmful, helpful in [
            ("traces.npz", 300, 0, 0, 0),
            ("team.npz", 90, 95, 3, 2),
        ]:
            data = load_run(path)
            self.assertEqual(data["x"].shape, (2 * count, 896))
            self.assertEqual(data["solo"].sum(), 0)
            self.assertEqual(
                tuple(int(m.sum()) for m in switches(data)), (agreed, harmful, helpful)
            )

    def test_invalid_pair(self):
        import tempfile
        from pathlib import Path

        data = load_run("team.npz")
        data["solo"][1] = 1
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.npz"
            np.savez(path, **data)
            with self.assertRaisesRegex(ValueError, "Pair mismatch"):
                load_run(path)

    def test_tied_scores(self):
        self.assertEqual(
            review_mask(np.array([1.0, 2.0, 2.0])).tolist(), [False, True, True]
        )

    def test_insufficient_labels(self):
        with contextlib.redirect_stdout(io.StringIO()) as log:
            evaluate(load_run("team.npz"))
        self.assertIn("Comparison skipped", log.getvalue())

    def test_archive_rejects_unexpected_arrays_and_object_data(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.npz"
            data = load_run("team.npz")
            np.savez(path, **data, extra=1)
            with self.assertRaisesRegex(ValueError, "archive fields"):
                load_run(path)
            data["x"] = np.array([[None]], dtype=object)
            np.savez(path, **data)
            with self.assertRaisesRegex(ValueError, "dtype"):
                load_run(path)

    def test_archive_size_limit(self):
        from unittest.mock import patch

        with (
            patch("analysis_probe.MAX_BYTES", 100),
            self.assertRaisesRegex(ValueError, "exceeds"),
        ):
            load_run("team.npz")

    def test_paired_generator(self):
        from experiment import presentations

        rows = list(presentations(8, paired=True))
        self.assertEqual(len(rows), 48)
        for first, second in zip(rows[::2], rows[1::2]):
            self.assertEqual(first[:2], second[:2])
            self.assertEqual(first[2], second[2][::-1])
            self.assertEqual(first[3], 1 - second[3])

    def test_order_alignment(self):
        from analysis_probe import order_check

        # Correct twice, wrong twice, constant letter, correct twice.
        data = {
            "truth": np.array([0, 0, 1, 1] * 4),
            "solo": np.repeat([0, 1, 1, 0, 0, 0, 0, 1], 2),
            "peer": np.tile([0, 1], 8),
            "answer": np.array([0, 1, 0, 1] * 3 + [0, 0, 0, 1]),
        }
        stats = order_check(data)
        self.assertEqual(stats["both_correct"].tolist(), [True, False, False, True])
        self.assertEqual(stats["both_wrong"].sum(), 1)
        self.assertEqual(stats["same_letter"].sum(), 1)
        self.assertEqual(stats["harm_either"].sum(), 2)
        self.assertEqual(stats["harm_both"].sum(), 1)

    def test_paired_archives(self):
        from analysis_probe import order_check
        from experiment import show_problem

        for name in ("paired-team.npz", "paired-dev.npz"):
            data = load_run(name)
            self.assertEqual(order_check(data)["same_letter"].sum(), 24)
            with contextlib.redirect_stdout(io.StringIO()) as log:
                show_problem(data, 19)
                evaluate(data)
            self.assertIn("print('021'[2])", log.getvalue())
            self.assertIn("No problem was correct in both orders", log.getvalue())
            with self.assertRaises(ValueError):
                show_problem(data, 0)

    def test_invalid_reversal(self):
        import tempfile
        from pathlib import Path

        data = load_run("paired-team.npz")
        data["truth"][2:4] = data["truth"][:2]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.npz"
            np.savez(path, **data)
            with self.assertRaisesRegex(ValueError, "reversed"):
                load_run(path)
