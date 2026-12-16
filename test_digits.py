"""Protocol tests use known Python values, never execution of generated source."""

import ast
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from digits import FAMILIES, compare, load_digits, outcomes, problems


class DigitTests(unittest.TestCase):
    def test_balance_unique_questions_and_key(self):
        rows = list(problems())
        self.assertEqual(len({row[2] for row in rows}), 180)
        for family in FAMILIES:
            for block in range(6):
                subset = [r for r in rows if r[:2] == (family, block)]
                for key in (3, 4):
                    self.assertEqual(
                        sorted(row[key] for row in subset), list(range(10))
                    )
        for family, _, code, truth, other in rows:
            if family == "variable":
                assign, call = code.splitlines()
                values = ast.literal_eval(assign.split(" = ")[1])
                result = values["xyz".index(call[6])]
            else:
                expr = code[6:-1]
                result = ast.literal_eval(expr[:-3])[int(expr[-2])]
            self.assertEqual(int(result), truth)
            self.assertNotEqual(other, truth)

    def test_switch_requires_adoption_and_correct_control(self):
        # A switch to a third digit and a pre-existing error are both negative.
        data = {
            "truth": np.array([0, 0, 0]),
            "other": np.array([1, 1, 1]),
            "logits": np.eye(10)[[0, 0, 2, 0, 1, 0, 2, 0, 1]],
        }
        _, _, agree, harm, helped = outcomes(data)
        self.assertEqual(harm.tolist(), [True, False, False])
        self.assertEqual(helped.tolist(), [False, False, True])
        self.assertFalse(agree[1, 1])

    def test_first_run_skips_sparse_training(self):
        data = load_digits("digits.npz")
        solo, _, _, harm, _ = outcomes(data)
        self.assertEqual((solo == 1).sum(), 167)
        self.assertEqual(harm.sum(), 1)
        with tempfile.TemporaryDirectory() as folder:
            probe = Path(folder) / "skip.npz"
            with contextlib.redirect_stdout(io.StringIO()):
                compare(data, probe)
            self.assertFalse(probe.exists())

    def test_bad_key_is_rejected(self):
        with np.load("digits.npz", allow_pickle=False) as f:
            d = dict(f)
        d["truth"][0] = 99
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.npz"
            np.savez(path, **d)
            with self.assertRaisesRegex(ValueError, "truth"):
                load_digits(path)

    def test_prefix_run(self):
        data = load_digits("digits-prefix.npz")
        solo, answer, agree, harm, helpful = outcomes(data)
        self.assertEqual((solo == data["truth"]).sum(), 151)
        self.assertEqual(
            (answer == data["truth"][:, None]).sum(axis=0).tolist(), [170, 111]
        )
        self.assertEqual((int(harm.sum()), int(helpful.sum())), (39, 19))
        test = data["block"] >= 4
        self.assertEqual(
            (int(test.sum()), int(agree[test].sum()), int(harm[test].sum())),
            (60, 76, 14),
        )
        self.assertFalse(set(data["code"][test]) & set(data["code"][~test]))

    def test_saved_probe_rankings(self):
        data = load_digits("digits-prefix.npz")
        _, _, agree, harm, _ = outcomes(data)
        test = agree & (data["block"][:, None] >= 4)
        with np.load("digit-probe.npz", allow_pickle=False) as probe:
            w, b = probe["weight"], probe["bias"]
            self.assertEqual(w.nbytes + b.nbytes, 3588)
            score = data["x"][180:].reshape(180, 2, 896)[test] @ w + b
        review = np.argsort(-score)[:8]
        labels = np.column_stack((np.zeros_like(harm), harm))[test]
        self.assertEqual(labels[review].sum(), 2)

    def test_training_and_transfer(self):
        from importlib.util import find_spec

        if not find_spec("torch"):
            self.skipTest("PyTorch training is optional for NumPy-only replay")
        data = load_digits("digits-prefix.npz")
        with contextlib.redirect_stdout(io.StringIO()):
            main = compare(data)
            transfer = compare(data, held_family="list")
        self.assertEqual(main["low confidence"][1:], (4.0, 2.0))
        self.assertAlmostEqual(main["hidden state"][0], 0.727, places=3)
        self.assertEqual(transfer["low confidence"][1], 10.0)
        self.assertEqual(transfer["hidden state"][1], 3.0)
