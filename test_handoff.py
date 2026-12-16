"""Tests for the importer and the handoff boundary."""

import contextlib
import csv
import io
import unittest
from unittest.mock import Mock, patch

import numpy as np

from csv_guard import ReviewRequired, check_column, verified_totals
from handoff import FIELDS, fixtures, model_pair, tasks
from review_policy import alerts, load_policy, threshold


class GuardTests(unittest.TestCase):
    def test_pause_before_read(self):
        rows = Mock()
        with self.assertRaises(ReviewRequired):
            verified_totals(["a", "b"], rows, ["a", "b"], [0, 0])
        self.assertFalse(rows.mock_calls)

    def test_only_unique_headers_can_repair(self):
        for header in [["a", "a"], ["a", "b", "c"]]:
            with self.assertRaises(ReviewRequired):
                check_column(header, "b" if "b" not in header else "d", 0, repair=True)
        with self.assertRaises(ReviewRequired):
            check_column(["a", "a"], "a", 0, repair=True)
        decision = check_column(["a", "b"], "b", 0, repair=True)
        self.assertTrue(decision.stopped)
        self.assertEqual(decision.column, 1)

    def test_invalid_counts_and_rows(self):
        for row in (["0", "0"], ["-5"], ["n/a"], []):
            with self.assertRaises(ReviewRequired):
                verified_totals(["a"], [row], ["a"], [0])

    def test_import_and_repair(self):
        for i, raw in enumerate(fixtures()):
            rows = csv.reader(io.StringIO(raw))
            header = next(rows)
            totals, decisions = verified_totals(
                header, rows, FIELDS, [9] * 6, repair=True
            )
            self.assertEqual(
                list(totals.values()),
                [333 + 3 * i, 273 + 3 * i, 33, 6, 60 + 3 * i, 168],
            )
            self.assertTrue(all(d.stopped for d in decisions))

    def test_real_hint_is_passed_through(self):
        calls = []

        def fake(texts, planner):
            calls.append(texts)
            scores = np.zeros((len(texts), 10))
            scores[:, 7 if planner else 3] = 1
            return scores, np.zeros((len(texts), 896)), np.ones(len(texts))

        with patch("handoff.infer", side_effect=fake):
            model_pair([next(tasks())], controls=False)
        self.assertEqual(len(calls[1]), 1)
        self.assertIn("teammate predicts: 7", calls[1][0])

    def test_threshold_respects_ties(self):
        self.assertEqual(threshold(np.arange(8), np.arange(8) >= 6), 6.0)
        self.assertTrue(np.isinf(threshold(np.ones(8), np.ones(8, dtype=bool))))

    def test_only_agreements_raise_alerts(self):
        p = load_policy("review-policy.npz")
        l = np.zeros((2, 10))
        l[:, 3] = 0.1
        flags = alerts(p, np.zeros((2, 896)), l, np.array([3, 2]))
        self.assertEqual(flags["gap"].tolist(), [True, False])
        self.assertFalse(flags["hybrid"][1])

    def test_early_stop_does_not_call_reviewer(self):
        from handoff import early_import

        plans = np.zeros((6, 10))
        plans[:, 9] = 1
        with (
            patch("handoff.propose", return_value=(plans, np.ones(6))),
            patch("handoff.infer") as review,
        ):
            with self.assertRaises(ReviewRequired):
                early_import([list(FIELDS)], [iter([])], False)
            review.assert_not_called()

    def test_early_skip_and_recheck(self):
        from handoff import early_import

        plans = np.eye(10)[[0, 1, 9, 3, 9, 9]]
        # The reviewer corrupts one previously valid index. Final verification must fix it.
        review = (np.eye(10)[[0, 9, 3]], None, np.ones(3))
        with (
            patch("handoff.propose", return_value=(plans, np.ones(6))),
            patch("handoff.infer", return_value=review) as call,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            values = early_import([list(FIELDS)], [iter([list("123456")])], True)
        self.assertEqual(len(call.call_args.args[0]), 3)
        self.assertEqual(list(values[0].values()), [1, 2, 3, 4, 5, 6])

    def test_published_handoffs(self):
        from handoff import benchmark, load_traces

        with contextlib.redirect_stdout(io.StringIO()):
            results = benchmark(
                load_traces("handoffs.npz"), load_policy("review-policy.npz")
            )
        self.assertEqual(results["unchecked"]["wrong_left"], 61)
        self.assertEqual(results["unchecked"]["passing_files"], 0)
        self.assertEqual(results["gap"]["harmful_caught"], 4)
        self.assertEqual(results["hybrid"]["checked"], 96)
        self.assertEqual(results["all headers"]["passing_files"], 16)
        self.assertEqual(results["all headers"]["harmful_caught"], 14)
