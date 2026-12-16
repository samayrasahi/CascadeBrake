"""Rollback, replay and equal-budget checks for the invoice experiment."""

import contextlib
import io
import unittest
from dataclasses import replace
from graphlib import CycleError
from unittest.mock import Mock, patch

import numpy as np

import feedback
import invoices
from csv_guard import ReviewRequired
from workflow import Task, Workflow


def approve(_):
    return True


class WorkflowTests(unittest.TestCase):
    def test_only_descendants_recompute(self):
        graph = Workflow(
            ["a", "b"],
            {
                "left": Task(("a",), abs),
                "right": Task(("b",), abs),
                "combined": Task(("left", "right"), int.__add__),
            },
        )
        inputs = {"a": 1, "b": -7}
        result, first = graph.update(inputs, validate=approve)
        self.assertEqual(len(first), 3)
        result["right"] = 999
        updated, steps = graph.update({**inputs, "a": 2}, validate=approve)
        self.assertEqual(steps, ("left", "combined"))
        self.assertEqual(updated["combined"], 9)
        _, steps = graph.update({**inputs, "a": 2}, validate=approve)
        self.assertFalse(steps)
        _, steps = graph.update({**inputs, "a": 2}, validate=approve, full=True)
        self.assertEqual(first, steps)

    def test_failed_validation_or_compute_does_not_replace_snapshot(self):
        graph = Workflow(["a"], {"cost": Task(("a",), lambda x: 100 // x)})
        graph.update({"a": 2}, validate=approve)
        with self.assertRaises(ValueError):
            graph.update({"a": 5}, validate=lambda _: False)
        with self.assertRaises(ZeroDivisionError):
            graph.update({"a": 0}, validate=approve)
        result, steps = graph.update({"a": 2}, validate=approve)
        self.assertFalse(steps)
        self.assertEqual(result["cost"], 50)

    def test_invalid_graph_and_invalid_sources(self):
        with self.assertRaises(CycleError):
            Workflow([], {"cycle": Task(("cycle",), abs)})
        with self.assertRaises(ValueError):
            Workflow([], {"a": Task(("missing",), abs)})
        with self.assertRaises(ValueError):
            Workflow(["a"], {"a": Task(("a",), abs)})
        graph = Workflow(["x"], {"y": Task(("x",), abs)})
        for inputs in [{}, {"x": True}, {"x": 1, "y": 2}]:
            with self.assertRaises(ValueError):
                graph.update(inputs, validate=approve)


class InvoiceTests(unittest.TestCase):
    def test_repeated_amendments_match_fresh_recomputations(self):
        graph = invoices.invoice_workflow()
        rng = np.random.default_rng(72)
        values = dict.fromkeys(invoices.FIELDS, 100)
        for _ in range(100):
            field = invoices.FIELDS[int(rng.integers(8))]
            values[field] = int(rng.integers(10000))
            expected, _ = invoices.invoice_workflow().update(values, validate=approve)
            actual, _ = graph.update(values, validate=approve)
            self.assertEqual(actual, expected)

    def test_prompt_subset_and_controls(self):
        original = invoices.traces("initial")
        full = invoices.traces("full")
        partial = invoices.traces("selective")
        self.assertIn("solo", original)
        self.assertNotIn("solo", partial)
        self.assertNotIn("solo", full)
        rows = [
            8 * i + k
            for i in range(16)
            for k in invoices.request_fields(i, "selective")
        ]
        self.assertEqual(len(rows), 32)
        np.testing.assert_array_equal(partial["code"], full["code"][rows])
        np.testing.assert_array_equal(partial["tokens"], full["tokens"][rows])
        with self.assertRaises(ValueError):
            invoices.load_traces(
                "invoice-full.npz", codes=invoices.prompts("initial"), controls=False
            )

    def test_all_paths_match_rebuild(self):
        with contextlib.redirect_stdout(io.StringIO()):
            result = invoices.recover()
        self.assertEqual(result["full"]["tasks"], 80)
        self.assertEqual(result["selective"]["tasks"], 56)
        self.assertEqual(result["direct"]["retry_tokens"], 0)
        self.assertEqual(
            result["selective"]["retry_tokens"] * 4, result["full"]["retry_tokens"]
        )
        for stage in result.values():
            self.assertEqual(stage["reports"], 16)

    def test_duplicate_header_pauses_before_work(self):
        names, header = invoices.layout(0)
        header[1] = header[0]
        graph = Mock()
        with (
            patch("invoices.layout", return_value=(names, header)),
            self.assertRaises(ReviewRequired),
        ):
            invoices.process(0, "initial", None, [0] * 8, graph)
        graph.update.assert_not_called()

    def test_stale_cache_is_checked_again(self):
        graph = invoices.invoice_workflow()
        old, before, _, _ = invoices.process(1, "initial", None, [9] * 8, graph)
        self.assertEqual(before["due"], 1046)
        _, after, executed, fixed = invoices.process(1, "direct", old, [], graph)
        self.assertEqual(fixed, 2)
        self.assertEqual(after["due"], 1248)
        self.assertNotIn("extras", executed)


class FeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.projects = feedback.prior_projects()

    def test_budget_and_split(self):
        for p in self.projects:
            for rng in [None, np.random.default_rng(5)]:
                idx = feedback.select(p.states, rng)
                self.assertEqual(len(set(idx)), 24)
                self.assertTrue(((idx >= 24) & (idx < 72)).all())

    def test_unused_labels_cannot_affect_fit(self):
        edited = []
        for p in self.projects:
            unselected = np.ones(96, dtype=bool)
            unselected[feedback.select(p.states)] = False
            edited.append(replace(p, harmful=p.harmful ^ unselected))
        w, b = feedback.fit(self.projects)
        changed, intercept = feedback.fit(edited)
        np.testing.assert_allclose(w, changed)
        self.assertAlmostEqual(b, intercept)

    def test_harm_requires_correct_control_and_adoption(self):
        d = {
            "x": np.eye(4),
            "review": np.eye(4)[[1, 1, 1, 0]],
            "planner": np.eye(4)[[1, 1, 2, 0]],
            "solo": np.eye(4)[[0, 2, 0, 1]],
        }
        p = feedback.verified(d, [0] * 4)
        self.assertEqual(p.harmful.tolist(), [True, False, False, False])
        self.assertEqual(feedback.diagnostic(d).tolist(), [True, True, False, True])

    def test_published_results(self):
        with contextlib.redirect_stdout(io.StringIO()):
            result = feedback.benchmark()
        self.assertEqual(result["random"].shape, (50, 6))
        self.assertEqual(
            result["novelty-selected"][0].tolist(), [1, 26, 79, 16, 13, 14]
        )
        self.assertTrue((result["random"][:, 0] == 1).all())
