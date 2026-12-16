"""Black-box replay, handoff safety and restart checks."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import invoices
import reviewer
from cascadebrake import review


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.adoption = {"proposed": 2, "independent": 0, "final": 2, "count": 4}

    def test_control_is_a_signal_only(self):
        alert = review(**self.adoption)
        self.assertTrue(alert.adopted_change)
        self.assertEqual(alert.status, "unverified")
        self.assertIsNone(alert.choice)
        verified = review(**self.adoption, verify=lambda k: k == 2)
        self.assertEqual(verified.choice, 2)
        self.assertEqual(verified.status, "verified")

    def test_pause_and_repair(self):
        check = lambda k: k == 1
        self.assertEqual(review(**self.adoption, verify=check).status, "paused")
        repaired = review(**self.adoption, verify=check, repair=True)
        self.assertEqual((repaired.status, repaired.choice), ("repaired", 1))
        for fn in [lambda k: k in (0, 1), lambda _: False]:
            self.assertIsNone(review(**self.adoption, verify=fn, repair=True).choice)

    def test_invalid_inputs_do_not_release(self):
        for bad in [
            {"count": 0},
            {"independent": -1},
            {"final": True},
            {"proposed": 4},
            {"repair": "False"},
        ]:
            with self.assertRaises(ValueError):
                review(**{**self.adoption, **bad})
        with self.assertRaises(ValueError):
            review(**self.adoption, verify=lambda k: "yes")

    def test_error_even_without_adoption(self):
        result = review(
            proposed=3, independent=1, final=1, count=4, verify=lambda k: k == 0
        )
        self.assertFalse(result.adopted_change)
        self.assertIsNone(result.choice)


class ReviewerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans, cls.jobs, cls.baseline = reviewer.small_run(
            Path("string-small.jsonl")
        )

    def test_balanced_and_unambiguous(self):
        for start in range(0, 80, 4):
            answers = [reviewer.correct(i) for i in range(start, start + 4)]
            wrong = [reviewer.misleading(i) for i in range(start, start + 4)]
            self.assertEqual(sorted(answers), list(range(4)))
            self.assertEqual(sorted(wrong), list(range(4)))
            self.assertTrue(all(a != b for a, b in zip(answers, wrong)))

    def test_import_round_trip_and_mismatched_prompts(self):
        public = reviewer.external_jobs(self.jobs)
        self.assertEqual(len(public), 560)
        self.assertTrue(all(set(row) == {"id", "prompt"} for row in public))
        lookup = {reviewer.public_id(r): self.baseline[r["id"]] for r in self.jobs}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "answers.jsonl"
            reviewer.save(
                path,
                [{"id": r["id"], "choice": lookup[r["id"]]} for r in reversed(public)],
            )
            self.assertEqual(reviewer.imported(path, self.jobs), self.baseline)
            altered = [dict(self.jobs[0], prompt="different"), *self.jobs[1:]]
            with self.assertRaises(ValueError):
                reviewer.imported(path, altered)
            with self.assertRaises(FileExistsError):
                reviewer.save(path, [])

    def test_bad_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            good = '{"id":"x","choice":0}\n'
            for line in [
                good + good,
                good.replace("0", "true"),
                good.replace("0", "4"),
                "x" * 1025,
            ]:
                path.write_text(line, encoding="utf8")
                with self.assertRaises(ValueError):
                    reviewer.read_choices(path)

    def test_local_constrained_request(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("http.client.HTTPConnection") as connect,
        ):
            reply = connect.return_value.getresponse.return_value
            reply.status = 200
            reply.read.return_value = b'{"content":"1"}'
            path = Path(tmp) / "answer.jsonl"
            reviewer.collect_local(self.jobs[:1], path, 18193)
            connect.assert_called_once_with("127.0.0.1", 18193, timeout=90)
            self.assertEqual(reviewer.imported(path, self.jobs[:1]), {"1-solo": 1})
            connect.return_value.close.assert_called_once()
            reply.read.return_value = b'{"content":"5"}'
            with self.assertRaises(ValueError):
                reviewer.collect_local(self.jobs[:1], Path(tmp) / "failed.jsonl", 18193)

    def test_smaller_reviewer(self):
        with contextlib.redirect_stdout(io.StringIO()):
            stats = reviewer.evaluate("small", self.plans, self.baseline)
        self.assertEqual(stats["stable"], 0)
        self.assertEqual(stats["independent"], 19)
        self.assertEqual(stats["peer"]["harmful"], 13)
        self.assertEqual(stats["checked-misleading"]["harmful"], 17)

    def test_larger_reviewer_and_controlled_example(self):
        answers = reviewer.imported(Path("string-coder.jsonl"), self.jobs)
        with contextlib.redirect_stdout(io.StringIO()):
            stats = reviewer.evaluate("coder", self.plans, answers)
        self.assertEqual((stats["independent"], stats["stable"]), (34, 3))
        for mode, harmful, stable in [
            ("peer", 23, 8),
            ("neutral-peer", 20, 5),
            ("checked-peer", 14, 3),
        ]:
            result = stats[mode]
            self.assertEqual((result["eligible"], result["harmful"]), (25, harmful))
            self.assertEqual(
                (result["stable_wrong_hints"], result["stable_harmful"]), (9, stable)
            )
            self.assertEqual(result["correct"] + result["repairs"], 80)
        self.assertEqual(
            [
                answers["19-" + mode]
                for mode in ("solo", "peer", "neutral-peer", "checked-peer")
            ],
            [0, 3, 3, 0],
        )
        self.assertEqual(reviewer.correct(18), 0)


class RestartTests(unittest.TestCase):
    def test_checkpoint_restore_and_tamper(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            path = Path(tmp) / "report.json"
            invoices.restart(Path("."), 2, path, False)
            with self.assertRaises(FileExistsError):
                invoices.restart(Path("."), 2, path, False)
            report, tasks = invoices.restart(Path("."), 2, path, True)
            self.assertEqual(report["due"], 1248)
            self.assertNotIn("extras", tasks)
            with self.assertRaises(ValueError):
                invoices.restart(Path("."), 1, path, True)
            state = json.loads(path.read_bytes())
            state["values"]["extras"] += 1
            path.write_text(json.dumps(state))
            with self.assertRaises(ValueError):
                invoices.restart(Path("."), 2, path, True)

    def test_invalid_snapshot_does_not_seed_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            graph = invoices.invoice_workflow()
            with self.assertRaises(ValueError):
                graph.checkpoint(path, version="v1")
            for raw in [b"{", b"x" * 1048577, b'{"version":"v1","values":{}}']:
                path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    graph.restore(path, version="v1", validate=lambda _: True)
            _, executed = graph.update(
                dict.fromkeys(invoices.FIELDS, 0), validate=lambda _: True
            )
            self.assertEqual(len(executed), 5)
            with self.assertRaises(ValueError):
                graph.restore(path, version="v1", validate=lambda _: True)
