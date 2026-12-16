"""Check published measurements and catch denominator, join and timing regressions."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from ur5_eval import load, summarize
from ur5_eval.__main__ import main
from ur5_eval.data import DEFAULT_DATA, validate
from ur5_eval.metrics import release_proxy, wilson95


class PublishedStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = load()
        cls.report = summarize(cls.study)

    def test_ordered_success_and_disturbance_sensitivity(self):
        o = self.report["outcomes"]
        self.assertEqual((o["successes"], o["trials"]), (13, 20))
        self.assertEqual(o["disturbed_trials"], [13])
        sensitivity = o["excluding_disturbance"]
        self.assertEqual((sensitivity["successes"], sensitivity["trials"]), (12, 19))
        self.assertEqual([round(x, 3) for x in o["wilson95"]], [0.433, 0.819])
        self.assertEqual(
            o["milestones"],
            {"red_carried": 20, "red_in_brown": 20, "green_carried": 17, "green_in_black": 13},
        )
        self.assertEqual(o["milestone_fraction"], 70 / 80)

    def test_release_is_an_imperfect_proxy(self):
        p = self.report["outcomes"]["release_proxy"]
        self.assertEqual([p[k] for k in ("tp", "fp", "fn", "tn")], [13, 1, 0, 6])
        self.assertEqual(p["positive"], 14)
        self.assertEqual(p["false_positive_trials"], [10])
        self.assertEqual(p["false_negative_trials"], [])
        self.assertAlmostEqual(p["precision"], 13 / 14, places=6)
        wrong = next(t for t in self.study.trials if t.trial == 10)
        self.assertEqual((wrong.carry, wrong.stages), ("RY", 2))

    def test_proxy_handles_a_synthetic_miss_and_undefined_precision(self):
        missed = replace(self.study.trials[0], stop="state_check")
        p = release_proxy([missed])
        self.assertEqual(p["false_negative_trials"], [1])
        self.assertIsNone(p["precision"])
        self.assertEqual(p["recall"], 0)

    def test_failed_attempts_stay_in_the_denominator(self):
        o = self.report["outcomes"]
        self.assertEqual(
            o["failure_groups"],
            {
                "chunk_limit": 3,
                "control_deadline": 1,
                "gripper_deadline": 1,
                "wrong_object": 1,
                "state_check": 1,
            },
        )
        self.assertEqual([r["trial"] for r in o["failure_trials"]], [7, 8, 9, 10, 12, 15, 17])
        self.assertEqual(
            {r["trial"]: r["steps_after_last_close"] for r in o["budget_stops"]},
            {7: 46, 15: 52, 17: 145},
        )
        self.assertEqual(
            o["successful_transfer_steps"], {"n": 13, "min": 132, "median": 145, "max": 174}
        )

    def test_recurring_closures_are_not_independent_rollouts(self):
        r = self.report["recovery"]
        self.assertEqual(r["closure_counts"], {"E": 12, "G": 17, "R": 20, "Y": 1})
        self.assertEqual(r["empty_without_reclose"], [8, 12])
        self.assertEqual(r["retried_trials"], [2, 4, 5, 7, 15, 17, 19])
        self.assertEqual(r["successful_retry_trials"], [2, 4, 5, 19])
        self.assertEqual(
            r["empty_immediately_after_red"],
            {"trials": 6, "later_carried_green": 4, "completed_task": 1},
        )
        events = r["completed_events"]
        self.assertEqual(events["train"]["closed_steps"]["median"], 30.5)
        self.assertEqual(events["live"]["closed_steps"]["n"], 10)
        self.assertEqual(events["live"]["closed_steps"]["median"], 154)
        self.assertEqual(events["live"]["open_steps"]["median"], 52)
        # Median of event totals differs from sum of marginal medians.
        self.assertEqual(events["live"]["retry_steps"]["median"], 235.5)
        self.assertEqual(r["live_closed_ms"]["median"], 41759)

    def test_timing_populations(self):
        t = self.report["timing"]
        self.assertEqual((t["writes"], t["captures"], t["measurements"]), (13752, 13750, 13749))
        self.assertEqual(t["within_chunk"]["n"], 12879)
        self.assertAlmostEqual(t["within_chunk"]["mean_ms"], 69.6967)
        latency = t["latency"]
        for name, n, mean, p95 in (
            ("inference_round_trip", 873, 1150.20, 1210.58),
            ("writeback_round_trip", 853, 2019.92, 2252.89),
            ("first_cycle_12", 20, 3787.19, 3949.21),
            ("regular_cycle_16", 833, 4290.37, 4541.31),
            ("later_observation_age", 853, 3194.44, 3454.03),
        ):
            with self.subTest(name=name):
                self.assertEqual(latency[name]["n"], n)
                self.assertAlmostEqual(latency[name]["mean_ms"], mean, places=2)
                self.assertAlmostEqual(latency[name]["p95_ms"], p95, places=2)

    def test_budget_does_not_double_count_server_time(self):
        t = self.report["timing"]
        self.assertAlmostEqual(t["wall_s"], 3693.857, places=3)
        budget = t["budget"]
        self.assertAlmostEqual(sum(p["seconds"] for p in budget.values()), t["wall_s"], places=5)
        self.assertAlmostEqual(budget["writeback"]["seconds"], 1722.990, places=3)
        self.assertAlmostEqual(budget["writeback"]["fraction"], 0.466447, places=6)
        self.assertAlmostEqual(budget["inference"]["fraction"], 0.271837, places=6)

    def test_padding_scenes_and_distinct_metrics(self):
        p = self.report["padding"]
        self.assertEqual((p["scenes"], p["pairs"], p["first_wins"], p["mae_wins"]), (5, 25, 25, 25))
        self.assertEqual(
            [round(p[k], 2) for k in ("first_a_mm", "first_b_mm", "mae_a_mm", "mae_b_mm")],
            [22.58, 9.26, 15.58, 7.83],
        )

    def test_model_history_and_demo_history_are_ranked_separately(self):
        result = self.report["offline"]
        tables = result["tables"]
        self.assertEqual(
            [len(tables[k]) for k in ("standard", "demo_history", "sampling")], [10, 4, 4]
        )
        self.assertEqual(tables["standard"][0]["checkpoint"], 220)
        self.assertEqual(tables["demo_history"][0]["xyz_mae_mm"], 4.92)
        self.assertEqual(result["baseline"]["xyz_mae_mm"], 58.39)
        self.assertEqual(result["deployed"]["xyz_mae_mm"], 55.44)
        self.assertEqual(result["deployed"]["score"], 61.48)
        self.assertAlmostEqual(result["local_cycle_speedup"], 1.833 / 0.981, places=4)

    def test_cli_json_matches_api(self):
        out = io.StringIO()
        with redirect_stdout(out):
            main(["--json"])
        self.assertEqual(json.loads(out.getvalue()), self.report)

    def test_cli_text(self):
        out = io.StringIO()
        with redirect_stdout(out):
            main([])
        self.assertIn("13/20", out.getvalue())
        self.assertIn("regular_cycle_16", out.getvalue())
        self.assertIn("wrong_object", out.getvalue())


class CorruptionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = load()

    def reject(self, message, **changes):
        with self.assertRaisesRegex(ValueError, message):
            validate(replace(self.study, **changes))

    def test_duplicate_trials_or_missing_chunks(self):
        s = self.study
        self.reject("trials", trials=[s.trials[1]] + s.trials[1:])
        self.reject("chunk count", chunks=s.chunks[:-1])
        self.reject("orphan", chunks=[replace(s.chunks[0], trial=21)] + s.chunks[1:])
        self.reject("duplicate", chunks=[replace(s.chunks[0], chunk=2)] + s.chunks[1:])

    def test_terminal_missingness_is_structural(self):
        rows = self.study.chunks
        self.reject("missing writeback", chunks=[replace(rows[0], kv_ms=None)] + rows[1:])
        self.reject("terminal", chunks=rows[:-1] + [replace(rows[-1], kv_ms=0)])
        self.reject("feedback", chunks=[replace(rows[0], measured=13)] + rows[1:])

    def test_consistency_of_timing_boundaries(self):
        rows = self.study.chunks
        for message, changes in [
            ("inference", {"infer_server_ms": 99999}),
            ("writeback", {"kv_server_ms": 99999}),
            ("cycle", {"cycle_ms": 1}),
        ]:
            self.reject(message, chunks=[replace(rows[0], **changes)] + rows[1:])
        trials = self.study.trials
        self.reject("elapsed", trials=[replace(trials[0], wall_ms=1)] + trials[1:])

    def test_event_and_configuration_joins(self):
        s = self.study
        self.reject("empty-close", recovery=s.recovery[:-1])
        self.reject("grid", offline=s.offline[:-1] + [s.offline[0]])
        self.reject("wins", padding=[replace(s.padding[0], first_wins=6)] + s.padding[1:])
        self.reject("stages", trials=[replace(s.trials[0], stages=2)] + s.trials[1:])

    def test_nonfinite_csv_and_unexpected_columns(self):
        header, row = (DEFAULT_DATA / "trials.csv").read_text().splitlines()[:2]
        for invalid in (
            header + ",extra\n",
            header + "\n" + row + ",extra\n",
            header + "\n" + row.rsplit(",", 1)[0] + ",nan\n",
        ):
            with (
                self.subTest(invalid=invalid),
                patch.object(Path, "open", return_value=io.StringIO(invalid)),
            ):
                with self.assertRaisesRegex(ValueError, "trials.csv"):
                    load()

    def test_wilson_boundaries(self):
        self.assertEqual(wilson95(0, 5)[0], 0)
        self.assertEqual(wilson95(5, 5)[1], 1)
        for args in ((0, 0), (-1, 20), (21, 20)):
            with self.assertRaises(ValueError):
                wilson95(*args)

    def test_cli_refuses_partial_reports(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
            main(["--json", "--data-dir", str(DEFAULT_DATA / "missing")])
        self.assertEqual(ctx.exception.code, 2)
        self.assertFalse(out.getvalue())
        self.assertIn("trials.csv", err.getvalue())


if __name__ == "__main__":
    unittest.main()
