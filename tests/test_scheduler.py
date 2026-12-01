import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import simulate_scheduling 
from evaltools import scheduler


def _make_records(labels, repos=None):
    repos = repos or [f"org/repo-{i}" for i in range(len(labels))]
    return [
        {"instance_id": f"pair-{i}", "repo": repos[i], "label": lbl}
        for i, lbl in enumerate(labels)
    ]


class TestSelectionHelpers(unittest.TestCase):
    def test_select_by_threshold(self):
        scores = [0.1, 0.5, 0.8]
        self.assertEqual(scheduler.select_by_threshold(scores, 0.5), [False, True, True])
        self.assertEqual(scheduler.select_by_threshold(scores, float("inf")), [False, False, False])
        self.assertEqual(scheduler.select_by_threshold(scores, float("-inf")), [True, True, True])
        with self.assertRaises(ValueError):
            scheduler.select_by_threshold(scores, float("nan"))

    def test_select_by_budget_is_tie_safe(self):
        # 5 scores with a 3-way tie at 0.5: a 40% budget (max 2) cannot split the tie
        scores = [0.9, 0.5, 0.5, 0.5, 0.1]
        mask, cutoff = scheduler.select_by_budget(scores, 0.4)
        self.assertEqual(mask, [True, False, False, False, False])
        self.assertEqual(cutoff, 0.9)

        mask_zero, _ = scheduler.select_by_budget(scores, 0.0)
        self.assertEqual(mask_zero, [False] * 5)

        mask_all, _ = scheduler.select_by_budget(scores, 1.0)
        self.assertEqual(mask_all, [True] * 5)

    def test_select_by_budget_rejects_invalid_fraction(self):
        with self.assertRaises(ValueError):
            scheduler.select_by_budget([0.2, 0.4], -0.1)
        with self.assertRaises(ValueError):
            scheduler.select_by_budget([0.2, 0.4], 1.2)
        with self.assertRaises(ValueError):
            scheduler.select_by_budget([], 0.2)


class TestSimulationMath(unittest.TestCase):
    def test_baselines_extremes(self):
        records = _make_records([1, 0, 1, 0])
        res = scheduler.simulate_baselines(records, rework_penalty=2.0)

        par = res["unrestricted_parallel"]
        self.assertEqual(par["serialized_pairs"], 0)
        self.assertEqual(par["parallel_pairs"], 4)
        self.assertAlmostEqual(par["concurrency_rate"], 1.0)
        self.assertAlmostEqual(par["conflicts_avoided_rate"], 0.0)
        self.assertAlmostEqual(par["missed_conflict_rate"], 1.0)
        self.assertAlmostEqual(par["parallel_conflict_rate"], 0.5)
        self.assertAlmostEqual(par["added_delay_mean"], 0.0)
        self.assertAlmostEqual(par["effective_time_mean"], 2.0)

        ser = res["conservative_serial"]
        self.assertEqual(ser["serialized_pairs"], 4)
        self.assertEqual(ser["parallel_pairs"], 0)
        self.assertAlmostEqual(ser["concurrency_rate"], 0.0)
        self.assertAlmostEqual(ser["conflicts_avoided_rate"], 1.0)
        self.assertAlmostEqual(ser["missed_conflict_rate"], 0.0)
        self.assertTrue(math.isnan(ser["parallel_conflict_rate"]))
        self.assertAlmostEqual(ser["added_delay_mean"], 1.0)
        self.assertAlmostEqual(ser["effective_time_mean"], 2.0)
        self.assertAlmostEqual(ser["breakeven_rework_penalty"], 2.0)

    def test_custom_durations_and_breakeven(self):
        records = _make_records([1, 0])
        scores = [0.9, 0.1]
        durations = [(2.0, 3.0), (4.0, 1.0)]
        res = scheduler.simulate_schedule(
            records,
            scores,
            [True, False],
            durations=durations,
            rework_penalty=3.0,
        )
        self.assertEqual(res["conflicts_avoided"], 1)
        self.assertEqual(res["missed_conflicts"], 0)
        self.assertAlmostEqual(res["added_delay_total"], 2.0)
        self.assertAlmostEqual(res["breakeven_rework_penalty"], 2.0)
        self.assertAlmostEqual(res["effective_time_mean"], 4.5)
        self.assertAlmostEqual(res["effective_time_delta_vs_parallel"], -0.5)

    def test_zero_conflicts_returns_nan_recall_metrics(self):
        records = _make_records([0, 0, 0])
        res = scheduler.simulate_schedule(records, [0.8, 0.2, 0.1], [True, False, False])
        self.assertTrue(math.isnan(res["conflicts_avoided_rate"]))
        self.assertTrue(math.isnan(res["missed_conflict_rate"]))
        self.assertAlmostEqual(res["parallel_conflict_rate"], 0.0)
        self.assertTrue(math.isnan(res["breakeven_rework_penalty"]))

    def test_random_expected_matches_base_rate(self):
        records = _make_records([1, 0, 0, 1, 0])
        rand = scheduler.random_baseline_expected(records, 0.25, rework_penalty=2.0)
        self.assertAlmostEqual(rand["conflicts_avoided_rate"], 0.25)
        self.assertAlmostEqual(rand["parallel_conflict_rate"], 0.4)
        self.assertAlmostEqual(rand["lift_over_base_rate"], 1.0)
        self.assertAlmostEqual(rand["added_delay_mean"], 0.25)

    def test_compare_schedulers_dict_alignment_and_validation(self):
        records = _make_records([1, 0, 1, 0])
        scores_dict = {"pair-3": 0.1, "pair-0": 0.9, "pair-2": 0.8, "pair-1": 0.2}
        out = scheduler.compare_schedulers(
            records,
            {"perfect": scores_dict},
            budgets=(0.5,),
            rework_penalty=1.0,
        )
        row = out["models"]["perfect"][0]
        self.assertAlmostEqual(row["conflicts_avoided_rate"], 1.0)
        self.assertAlmostEqual(row["concurrency_rate"], 0.5)

        with self.assertRaises(ValueError):
            scheduler.simulate_schedule(records, [float("nan"), 0.1, 0.2, 0.3], [False] * 4)
        with self.assertRaises(ValueError):
            scheduler.simulate_schedule(records, [0.1, 0.2, 0.3, 0.4], [False] * 4, rework_penalty=-1.0)
        with self.assertRaises(ValueError):
            scheduler.simulate_schedule(records, [0.1, 0.2, 0.3, 0.4], [False] * 4, durations=[(-1.0, 1.0)] * 4)


class TestSimulateSchedulingCLI(unittest.TestCase):
    def test_natural_dev_split_excludes_all_sealed_test_ids(self):
        sealed = json.loads((ROOT / "data" / "natural-cohort-2026-11" / "sealed-split.json").read_text())
        test_ids = set(sealed["test_ids"])
        dev_ids = set(sealed["dev_ids"])

        records, scores_by_model, _ = simulate_scheduling.load_natural_results("natural-title", split="dev")
        loaded_ids = {r["instance_id"] for r in records}
        self.assertTrue(loaded_ids)
        self.assertTrue(loaded_ids.issubset(dev_ids))
        self.assertEqual(loaded_ids & test_ids, set())
        self.assertEqual(set(scores_by_model.keys()), {"fold_prior", "tfidf", "logistic"})

    def test_sealed_split_requires_explicit_acknowledgment(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "simulate_scheduling.py"), "--split", "test"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--include-sealed", proc.stderr)

    def test_synthetic_cli_writes_valid_json_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "sim.json"
            out_md = Path(tmp) / "sim.md"
            simulate_scheduling.main([
                "--source", "synthetic",
                "--budgets", "0.1", "0.25",
                "--rework-penalty", "2.5",
                "--json", str(out_json),
                "--markdown", str(out_md),
            ])
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["rework_penalty"], 2.5)
            self.assertIn("strong_signal", payload["models"])
            md = out_md.read_text(encoding="utf-8")
            self.assertIn("Frozen-Label Scheduling Simulation", md)
            self.assertIn("strong_signal", md)


if __name__ == "__main__":
    unittest.main()

