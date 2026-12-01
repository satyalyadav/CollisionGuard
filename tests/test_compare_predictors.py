"""Tests for the four-predictor comparison, run on invented data."""

import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import compare_predictors as cp
from evaltools import sealed

N_BOOT = 40


def setup():
    rows = cp.synthetic_rows(n_repos=120, seed=1)
    manifest = sealed.freeze(rows, frozen_at="2026-11-30T00:00:00+00:00")
    dev, test = sealed.split_rows(manifest, rows)
    return rows, manifest, dev, test


class DevelopmentStageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.manifest, cls.dev_rows, cls.test_rows = setup()
        cls.dev = cp.analyse_dev(cls.dev_rows, n_boot=N_BOOT)

    def test_all_four_predictors_are_reported(self):
        self.assertEqual(set(self.dev["models"]), set(cp.PREDICTORS))
        for name in cp.PREDICTORS:
            summary = self.dev["models"][name]
            self.assertEqual(summary["pairs"], len(self.dev_rows))
            self.assertTrue(0 <= summary["average_precision"] <= 1)

    def test_prevalence_scores_exactly_the_prevalence(self):
        summary = self.dev["models"]["prevalence"]
        self.assertAlmostEqual(summary["average_precision"], summary["prevalence"])
        self.assertAlmostEqual(summary["roc_auc"], 0.5)
        self.assertAlmostEqual(summary["brier"], summary["brier_constant"])

    def test_every_score_is_out_of_fold_and_present(self):
        for row in self.dev["scores"]:
            for name in cp.PREDICTORS:
                self.assertIsNotNone(row[name])
                self.assertTrue(0 <= row[f"{name}_calibrated"] <= 1)

    def test_boosting_settings_come_from_the_fixed_grid(self):
        self.assertIn(self.dev["boosting"]["selected"], list(cp.BOOSTING_GRID))
        self.assertEqual(len(self.dev["boosting"]["grid"]), len(cp.BOOSTING_GRID))

    def test_paired_differences_cover_every_requested_pair(self):
        self.assertEqual(set(self.dev["paired_ap_differences"]),
                         {f"{a}_minus_{b}" for a, b in cp.PAIRED})
        gap = self.dev["paired_ap_differences"]["tfidf_minus_prevalence"]
        expected = (self.dev["models"]["tfidf"]["average_precision"]
                    - self.dev["models"]["prevalence"]["average_precision"])
        self.assertAlmostEqual(gap["point"], expected)

    def test_planted_signal_is_found(self):
        # The invented data makes a shared task type raise conflict odds, so at least one
        # supervised predictor should beat the constant score on average precision.
        best = max(self.dev["models"][n]["average_precision"] for n in ("logistic", "boosting"))
        self.assertGreater(best, self.dev["models"]["prevalence"]["prevalence"])

    def test_thresholds_are_fixed_on_development_scores(self):
        for name in ("tfidf", "logistic", "boosting"):
            thr = self.dev["thresholds"][name]
            scores = [r[name] for r in self.dev["scores"]]
            self.assertIn(thr, scores)

    def test_sealed_labels_cannot_change_development_results(self):
        flipped = [dict(r, label=1 - r["label"]) for r in self.test_rows]
        again = cp.analyse_dev(self.dev_rows, n_boot=N_BOOT)
        self.assertEqual(cp._clean(again["models"]), cp._clean(self.dev["models"]))
        self.assertEqual(len(flipped), len(self.test_rows))  # flipped labels were never passed in

    def test_no_sealed_pair_appears_in_development_output(self):
        sealed_ids = set(self.manifest["test_ids"])
        self.assertFalse({r["instance_id"] for r in self.dev["scores"]} & sealed_ids)

    def test_too_small_a_side_fails_loudly(self):
        with self.assertRaises(Exception):
            cp.analyse_dev(self.dev_rows[:6], n_boot=N_BOOT)


class TestStageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.manifest, cls.dev_rows, cls.test_rows = setup()
        cls.dev = cp.analyse_dev(cls.dev_rows, n_boot=N_BOOT)
        cls.test = cp.analyse_test(cls.dev_rows, cls.test_rows, cls.dev, n_boot=N_BOOT)

    def test_scores_only_sealed_pairs(self):
        self.assertEqual({r["instance_id"] for r in self.test["scores"]},
                         set(self.manifest["test_ids"]))
        for name in cp.PREDICTORS:
            self.assertEqual(self.test["models"][name]["pairs"], len(self.test_rows))

    def test_constant_predictor_uses_the_training_rate(self):
        scores = {r["prevalence"] for r in self.test["scores"]}
        self.assertEqual(len(scores), 1)
        rate = scores.pop()
        kept = self.test["fit"]["train_pairs"]
        self.assertLessEqual(kept, len(self.dev_rows))
        self.assertTrue(0 < rate < 1)
        self.assertAlmostEqual(self.test["models"]["prevalence"]["average_precision"],
                               self.test["models"]["prevalence"]["prevalence"])

    def test_confusion_counts_cover_every_sealed_pair(self):
        for name in cp.PREDICTORS:
            c = self.test["models"][name]["confusion"]
            self.assertEqual(c["tp"] + c["fp"] + c["tn"] + c["fn"], len(self.test_rows))

    def test_prevalence_flags_everything(self):
        c = self.test["models"]["prevalence"]["confusion"]
        self.assertEqual(c["fn"] + c["tn"], 0)

    def test_text_shared_with_sealed_pairs_is_removed_from_training(self):
        a = self.dev_rows[0]
        twin = dict(self.test_rows[0], task_a=a["task_a"], instance_id="twin")
        kept, dropped = cp.drop_shared_text(self.dev_rows, [twin])
        self.assertGreaterEqual(dropped, 1)
        self.assertEqual(len(kept) + dropped, len(self.dev_rows))
        shared = {a["task_a"]}
        self.assertFalse(any(r["task_a"] in shared or r["task_b"] in shared for r in kept))

    def test_training_never_uses_sealed_labels(self):
        # Changing sealed labels must not change any score, only the evaluation of them.
        flipped = [dict(r, label=1 - r["label"]) for r in self.test_rows]
        again = cp.analyse_test(self.dev_rows, flipped, self.dev, n_boot=N_BOOT)
        for before, after in zip(self.test["scores"], again["scores"]):
            for name in cp.PREDICTORS:
                self.assertAlmostEqual(before[name], after[name])


class OutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows, cls.manifest, dev, test = setup()
        cls.dev = cp.analyse_dev(dev, n_boot=N_BOOT)
        cls.test = cp.analyse_test(dev, test, cls.dev, n_boot=N_BOOT)
        for result in (cls.dev, cls.test):
            result["caveats"] = list(cp.CAVEATS)

    def test_json_is_valid_without_nan_or_working_fields(self):
        text = json.dumps(cp._clean(cp._public(self.dev)), allow_nan=False)
        payload = json.loads(text)
        self.assertNotIn("_oof", payload)
        self.assertNotIn("_folds", payload)

    def test_table_and_markdown_name_every_predictor(self):
        table = cp.format_table(self.test)
        markdown = cp.format_markdown(self.test, "Title")
        for name in cp.PREDICTORS:
            self.assertIn(name, table)
            self.assertIn(name, markdown)
        self.assertIn("Caveats", markdown)

    def test_calibration_plot_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cal.png"
            if cp.plot_calibration(self.test, path):
                self.assertGreater(path.stat().st_size, 1000)

    def test_best_f1_threshold(self):
        y = [1, 1, 0, 0, 0]
        s = [0.9, 0.8, 0.7, 0.2, 0.1]
        self.assertEqual(cp.best_f1_threshold(y, s), 0.8)


class CommandLineTests(unittest.TestCase):
    def test_synthetic_dev_stage_writes_nothing_without_out_dir(self):
        result = cp.main(["--stage", "dev", "--synthetic", "--n-boot", str(N_BOOT)])
        self.assertEqual(result["stage"], "dev")
        self.assertTrue(result["synthetic"])

    def test_synthetic_run_can_write_json_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            cp.main(["--stage", "test", "--synthetic", "--n-boot", str(N_BOOT),
                     "--out-dir", str(out), "--markdown", str(out / "t.md")])
            payload = json.loads((out / "comparison-test.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["stage"], "test")
            self.assertTrue(payload["synthetic"])
            self.assertTrue((out / "t.md").read_text(encoding="utf-8").startswith("# Four-predictor"))

    def test_stage_all_runs_both_stages_and_writes_one_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            result = cp.main(["--stage", "all", "--synthetic", "--n-boot", str(N_BOOT),
                              "--out-dir", str(out), "--markdown", str(out / "report.md")])
            self.assertEqual(result["stage"], "test")
            self.assertTrue((out / "comparison-dev.json").exists())
            self.assertTrue((out / "comparison-test.json").exists())
            report = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("(dev stage)", report)
            self.assertIn("(test stage)", report)

    def test_stage_all_opens_the_sealed_set_once(self):
        rows = cp.synthetic_rows(n_repos=120, seed=1)
        manifest = sealed.freeze(rows)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sealed_path, ledger = tmp / "sealed.json", tmp / "ledger.json"
            sealed_path.write_text(json.dumps(manifest), encoding="utf-8")
            original = cp.load_rows
            cp.load_rows = lambda *a, **k: (rows, "tablesha")
            args = ["--stage", "all", "--sealed", str(sealed_path), "--ledger", str(ledger),
                    "--out-dir", str(tmp), "--n-boot", "10", "--markdown", str(tmp / "r.md"),
                    "--plot", str(tmp / "p.png")]
            try:
                cp.main(args)
                self.assertEqual(len(sealed.read_ledger(ledger)), 1)
                with self.assertRaises(sealed.SealedSplitError):
                    cp.main(args)
                self.assertEqual(len(sealed.read_ledger(ledger)), 1)
            finally:
                cp.load_rows = original

    def test_real_test_stage_is_gated_by_the_ledger(self):
        rows = cp.synthetic_rows(n_repos=120, seed=1)
        manifest = sealed.freeze(rows)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sealed_path, ledger = tmp / "sealed.json", tmp / "ledger.json"
            sealed_path.write_text(json.dumps(manifest), encoding="utf-8")
            sealed.append_ledger(ledger, {"manifest_sha256": manifest["manifest_sha256"],
                                          "run_at": "earlier"})
            original = cp.load_rows
            cp.load_rows = lambda *a, **k: (rows, "tablesha")
            try:
                with self.assertRaises(sealed.SealedSplitError):
                    cp.main(["--stage", "test", "--sealed", str(sealed_path),
                             "--ledger", str(ledger), "--out-dir", str(tmp), "--n-boot", "10"])
                self.assertFalse((tmp / "comparison-test.json").exists())
                cp.main(["--stage", "test", "--sealed", str(sealed_path), "--ledger", str(ledger),
                         "--out-dir", str(tmp), "--n-boot", "10", "--allow-rerun"])
                entries = sealed.read_ledger(ledger)
                self.assertEqual(len(entries), 2)
                self.assertTrue(entries[-1]["allow_rerun"])
                self.assertTrue((tmp / "comparison-test.json").exists())
            finally:
                cp.load_rows = original

    def test_dev_stage_does_not_touch_the_ledger(self):
        rows = cp.synthetic_rows(n_repos=120, seed=1)
        manifest = sealed.freeze(rows)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sealed_path, ledger = tmp / "sealed.json", tmp / "ledger.json"
            sealed_path.write_text(json.dumps(manifest), encoding="utf-8")
            original = cp.load_rows
            cp.load_rows = lambda *a, **k: (rows, "tablesha")
            try:
                cp.main(["--stage", "dev", "--sealed", str(sealed_path), "--ledger", str(ledger),
                         "--out-dir", str(tmp), "--n-boot", "10"])
            finally:
                cp.load_rows = original
            self.assertFalse(ledger.exists())
            self.assertTrue((tmp / "comparison-dev.json").exists())


if __name__ == "__main__":
    unittest.main()
