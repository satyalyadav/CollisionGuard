"""Tests for the four-predictor comparison, run on invented data."""

import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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
        cls.dev = cp.analyse_dev(cls.dev_rows, cls.test_rows, n_boot=N_BOOT)

    def test_all_four_predictors_are_reported(self):
        self.assertEqual(set(self.dev["models"]), set(cp.PREDICTORS))
        for name in cp.PREDICTORS:
            summary = self.dev["models"][name]
            self.assertEqual(summary["pairs"], len(self.dev["_train_rows"]))
            self.assertTrue(0 <= summary["average_precision"] <= 1)

    def test_dev_prevalence_is_one_pooled_tied_score(self):
        records = cp._records(self.dev["_train_rows"])
        labels = [record["label"] for record in records]
        actual = [row["prevalence"] for row in self.dev["scores"]]
        observed = sum(labels) / len(labels)
        self.assertEqual(set(labels), {0, 1})
        self.assertEqual(len(set(actual)), 1)
        self.assertAlmostEqual(actual[0], observed)
        self.assertAlmostEqual(self.dev["models"]["prevalence"]["average_precision"], observed)
        self.assertEqual(self.dev["models"]["prevalence"]["roc_auc"], 0.5)
        self.assertNotIn("brier", self.dev["models"]["prevalence"])

    def test_every_raw_score_is_out_of_fold_and_present(self):
        for row in self.dev["scores"]:
            for name in cp.PREDICTORS:
                self.assertIsNotNone(row[name])
                self.assertNotIn(f"{name}_calibrated", row)

    def test_dev_calibration_diagnostics_are_omitted(self):
        for name in cp.PREDICTORS:
            summary = self.dev["models"][name]
            self.assertNotIn("brier", summary)
            self.assertNotIn("log_loss", summary)
            self.assertNotIn("ece", summary)
            self.assertNotIn("reliability", summary)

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

    def test_sealed_labels_and_features_cannot_change_development_results(self):
        changed = [dict(r, label=1 - r["label"], features={"poison": 999})
                   for r in self.test_rows]
        again = cp.analyse_dev(self.dev_rows, changed, n_boot=N_BOOT)
        self.assertEqual(cp._clean(again["models"]), cp._clean(self.dev["models"]))
        self.assertEqual(cp._clean(again["scores"]), cp._clean(self.dev["scores"]))

    def test_grouped_folds_audit_repository_task_and_pair_leakage(self):
        records = cp._records(self.dev["_train_rows"])
        for train, held_out in self.dev["_folds"]:
            cp.splits.assert_no_leakage(cp.splits.take(records, train),
                                        cp.splits.take(records, held_out))

    def test_shared_task_is_purged_before_fitting_and_reused_for_refit(self):
        dev_rows = copy.deepcopy(self.dev_rows)
        test_rows = copy.deepcopy(self.test_rows)
        dev_rows[0]["task_a"] = "  repeated task identity  "
        test_rows[0]["task_b"] = "repeated task identity"
        original = cp.out_of_fold
        seen = []

        def capture(name, rows, folds, config=None):
            seen.append({row["instance_id"] for row in rows})
            return original(name, rows, folds, config)

        with mock.patch.object(cp, "out_of_fold", side_effect=capture):
            dev = cp.analyse_dev(dev_rows, test_rows, n_boot=N_BOOT)
        purged_ids = {row["instance_id"] for row in dev["_train_rows"]}
        self.assertNotIn(dev_rows[0]["instance_id"], purged_ids)
        self.assertGreaterEqual(dev["purged_shared_task_pairs"], 1)
        self.assertTrue(seen)
        self.assertTrue(all(dev_rows[0]["instance_id"] not in ids for ids in seen))
        test = cp.analyse_test(test_rows, dev, n_boot=N_BOOT)
        self.assertEqual(test["fit"]["train_pairs"], len(dev["_train_rows"]))
        self.assertEqual(test["fit"]["dropped_for_shared_task_identities"],
                         dev["purged_shared_task_pairs"])

    def test_no_sealed_pair_appears_in_development_output(self):
        sealed_ids = set(self.manifest["test_ids"])
        self.assertFalse({r["instance_id"] for r in self.dev["scores"]} & sealed_ids)
        artifact = json.dumps(cp._clean(cp._public(self.dev)))
        self.assertFalse(any(iid in artifact for iid in sealed_ids))
        sealed_tasks = {text for row in self.test_rows
                        for text in (row["task_a"], row["task_b"])}
        self.assertFalse(any(text in artifact for text in sealed_tasks))

    def test_too_small_a_side_fails_loudly(self):
        with self.assertRaises(Exception):
            cp.analyse_dev(self.dev_rows[:6], self.test_rows, n_boot=N_BOOT)


class InputCoverageTests(unittest.TestCase):
    def test_missing_optional_footprints_keep_manifest_candidates(self):
        table = {"pairs": [
            {"instance_id": "p1", "repo": "org/a", "label": "clean",
             "title_a": "Fix README", "title_b": "fix readme"},
            {"instance_id": "p2", "repo": "org/b", "label": "conflict",
             "title_a": "Add parser", "title_b": "Test parser"},
        ]}
        rows = cp.rows_from_table(
            table, {"per_pair": [{"instance_id": "p1", "tree_files": 5}]})
        self.assertEqual({row["instance_id"] for row in rows}, {"p1", "p2"})
        by_id = {row["instance_id"]: row for row in rows}
        self.assertTrue(by_id["p1"]["file_footprint_available"])
        self.assertFalse(by_id["p2"]["file_footprint_available"])
        self.assertIsNone(by_id["p2"]["tree_files"])
        self.assertEqual(cp._features(by_id["p2"])["tree"], 0.0)
        coverage = cp.file_footprint_coverage(rows)
        self.assertEqual(coverage["available_pairs"], 1)
        self.assertEqual(coverage["missing_pairs"], 1)
        self.assertEqual(coverage["fallback"], "tree_files=0")
        no_results = cp.rows_from_table(table, None)
        self.assertEqual(cp._features(no_results[0])["tree"], 0.0)

    def test_identical_task_pair_is_retained_for_manifest_validation(self):
        table = {"pairs": [
            {"instance_id": "same", "repo": "org/a", "label": "clean",
             "title_a": "  Same task  ", "title_b": "Same task"},
        ]}
        rows = cp.rows_from_table(table, None)
        self.assertEqual([row["instance_id"] for row in rows], ["same"])
        eligible, excluded = cp.scorable_rows(rows)
        self.assertEqual(eligible, [])
        self.assertEqual(excluded, 1)

    def test_identical_task_rows_stay_frozen_but_are_excluded_from_both_stages(self):
        rows = cp.synthetic_rows(n_repos=120, seed=7)
        initial_manifest = sealed.freeze(rows)
        dev_rows, test_rows = sealed.split_rows(initial_manifest, rows)

        dev_shared, dev_duplicate = dev_rows[0], dev_rows[1]
        test_duplicate = test_rows[0]
        shared_identity = "identity from excluded sealed row"
        dev_shared["task_a"] = shared_identity
        test_duplicate["task_a"] = shared_identity
        test_duplicate["task_b"] = shared_identity
        dev_duplicate["task_b"] = dev_duplicate["task_a"]

        manifest = sealed.freeze(rows, frozen_at="2026-11-30T00:00:00+00:00")
        frozen_dev, frozen_test = sealed.verify_against_rows(manifest, rows)
        frozen_dev_ids = {row["instance_id"] for row in frozen_dev}
        frozen_test_ids = {row["instance_id"] for row in frozen_test}
        self.assertIn(dev_duplicate["instance_id"], frozen_dev_ids)
        self.assertIn(test_duplicate["instance_id"], frozen_test_ids)

        dev = cp.analyse_dev(frozen_dev, frozen_test, n_boot=N_BOOT)
        train_ids = {row["instance_id"] for row in dev["_train_rows"]}
        self.assertNotIn(dev_duplicate["instance_id"], train_ids)
        self.assertNotIn(dev_shared["instance_id"], train_ids)
        self.assertEqual(dev["eligibility"]["development"], {
            "frozen_pairs": len(frozen_dev),
            "eligible_pairs": len(frozen_dev) - 1,
            "identical_task_exclusions": 1,
        })
        self.assertEqual(dev["eligibility"]["sealed_test"], {
            "frozen_pairs": len(frozen_test),
            "eligible_pairs": len(frozen_test) - 1,
            "identical_task_exclusions": 1,
        })
        dev_artifact = json.dumps(cp._clean(cp._public(dev)))
        self.assertNotIn(test_duplicate["instance_id"], dev_artifact)
        self.assertNotIn(shared_identity, dev_artifact)

        original_scorers = dict(cp.SCORERS)
        seen_test_ids = []

        def capture_test_rows(name):
            def score(train, test, config=None):
                seen_test_ids.append({row["instance_id"] for row in test})
                return original_scorers[name](train, test, config)
            return score

        with mock.patch.dict(cp.SCORERS,
                             {name: capture_test_rows(name) for name in cp.PREDICTORS}):
            result = cp.analyse_test(frozen_test, dev, n_boot=N_BOOT)
        self.assertTrue(seen_test_ids)
        self.assertTrue(all(test_duplicate["instance_id"] not in ids
                            for ids in seen_test_ids))
        self.assertNotIn(test_duplicate["instance_id"],
                         {row["instance_id"] for row in result["scores"]})

        eligible_test_rows, exclusions = cp.scorable_rows(frozen_test)
        flipped_test = [dict(row, label=1 - row["label"]) for row in frozen_test]
        flipped_eligible, flipped_excluded = cp.scorable_rows(flipped_test)
        self.assertEqual(exclusions, 1)
        self.assertEqual(flipped_excluded, exclusions)
        self.assertEqual({row["instance_id"] for row in flipped_eligible},
                         {row["instance_id"] for row in eligible_test_rows})
        self.assertEqual(result["records"], len(eligible_test_rows))

    def test_missing_non_title_pair_still_fails_full_manifest_check(self):
        rows = cp.synthetic_rows(n_repos=120, seed=9)
        rows[0]["task_b"] = rows[0]["task_a"]
        manifest = sealed.freeze(rows)
        missing_row = next(row for row in rows
                           if row["instance_id"] != rows[0]["instance_id"]
                           and row["task_a"] != row["task_b"])
        incomplete = [row for row in rows if row["instance_id"] != missing_row["instance_id"]]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sealed_path, out_dir = tmp / "sealed.json", tmp / "out"
            ledger = tmp / "ledger.json"
            sealed_path.write_text(json.dumps(manifest), encoding="utf-8")
            original_load = cp.load_rows
            cp.load_rows = lambda *a, **k: (incomplete, "tablesha")
            try:
                with mock.patch.object(cp, "analyse_dev") as fit:
                    with self.assertRaisesRegex(sealed.SealedSplitError, "pair ids"):
                        cp.main(["--stage", "dev", "--sealed", str(sealed_path),
                                 "--ledger", str(ledger), "--out-dir", str(out_dir)])
                    fit.assert_not_called()
            finally:
                cp.load_rows = original_load
            self.assertFalse((out_dir / "comparison-dev.json").exists())
            self.assertFalse(ledger.exists())


class TestStageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.manifest, cls.dev_rows, cls.test_rows = setup()
        cls.dev = cp.analyse_dev(cls.dev_rows, cls.test_rows, n_boot=N_BOOT)
        cls.test = cp.analyse_test(cls.test_rows, cls.dev, n_boot=N_BOOT)

    def test_scores_only_sealed_pairs(self):
        self.assertEqual({r["instance_id"] for r in self.test["scores"]},
                         set(self.manifest["test_ids"]))
        for name in cp.PREDICTORS:
            summary = self.test["models"][name]
            self.assertEqual(summary["pairs"], len(self.test_rows))
            self.assertIn("log_loss", summary)
            self.assertTrue(math.isfinite(summary["log_loss"]))

    def test_constant_predictor_uses_the_training_rate(self):
        scores = {r["prevalence"] for r in self.test["scores"]}
        self.assertEqual(len(scores), 1)
        rate = scores.pop()
        train_rows = self.dev["_train_rows"]
        self.assertEqual(self.test["fit"]["train_pairs"], len(train_rows))
        self.assertAlmostEqual(rate, sum(r["label"] for r in train_rows) / len(train_rows))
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
        kept, dropped = cp.drop_shared_task_identity(self.dev_rows, [twin])
        self.assertGreaterEqual(dropped, 1)
        self.assertEqual(len(kept) + dropped, len(self.dev_rows))
        shared = cp.task_id(a["task_a"])
        self.assertFalse(any(shared in {cp.task_id(r["task_a"]), cp.task_id(r["task_b"])}
                             for r in kept))

    def test_training_never_uses_sealed_labels(self):
        # Changing sealed labels must not change any score, only the evaluation of them.
        flipped = [dict(r, label=1 - r["label"]) for r in self.test_rows]
        again = cp.analyse_test(flipped, self.dev, n_boot=N_BOOT)
        for before, after in zip(self.test["scores"], again["scores"]):
            for name in cp.PREDICTORS:
                self.assertAlmostEqual(before[name], after[name])


class OutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows, cls.manifest, dev, test = setup()
        cls.dev = cp.analyse_dev(dev, test, n_boot=N_BOOT)
        cls.test = cp.analyse_test(test, cls.dev, n_boot=N_BOOT)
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

    def test_markdown_reports_frozen_and_eligible_denominators(self):
        markdown = cp.format_markdown(self.dev, "Title")
        self.assertIn("Eligibility counts", markdown)
        self.assertIn("- Development:", markdown)
        self.assertIn("- Sealed test:", markdown)
        self.assertIn("Development CV used", markdown)
        self.assertIn("Prevalence uses the pooled observed development conflict rate.", markdown)
        self.assertNotIn("training-fold conflict rate", markdown)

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
        self.assertNotIn("table_sha256", result)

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

    def test_incomplete_manifest_fails_before_development_fitting(self):
        rows = cp.synthetic_rows(n_repos=120, seed=1)
        manifest = sealed.freeze(rows)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sealed_path = tmp / "sealed.json"
            sealed_path.write_text(json.dumps(manifest), encoding="utf-8")
            original = cp.load_rows
            try:
                for side, missing_id in (
                        ("development", manifest["dev_ids"][0]),
                        ("test", manifest["test_ids"][0])):
                    with self.subTest(side=side):
                        ledger = tmp / f"ledger-{side}.json"
                        out_dir = tmp / side
                        incomplete = [row for row in rows if row["instance_id"] != missing_id]
                        cp.load_rows = lambda *a, **k: (incomplete, "tablesha")
                        with mock.patch.object(cp, "analyse_dev") as fit:
                            with self.assertRaisesRegex(sealed.SealedSplitError, "pair ids"):
                                cp.main(["--stage", "test", "--sealed", str(sealed_path),
                                         "--ledger", str(ledger), "--out-dir", str(out_dir)])
                            fit.assert_not_called()
                        self.assertFalse(ledger.exists())
                        self.assertFalse((out_dir / "comparison-test.json").exists())
            finally:
                cp.load_rows = original

    def test_output_failure_after_reservation_blocks_implicit_second_run(self):
        rows = cp.synthetic_rows(n_repos=120, seed=1)
        manifest = sealed.freeze(rows)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sealed_path, ledger = tmp / "sealed.json", tmp / "ledger.json"
            sealed_path.write_text(json.dumps(manifest), encoding="utf-8")
            original_load, original_emit = cp.load_rows, cp._emit
            cp.load_rows = lambda *a, **k: (rows, "tablesha")

            def fail_write(*args, **kwargs):
                raise OSError("synthetic output failure")

            cp._emit = fail_write
            args = ["--stage", "test", "--sealed", str(sealed_path),
                    "--ledger", str(ledger), "--out-dir", str(tmp), "--n-boot", "10"]
            try:
                with self.assertRaisesRegex(OSError, "synthetic output failure"):
                    cp.main(args)
                self.assertEqual(sealed.read_ledger(ledger)[0]["status"], "failed")
                with self.assertRaises(sealed.SealedSplitError):
                    cp.main(args)
                self.assertEqual(len(sealed.read_ledger(ledger)), 1)
            finally:
                cp.load_rows, cp._emit = original_load, original_emit

    def test_failure_after_reservation_blocks_implicit_second_run(self):
        rows = cp.synthetic_rows(n_repos=120, seed=1)
        manifest = sealed.freeze(rows)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sealed_path, ledger = tmp / "sealed.json", tmp / "ledger.json"
            sealed_path.write_text(json.dumps(manifest), encoding="utf-8")
            original_load, original_test = cp.load_rows, cp.analyse_test
            cp.load_rows = lambda *a, **k: (rows, "tablesha")

            def fail_after_reservation(*args, **kwargs):
                self.assertEqual(sealed.read_ledger(ledger)[-1]["status"], "started")
                raise RuntimeError("synthetic scoring failure")

            cp.analyse_test = fail_after_reservation
            args = ["--stage", "test", "--sealed", str(sealed_path),
                    "--ledger", str(ledger), "--out-dir", str(tmp), "--n-boot", "10"]
            try:
                with self.assertRaisesRegex(RuntimeError, "synthetic scoring failure"):
                    cp.main(args)
                self.assertEqual(sealed.read_ledger(ledger)[0]["status"], "failed")
                with self.assertRaises(sealed.SealedSplitError):
                    cp.main(args)
                self.assertEqual(len(sealed.read_ledger(ledger)), 1)
            finally:
                cp.load_rows, cp.analyse_test = original_load, original_test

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
