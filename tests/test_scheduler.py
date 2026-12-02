import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import simulate_scheduling
from evaltools import scheduler, sealed


def _make_records(labels, repos=None):
    repos = repos or [f"org/repo-{i}" for i in range(len(labels))]
    return [
        {"instance_id": f"pair-{i}", "repo": repos[i], "label": lbl}
        for i, lbl in enumerate(labels)
    ]


def _make_synthetic_manifest():
    dev_repo = next(f"fixture/dev-{i}" for i in range(10000) if sealed.side(f"fixture/dev-{i}") == "dev")
    test_repo = next(f"fixture/test-{i}" for i in range(10000) if sealed.side(f"fixture/test-{i}") == "test")
    rows = [
        {"instance_id": "fixture-dev-pair", "repo": dev_repo, "label": 0},
        {"instance_id": "fixture-test-pair", "repo": test_repo, "label": 1},
    ]
    manifest = sealed.freeze(rows, source="synthetic-fixture", frozen_at="2026-01-01T00:00:00+00:00")
    return rows, manifest


class _PoisonRow(dict):
    def __getitem__(self, key):
        if key in ("label", "fixture_score"):
            raise AssertionError(f"read poison field {key}")
        return super().__getitem__(key)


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
    def test_library_default_rework_penalty_is_two(self):
        records = _make_records([1, 0])
        actual = scheduler.compare_schedulers(records, {"model": [0.9, 0.1]}, budgets=(0.5,))
        explicit = scheduler.compare_schedulers(
            records,
            {"model": [0.9, 0.1]},
            budgets=(0.5,),
            rework_penalty=2.0,
        )
        self.assertEqual(
            simulate_scheduling._clean_json(actual),
            simulate_scheduling._clean_json(explicit),
        )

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

        for source, expected_models in (
            ("natural-title", {"fold_prior", "tfidf", "logistic"}),
            ("natural-issue", {"fold_prior", "tfidf", "logistic"}),
            ("natural-file", {"text_score", "predicted_overlap", "blend_equal"}),
        ):
            with self.subTest(source=source):
                records, scores_by_model, _ = simulate_scheduling.load_natural_results(source)
                loaded_ids = {r["instance_id"] for r in records}
                self.assertTrue(loaded_ids)
                self.assertTrue(loaded_ids.issubset(dev_ids))
                self.assertEqual(loaded_ids & test_ids, set())
                self.assertEqual(set(scores_by_model.keys()), expected_models)

    def test_non_dev_natural_selector_fails_before_loading_manifest(self):
        missing_manifest = ROOT / "does-not-exist.json"
        with patch.object(simulate_scheduling, "SEALED_PATH", missing_manifest):
            with self.assertRaisesRegex(ValueError, "support only split='dev'"):
                simulate_scheduling.load_natural_results("natural-title", split="test")
            with self.assertRaisesRegex(ValueError, "support only split='dev'"):
                simulate_scheduling.load_natural_results("natural-title", split="all")

    def test_natural_caveat_marks_cached_scores_as_historical(self):
        caveat = " ".join(simulate_scheduling._caveats_for_source("natural-title"))
        self.assertIn("historical", caveat)
        self.assertIn("development-fit", caveat)
        self.assertIn("select predictors", caveat)
        self.assertNotIn("development-fit", " ".join(simulate_scheduling._caveats_for_source("synthetic")))

    def test_terminal_prints_natural_caveat_with_stub_loader(self):
        records = _make_records([1, 0])
        scores = {"fixture": [0.9, 0.1]}
        stdout = io.StringIO()
        with patch.object(
            simulate_scheduling,
            "load_natural_results",
            return_value=(records, scores, "natural-title fixture"),
        ), redirect_stdout(stdout):
            simulate_scheduling.main(["--source", "natural-title", "--budgets", "0.5"])

        self.assertIn(simulate_scheduling.NATURAL_SCORE_CAVEAT, stdout.getvalue())

    def test_production_loader_rejects_a_self_consistent_alternate_manifest(self):
        _, manifest = _make_synthetic_manifest()
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / "synthetic-manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with patch.object(simulate_scheduling, "SEALED_PATH", manifest_path):
                with self.assertRaisesRegex(sealed.SealedSplitError, "canonical frozen manifest"):
                    simulate_scheduling._load_canonical_manifest()

    def test_membership_is_verified_before_poison_labels_or_scores_are_read(self):
        fixture_rows, manifest = _make_synthetic_manifest()
        dev, test = fixture_rows
        poison_test = _PoisonRow({
            "instance_id": test["instance_id"],
            "repo": test["repo"],
            "label": "poison-label",
            "fixture_score": "poison-score",
        })
        records, scores = simulate_scheduling._records_and_scores(
            [dict(dev, fixture_score="0.75"), poison_test],
            manifest,
            (("fixture", "fixture_score"),),
        )
        self.assertEqual([row["instance_id"] for row in records], [dev["instance_id"]])
        self.assertEqual(scores, {"fixture": [0.75]})

        unmapped = _PoisonRow({
            "instance_id": "not-in-manifest",
            "repo": dev["repo"],
            "label": "poison-label",
            "fixture_score": "poison-score",
        })
        with self.assertRaisesRegex(sealed.SealedSplitError, "not in the frozen manifest"):
            simulate_scheduling._records_and_scores(
                [dict(dev, fixture_score="0.75"), dict(test), unmapped],
                manifest,
                (("fixture", "fixture_score"),),
            )

    def test_duplicate_and_wrong_side_membership_are_rejected(self):
        fixture_rows, manifest = _make_synthetic_manifest()
        dev, test = fixture_rows
        with self.assertRaisesRegex(sealed.SealedSplitError, "duplicate instance_id"):
            simulate_scheduling._verified_dev_rows([dict(dev), dict(dev)], manifest)

        wrong_side = dict(dev, repo=test["repo"])
        with self.assertRaisesRegex(sealed.SealedSplitError, "wrong side"):
            simulate_scheduling._verified_dev_rows([wrong_side, dict(test)], manifest)

        unlisted_repo = next(
            f"fixture/unlisted-{i}"
            for i in range(10000)
            if sealed.side(f"fixture/unlisted-{i}") == "dev"
            and f"fixture/unlisted-{i}" != dev["repo"]
        )
        wrong_repo = dict(dev, repo=unlisted_repo)
        with self.assertRaisesRegex(sealed.SealedSplitError, "not on the frozen repository list"):
            simulate_scheduling._verified_dev_rows([wrong_repo, dict(test)], manifest)

    def test_removed_sealed_cli_options_fail_before_running_simulation(self):
        for option in (("--split", "test"), ("--split", "all"), ("--include-sealed",)):
            stderr = io.StringIO()
            with self.subTest(option=option), redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as raised:
                    simulate_scheduling.main(["--source", "synthetic", *option])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("unrecognized arguments", stderr.getvalue())

    def test_invalid_numeric_cli_arguments_are_reported_without_tracebacks(self):
        for args, message in (
            (("--budgets", "nan"), "--budgets values must be finite"),
            (("--budgets", "-0.1"), "--budgets values must be finite"),
            (("--rework-penalty", "inf"), "--rework-penalty must be a finite"),
            (("--rework-penalty", "-1"), "--rework-penalty must be a finite"),
        ):
            stderr = io.StringIO()
            with self.subTest(args=args), redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as raised:
                    simulate_scheduling.main(["--source", "synthetic", *args])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn(message, stderr.getvalue())
            self.assertNotIn("Traceback", stderr.getvalue())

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

    def test_synthetic_cli_uses_library_default_penalty(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "sim.json"
            with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                simulate_scheduling.main(["--source", "synthetic", "--json", str(out_json)])
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["rework_penalty"], scheduler.DEFAULT_REWORK_PENALTY)


if __name__ == "__main__":
    unittest.main()

