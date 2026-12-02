"""Focused tests for the fixed history experiment evaluator."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_history_experiment as experiment  # noqa: E402
from build_natural_cohort import table_body_digest  # noqa: E402
from evaltools import sealed  # noqa: E402
from sol_history_pilot import pair_key  # noqa: E402


def make_pairs(count=10):
    pairs = []
    for index in range(count):
        same = index % 2 == 0
        total = index + 10
        pairs.append({
            "instance_id": f"nc-test-{index:03d}",
            "repo": f"owner/repo-{index}",
            "pr_a": 100 + index * 2,
            "pr_b": 101 + index * 2,
            "label": "conflict" if index % 2 == 0 else "clean",
            "stratum": "same" if same else "cross",
            "agent_a": "OpenAI_Codex",
            "agent_b": "OpenAI_Codex" if same else "Claude_Code",
            "created_a": "2025-01-01T00:00:00Z",
            "created_b": "2025-01-02T00:00:00Z",
            "title_a": f"Fix parser {index}",
            "title_b": f"Update tests {index}",
            "language": "Python",
            "tree_files": total,
        })
    return pairs


def make_table(pairs):
    table = {"pairs": pairs}
    table["table_sha256"] = table_body_digest(table)
    return table


def make_product(pairs):
    return {
        pair["instance_id"]: {
            "instance_id": pair["instance_id"],
            "repo": pair["repo"],
            "label": pair["label"],
            "tree_files": pair["tree_files"],
        }
        for pair in pairs
    }


def make_split(table, product, path):
    manifest = sealed.freeze(
        [{"instance_id": pair["instance_id"], "repo": pair["repo"],
          "label": int(pair["label"] == "conflict")}
         for pair in table["pairs"]],
        source="fixture", frozen_at="2026-12-01T00:00:00Z")
    path = Path(path)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return experiment.verified_development_scope(table, product, path)


def development_validation(records, table, product):
    development_ids = {pair["instance_id"] for pair in table["pairs"]}
    return experiment.validate_history(
        records, table, product, development_ids)


def make_record(pair, **overrides):
    record = {
        "instance_id": pair["instance_id"],
        "repo": pair["repo"],
        "label": pair["label"],
        "language": pair["language"],
        "created_a": pair["created_a"],
        "created_b": pair["created_b"],
        "cut": "2025-01-01T00:00:00Z",
        "cut_basis": experiment.CUT_BASIS,
        "collector_schema": experiment.COLLECTOR_SCHEMA,
        "pair_key": pair_key({
            "repo": pair["repo"],
            "pr_a": pair["pr_a"],
            "pr_b": pair["pr_b"],
            "created_a": pair["created_a"],
            "created_b": pair["created_b"],
            "label": pair["label"],
            "language": pair["language"],
            "tree_files": pair["tree_files"],
        }),
        "tree_files": pair["tree_files"],
        "clone_ok": True,
        "history_available": True,
        "anchor": {"commit": "a" * 40},
        "error": None,
        "commits_total_before": 50,
        "commits_90d": 12,
        "authors_90d": 4,
        "author_entropy_90d": 0.75,
        "paths_90d": 20,
        "top_path_share_90d": 0.25,
        "merge_commits_90d": 2,
        "repo_age_days": 400,
        "top_paths_90d": [{"path": "secret/path", "changes": 1}],
    }
    record.update(overrides)
    return record


class HistoryFeatureTests(unittest.TestCase):
    def test_features_are_numeric_and_ignore_path_lists(self):
        pair = make_pairs(1)[0]
        features = experiment.history_features(make_record(pair))
        self.assertEqual(set(features), {
            name for name, _key, _transform in experiment.HISTORY_FEATURE_SPECS
        })
        self.assertTrue(all(isinstance(value, float) for value in features.values()))
        self.assertNotIn("secret/path", json.dumps(features))

    def test_invalid_rate_and_missing_value_are_rejected(self):
        pair = make_pairs(1)[0]
        with self.assertRaises(ValueError):
            experiment.history_features(
                make_record(pair, top_path_share_90d=1.5))
        with self.assertRaises(ValueError):
            experiment.history_features(
                make_record(pair, paths_90d=None))
        with self.assertRaises(ValueError):
            experiment.history_features(
                make_record(pair, commits_90d=float("nan")))


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.pairs = make_pairs(8)
        self.table = make_table(self.pairs)
        self.product = make_product(self.pairs)

    def test_duplicates_and_mismatches_are_rejected(self):
        records = [make_record(pair) for pair in self.pairs]
        records.append(make_record(self.pairs[0]))
        records[1] = make_record(self.pairs[1], pair_key="0" * 16)
        records[2] = make_record(
            self.pairs[2], history_available=False, anchor=None)
        records[3] = make_record(
            self.pairs[3], error="CloneError: denied", clone_ok=False)
        records[4] = make_record(self.pairs[4], paths_90d=None)
        records[5] = make_record(self.pairs[5], repo="other/repo")
        rows, attrition = development_validation(
            records, self.table, self.product)

        self.assertEqual(len(rows), 2)
        self.assertEqual(attrition["duplicate_pair_ids"], 1)
        self.assertEqual(attrition["duplicate_records_rejected"], 2)
        self.assertEqual(attrition["rejected"]["fingerprint_mismatch"], 1)
        self.assertEqual(attrition["rejected"]["no_anchor"], 1)
        self.assertEqual(attrition["rejected"]["collection_error"], 1)
        self.assertEqual(attrition["rejected"]["invalid_history_features"], 1)
        self.assertEqual(attrition["rejected"]["join_mismatch"], 1)
        self.assertEqual(attrition["history_records"], 9)
        self.assertEqual(attrition["product_without_usable_history"], 6)

    def test_history_row_outside_product_is_rejected(self):
        extra = make_pairs(9)[-1]
        table = make_table(self.pairs + [extra])
        records = [make_record(pair) for pair in self.pairs]
        records.append(make_record(extra))
        rows, attrition = development_validation(
            records, table, self.product)
        self.assertEqual(len(rows), 8)
        self.assertEqual(attrition["rejected"]["not_in_product"], 1)

    def test_cut_must_match_earlier_pr_creation(self):
        records = [make_record(pair) for pair in self.pairs]
        records[0] = make_record(self.pairs[0], cut="2025-02-01T00:00:00Z")
        rows, attrition = development_validation(
            records, self.table, self.product)
        self.assertEqual(len(rows), 7)
        self.assertEqual(attrition["rejected"]["cut_mismatch"], 1)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.pairs = make_pairs(10)
        self.table = make_table(self.pairs)
        self.product = make_product(self.pairs)
        self.records = [make_record(pair) for pair in self.pairs]

    def test_complete_pipeline_reports_aggregates_only(self):
        development_ids = {pair["instance_id"] for pair in self.table["pairs"]}
        rows, attrition = experiment.validate_history(
            self.records, self.table, self.product, development_ids)
        with mock.patch.object(experiment, "N_TREES", 24):
            result, folds = experiment.evaluate(
                rows, self.table, n_boot=50, seed=7,
                development_ids=development_ids)
        summary = experiment.build_summary(
            rows, self.table, attrition, result, "history.json",
            "product.json", 50, 7)

        self.assertEqual(attrition["rejected"], {})
        self.assertEqual(summary["cohort"]["pairs"], 10)
        self.assertEqual(summary["cohort"]["conflicts"], 5)
        self.assertEqual(summary["attrition"]["usable_pairs"], 10)
        self.assertEqual(len(folds), 5)
        self.assertIn("v02_no_history", summary["models"])
        self.assertIn("v02_plus_history", summary["models"])
        self.assertEqual(
            summary["paired_ap_change"]["direction"],
            "plus_history minus no_history")
        self.assertEqual(summary["paired_ap_change"]["n_clusters"], 10)
        self.assertTrue(all(fold["repositories_disjoint"]
                            for fold in summary["folds"]))
        text = json.dumps(summary)
        self.assertNotIn("instance_id", text)
        self.assertNotIn("owner/repo-", text)
        self.assertNotIn("secret/path", text)

    def test_missing_anchor_blocks_complete_case(self):
        records = [make_record(pair) for pair in self.pairs]
        records[0] = make_record(
            self.pairs[0], history_available=False, anchor=None)
        rows, attrition = development_validation(
            records, self.table, self.product)
        self.assertEqual(attrition["rejected"], {"no_anchor": 1})
        self.assertEqual(len(rows), 9)
        self.assertNotIn(self.pairs[0]["instance_id"],
                         {row["instance_id"] for row in rows})


class FrozenDevelopmentTests(unittest.TestCase):
    def test_python_path_filters_test_labels_before_validation_and_folds(self):
        with tempfile.TemporaryDirectory() as temp:
            pairs = make_pairs(10)
            table = make_table(pairs)
            product = make_product(pairs)
            manifest_path = Path(temp) / "sealed.json"
            scope = make_split(table, product, manifest_path)
            test_id = next(iter(scope["test_ids"]))
            test_pair = next(pair for pair in table["pairs"]
                             if pair["instance_id"] == test_id)
            test_pair["label"] = "sealed-label-must-not-be-read"
            table["table_sha256"] = table_body_digest(table)
            product[test_id]["label"] = "sealed-product-label-must-not-be-read"

            records = [make_record(pair) for pair in table["pairs"]]
            test_record = next(record for record in records
                               if record["instance_id"] == test_id)
            test_record["label"] = "sealed-record-label-must-not-be-read"
            test_record["commits_90d"] = None

            scope = experiment.verified_development_scope(
                table, product, manifest_path)
            rows, attrition = experiment.validate_history(
                records, scope["table"], scope["product"],
                scope["development_ids"], scope["test_ids"])
            self.assertEqual(
                attrition["sealed_test_records_excluded"],
                len(scope["test_ids"]))
            self.assertEqual(
                {row["instance_id"] for row in rows},
                set(scope["development_ids"]))
            self.assertNotIn("join_mismatch", attrition["rejected"])

            observed = {}
            original_fold_map = experiment._canonical_fold_map

            def inspect_development_table(fold_table):
                observed["ids"] = {
                    pair["instance_id"] for pair in fold_table["pairs"]}
                return original_fold_map(fold_table)

            with mock.patch.object(
                    experiment, "_canonical_fold_map",
                    side_effect=inspect_development_table):
                with mock.patch.object(experiment, "N_TREES", 12):
                    experiment.evaluate(
                        rows, scope["table"], n_boot=5, seed=3,
                        development_ids=scope["development_ids"])
            self.assertEqual(observed["ids"], set(scope["development_ids"]))
            self.assertNotIn(test_id, observed["ids"])

    def test_cli_filters_before_labels_and_fails_closed_on_bad_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pairs = make_pairs(10)
            table = make_table(pairs)
            product_by_id = make_product(pairs)
            manifest_path = root / "sealed.json"
            scope = make_split(table, product_by_id, manifest_path)
            test_id = next(iter(scope["test_ids"]))
            test_pair = next(pair for pair in table["pairs"]
                             if pair["instance_id"] == test_id)
            test_pair["label"] = "sealed-label-must-not-be-read"
            table["table_sha256"] = table_body_digest(table)
            product_by_id[test_id]["label"] = "sealed-product-label-must-not-be-read"
            table_path = root / "table.json"
            table_path.write_text(json.dumps(table), encoding="utf-8")
            product_path = root / "product.json"
            product_path.write_text(json.dumps({
                "table_sha256": table["table_sha256"],
                "per_pair": list(product_by_id.values()),
            }), encoding="utf-8")
            records = [make_record(pair) for pair in table["pairs"]]
            next(record for record in records
                 if record["instance_id"] == test_id)["label"] = "bad-label"
            history_path = root / "history.json"
            history_path.write_text(json.dumps({"records": records}),
                                    encoding="utf-8")
            out = root / "history-result.json"
            seen_fold_table_ids = []
            original_fold_map = experiment._canonical_fold_map

            def inspect_fold_table(fold_table):
                seen_fold_table_ids.append({
                    pair["instance_id"] for pair in fold_table["pairs"]})
                return original_fold_map(fold_table)

            with mock.patch.object(experiment, "N_TREES", 12):
                with mock.patch.object(
                        experiment, "_canonical_fold_map",
                        side_effect=inspect_fold_table):
                    experiment.main([
                        "--history", str(history_path), "--out", str(out),
                        "--table", str(table_path),
                        "--product", str(product_path),
                        "--sealed-split", str(manifest_path),
                        "--bootstrap", "5",
                    ])
            summary = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(
                seen_fold_table_ids, [set(scope["development_ids"])])
            self.assertEqual(summary["cohort"]["pairs"],
                             len(scope["development_ids"]))
            self.assertEqual(summary["attrition"]["usable_pairs"],
                             len(scope["development_ids"]))
            self.assertEqual(summary["attrition"]["usable_conflicts"],
                             sum(pair["label"] == "conflict"
                                 for pair in table["pairs"]
                                 if pair["instance_id"]
                                 in scope["development_ids"]))
            self.assertEqual(summary["sealed_split"]["manifest_sha256"],
                             scope["summary"]["manifest_sha256"])

            with mock.patch.object(experiment, "evaluate") as evaluate:
                with self.assertRaises(SystemExit):
                    experiment.main([
                        "--history", str(history_path), "--out", str(out),
                        "--table", str(table_path),
                        "--product", str(product_path),
                        "--sealed-split", str(root / "missing.json"),
                    ])
            evaluate.assert_not_called()

            with mock.patch.object(experiment, "evaluate") as evaluate:
                with mock.patch.object(
                        experiment, "CANONICAL_TABLE_SHA256",
                        table["table_sha256"]):
                    with self.assertRaisesRegex(
                            SystemExit, "canonical cohort requires"):
                        experiment.main([
                            "--history", str(history_path), "--out", str(out),
                            "--table", str(table_path),
                            "--product", str(product_path),
                            "--sealed-split", str(manifest_path),
                        ])
            evaluate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
