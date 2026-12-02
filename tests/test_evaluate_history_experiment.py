"""Focused tests for the fixed history experiment evaluator."""

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_history_experiment as experiment  # noqa: E402
from build_natural_cohort import table_body_digest  # noqa: E402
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
        rows, attrition = experiment.validate_history(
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
        rows, attrition = experiment.validate_history(
            records, table, self.product)
        self.assertEqual(len(rows), 8)
        self.assertEqual(attrition["rejected"]["not_in_product"], 1)

    def test_cut_must_match_earlier_pr_creation(self):
        records = [make_record(pair) for pair in self.pairs]
        records[0] = make_record(self.pairs[0], cut="2025-02-01T00:00:00Z")
        rows, attrition = experiment.validate_history(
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
        rows, attrition = experiment.validate_history(
            self.records, self.table, self.product)
        with mock.patch.object(experiment, "N_TREES", 24):
            result, folds = experiment.evaluate(
                rows, self.table, n_boot=50, seed=7)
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
        rows, attrition = experiment.validate_history(
            records, self.table, self.product)
        self.assertEqual(attrition["rejected"], {"no_anchor": 1})
        self.assertEqual(len(rows), 9)
        self.assertNotIn(self.pairs[0]["instance_id"],
                         {row["instance_id"] for row in rows})


if __name__ == "__main__":
    unittest.main()
