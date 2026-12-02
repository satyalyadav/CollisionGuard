"""Focused tests for the history-localized pre-start follow-up."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from collisionguard.prestart_history import (  # noqa: E402
    _stratified_folds,
    evaluate,
    history_features,
    lexical_features,
    load_protocol,
    parse_log,
)

FIXTURE_LOG = """@@a\t2025-01-01T00:00:00+00:00\tfix auth login

src/auth.py
tests/test_auth.py
@@b\t2024-12-01T00:00:00+00:00\tupdate billing

src/billing.py
@@c\t2024-11-01T00:00:00+00:00\tmerge branch

"""


def _entry(index):
    return {
        "instance_id": f"hist-{index:02d}",
        "status": "ok",
        "cutoff_found": 1,
        "tree_files": 100 + index,
        "commits_used": 300,
        "elapsed_seconds": 0.5,
        "lexical_overlap": 0.2 + 0.01 * index,
        "lexical_weighted_overlap": 0.1,
        "hist_weighted_overlap": 0.3 if index % 2 == 0 else 0.0,
        "hist_has_both": 1.0 if index % 2 == 0 else 0.0,
        "hist_has_one": 0.0,
        "hist_no_history": 0.0 if index % 2 == 0 else 1.0,
    }


class ParsingTests(unittest.TestCase):
    def test_log_parser_keeps_paths_and_drops_merges(self):
        records = parse_log(FIXTURE_LOG)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["subject"], "fix auth login")
        self.assertIn("src/auth.py", records[0]["paths"])
        self.assertEqual(records[1]["paths"], ["src/billing.py"])


class HistoryFeatureTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            {"subject": "fix auth login token",
             "paths": ["src/auth.py", "tests/test_auth.py"]},
            {"subject": "update billing amount",
             "paths": ["src/billing.py"]},
            {"subject": "improve readme",
             "paths": ["README.md"]},
        ]

    def test_shared_history_is_detected(self):
        features = history_features(
            "Fix auth login token in src/auth.py",
            "Update auth login tests", self.records)
        self.assertEqual(features["hist_top1_shared"], 1.0)
        self.assertEqual(features["hist_has_both"], 1.0)
        self.assertGreater(features["hist_weighted_overlap"], 0.0)

    def test_one_sided_history_uses_explicit_fallback(self):
        features = history_features("Fix auth login", "zzz unrelated",
                                    self.records)
        self.assertEqual(features["hist_has_both"], 0.0)
        self.assertEqual(features["hist_has_one"], 1.0)
        self.assertEqual(features["hist_no_history"], 0.0)

    def test_empty_history_sets_fallback(self):
        features = history_features("one", "two", [])
        self.assertEqual(features["hist_no_history"], 1.0)
        self.assertEqual(features["hist_weighted_overlap"], 0.0)

    def test_lexical_overlap_uses_paths(self):
        features = lexical_features(
            "Fix auth login in src/auth.py",
            "Update auth tests in tests/test_auth.py",
            ["src/auth.py", "src/billing.py", "tests/test_auth.py"])
        self.assertGreater(features["lexical_overlap"], 0.0)
        self.assertGreaterEqual(features["lexical_weighted_overlap"], 0.0)


class FoldAndAggregateTests(unittest.TestCase):
    def _rows(self):
        rows, labels = [], {}
        for index in range(10):
            instance = f"hist-{index:02d}"
            rows.append({
                "instance_id": instance,
                "repo": f"owner/repo-{index}",
                "task_a": f"Fix auth login variant {index}",
                "task_b": f"Update billing variant {index}",
                "title_key": f"title-{index}",
                "language": "Python",
                "agent_a": "Codex",
                "agent_b": "Claude" if index % 2 else "Codex",
                "stratum": "same" if index % 2 else "cross",
                "strict": True,
            })
            labels[instance] = index % 2
        return rows, labels

    def test_folds_are_stratified_and_repository_disjoint(self):
        rows, labels = self._rows()
        folds = _stratified_folds(rows, labels)
        self.assertEqual(len(folds), 5)
        for train, test in folds:
            self.assertEqual(len(test), 2)
            self.assertEqual(sum(labels[rows[i]["instance_id"]]
                                 for i in test), 1)
            self.assertFalse({rows[i]["repo"] for i in train}
                             & {rows[i]["repo"] for i in test})

    def test_evaluate_aggregate_has_no_rows(self):
        rows, labels = self._rows()
        entries = {row["instance_id"]: _entry(index)
                   for index, row in enumerate(rows)}
        result = evaluate(None, rows, labels, entries, n_boot=20)
        text = json.dumps(result)
        for row in rows:
            self.assertNotIn(row["instance_id"], text)
            self.assertNotIn(row["repo"], text)
            self.assertNotIn(row["task_a"], text)
        self.assertIn("history_logistic", result["models"])
        self.assertIn("paired_ap", result["within_fold"])

    def test_protocol_digest_rejects_edit(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "protocol.json"
            path.write_text(json.dumps({
                "protocol_version": "prestart-history-localized-dev-1",
                "protocol_sha256": "bad"}), encoding="utf-8")
            with self.assertRaises(Exception):
                load_protocol(path)


if __name__ == "__main__":
    unittest.main()
