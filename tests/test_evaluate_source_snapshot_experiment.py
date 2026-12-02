"""Focused fixture and CLI tests for the source-snapshot evaluator."""

import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_history_experiment as history_experiment  # noqa: E402
import evaluate_source_snapshot_experiment as experiment  # noqa: E402
import source_snapshot_experiment as extractor  # noqa: E402
from build_natural_cohort import table_body_digest  # noqa: E402
from sol_history_pilot import (  # noqa: E402
    COLLECTOR_SCHEMA,
    CUT_BASIS,
    pair_key,
)

TREE_FILES = 120


def _repos(count, shard_count):
    buckets = {index: [] for index in range(shard_count)}
    number = 0
    while any(len(bucket) < count // shard_count
              for bucket in buckets.values()):
        repo = f"owner/repo-{number:03d}"
        buckets[extractor.repository_shard(repo, shard_count)].append(repo)
        number += 1
    return [repo for index in range(shard_count)
            for repo in buckets[index][:count // shard_count]]


def make_pairs(count=10, shard_count=2):
    pairs = []
    repos = _repos(count, shard_count)
    for index, repo in enumerate(repos):
        pairs.append({
            "instance_id": f"nc-test-{index:03d}",
            "repo": repo,
            "pr_a": 100 + index * 2,
            "pr_b": 101 + index * 2,
            "label": "conflict" if index % 2 == 0 else "clean",
            "stratum": "same" if index % 2 == 0 else "cross",
            "agent_a": "OpenAI_Codex",
            "agent_b": "OpenAI_Codex" if index % 2 == 0 else "Claude_Code",
            "created_a": "2025-01-01T00:00:00Z",
            "created_b": "2025-01-02T00:00:00Z",
            "title_a": f"Refresh session cache {index}",
            "title_b": f"Parse config parser {index}",
            "issue_title_a": f"Cache session invalidation {index}",
            "issue_body_a": "Clear stale session cache entries.",
            "issue_title_b": f"Parser config update {index}",
            "issue_body_b": "Read the parser config file.",
            "language": "Python",
            "tree_files": TREE_FILES,
        })
    return pairs


def make_table(pairs):
    table = {"pairs": pairs}
    table["table_sha256"] = table_body_digest(table)
    return table


def make_product(pairs, table):
    return {
        "table_sha256": table["table_sha256"],
        "per_pair": [{
            "instance_id": pair["instance_id"],
            "repo": pair["repo"],
            "label": pair["label"],
            "tree_files": pair["tree_files"],
        } for pair in pairs],
    }


def make_history_record(pair):
    return {
        "instance_id": pair["instance_id"],
        "repo": pair["repo"],
        "label": pair["label"],
        "language": pair["language"],
        "created_a": pair["created_a"],
        "created_b": pair["created_b"],
        "cut": pair["created_a"],
        "cut_basis": CUT_BASIS,
        "collector_schema": COLLECTOR_SCHEMA,
        "pair_key": pair_key(pair),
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


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


class Fixture:
    def __init__(self, root, shard_count=2):
        self.root = Path(root)
        self.shard_count = shard_count
        self.pairs = make_pairs(shard_count=shard_count)
        self.table = make_table(self.pairs)
        self.table_path = self.root / "table.json"
        _write_json(self.table_path, self.table)
        self.product_path = self.root / "product.json"
        _write_json(self.product_path, make_product(self.pairs, self.table))
        self.snapshot = self.root / "snapshot"
        (self.snapshot / "pkg").mkdir(parents=True)
        (self.snapshot / "pkg/cache_store.py").write_text(
            "class CacheStore:\n    def refresh_session(self):\n"
            "        return session_cache\n", encoding="utf-8")
        (self.snapshot / "pkg/parser.py").write_text(
            "def parse_config(path):\n    return path\n", encoding="utf-8")
        (self.snapshot / "pkg/session.py").write_text(
            "def read_session(cache):\n    return cache\n", encoding="utf-8")
        digest = extractor.load_directory_snapshot(
            self.snapshot, None, return_digest=True)[1]
        self.manifest = {"schema": extractor.SCHEMA, "pairs": [{
            "instance_id": pair["instance_id"],
            "repo": pair["repo"],
            "task_a_id": f"pr:{pair['pr_a']}",
            "task_b_id": f"pr:{pair['pr_b']}",
            "anchor_commit": "a" * 40,
            "tree_oid": "b" * 40,
            "snapshot_kind": "directory",
            "snapshot_path": "snapshot",
            "snapshot_sha256": digest,
        } for pair in self.pairs]}
        self.manifest_path = self.root / "manifest.json"
        _write_json(self.manifest_path, self.manifest)

    def shards(self, text_variant):
        output = self.root / f"shards-{text_variant}"
        for index in range(self.shard_count):
            extractor.run_shard(
                self.manifest_path, self.table_path, output, index,
                self.shard_count, text_variant=text_variant)
        return output


class PipelineTests(unittest.TestCase):
    def test_complete_pipeline_reports_aggregates_only(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = Fixture(temp)
            shards = fixture.shards("pr_title")
            out = Path(temp) / "public" / "source.json"
            with mock.patch.object(history_experiment, "N_TREES", 24):
                summary = experiment.run(
                    shards, fixture.table_path, fixture.product_path,
                    "pr_title", fixture.shard_count, out, n_boot=20, seed=7)

            self.assertEqual(summary["protocol"]["text_variant"], "pr_title")
            self.assertEqual(summary["protocol"]["evidence_scope"],
                             "retrospective")
            self.assertTrue(summary["protocol"]["pr_title_retrospective"])
            self.assertFalse(summary["protocol"]["linked_issue_sensitivity"])
            self.assertEqual(len(summary["inputs"]["shard_files"]), 2)
            self.assertEqual(summary["cohort"]["pairs"], 10)
            self.assertEqual(summary["cohort"]["conflicts"], 5)
            self.assertEqual(summary["attrition"]["rejected"], {})
            self.assertIn("v02_plus_source",
                          summary["models"])
            self.assertEqual(
                summary["paired_ap_change"]["direction"],
                "v02_plus_source minus v02_no_source")
            self.assertFalse(summary["history_comparator"]["included"])
            serialized = out.read_text(encoding="utf-8")
            self.assertNotIn("instance_id", serialized)
            self.assertNotIn("owner/repo-", serialized)
            self.assertNotIn("pkg/", serialized)
            self.assertNotIn("nc-test-", serialized)

    def test_history_comparator_uses_matched_complete_cases(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = Fixture(temp)
            shards = fixture.shards("issue")
            history_path = Path(temp) / "history.json"
            _write_json(history_path, {
                "records": [make_history_record(pair)
                            for pair in fixture.pairs]})
            out = Path(temp) / "public" / "matched.json"
            with mock.patch.object(history_experiment, "N_TREES", 24):
                summary = experiment.run(
                    shards, fixture.table_path, fixture.product_path, "issue",
                    fixture.shard_count, out, history_path=history_path,
                    n_boot=10, seed=3)
            self.assertTrue(
                summary["protocol"]["linked_issue_sensitivity"])
            comparator = summary["history_comparator"]
            self.assertTrue(comparator["included"])
            self.assertEqual(comparator["matched_pairs"], 10)
            self.assertEqual(comparator["history_usable_pairs"], 10)
            self.assertIn("v02_plus_history", comparator["models"])
            self.assertIn(
                "v02_plus_history_minus_v02_no_source",
                comparator["paired_ap_change"])
            self.assertNotIn("secret/path", out.read_text(encoding="utf-8"))

    def test_cli_prints_summary_and_writes_public_file(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = Fixture(temp)
            shards = fixture.shards("pr_title")
            out = Path(temp) / "public" / "cli.json"
            stdout = io.StringIO()
            with mock.patch.object(history_experiment, "N_TREES", 16):
                with redirect_stdout(stdout):
                    code = experiment.main([
                        "--shards", str(shards),
                        "--table", str(fixture.table_path),
                        "--product", str(fixture.product_path),
                        "--text-variant", "pr_title",
                        "--shard-count", "2",
                        "--bootstrap", "10",
                        "--out", str(out),
                    ])
            self.assertEqual(code, 0)
            text = stdout.getvalue()
            self.assertIn("variant pr_title (retrospective)", text)
            self.assertIn("wrote", text)
            self.assertTrue(out.is_file())


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.fixture = Fixture(self.temp.name)
        self.shards = self.fixture.shards("pr_title")
        self.table = self.fixture.table

    def tearDown(self):
        self.temp.cleanup()

    def load(self):
        return experiment.load_shards(
            self.shards, self.table, "pr_title", 2)

    def test_missing_shard_file_is_rejected(self):
        (self.shards / "shard-01-of-02.json").unlink()
        with self.assertRaisesRegex(ValueError, "shard set incomplete"):
            self.load()

    def test_mixed_text_variants_are_rejected(self):
        issue_shards = self.fixture.shards("issue")
        shutil.copy(issue_shards / "shard-00-of-02.json",
                    self.shards / "shard-00-of-02.json")
        with self.assertRaisesRegex(ValueError, "text variant"):
            self.load()

    def test_tampered_payload_is_rejected(self):
        path = self.shards / "shard-00-of-02.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        document["rows"][0]["status"] = "tampered"
        _write_json(path, document)
        with self.assertRaisesRegex(ValueError, "payload digest"):
            self.load()

    def test_manifest_pin_is_enforced(self):
        with self.assertRaisesRegex(ValueError, "manifest digest"):
            experiment.load_shards(
                self.shards, self.table, "pr_title", 2,
                expected_manifest_sha256="0" * 64)


if __name__ == "__main__":
    unittest.main()
