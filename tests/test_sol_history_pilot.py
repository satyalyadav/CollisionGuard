"""Tests for the anchored natural-cohort history collector."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import sol_history_pilot as collector  # noqa: E402

BASE_DATE = "2025-01-01T12:00:00+0000"
FEATURE_DATE = "2025-01-02T12:00:00+0000"
MAIN_DATE = "2025-01-03T12:00:00+0000"
MERGE_DATE = "2025-02-01T12:00:00+0000"
CUT = "2025-01-15T00:00:00Z"


def git(repo, *args, date=None, check=True):
    env = os.environ.copy()
    if date:
        env["GIT_AUTHOR_DATE"] = date
        env["GIT_COMMITTER_DATE"] = date
    proc = subprocess.run(["git", "-C", str(repo), *args], env=env,
                          capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise AssertionError(proc.stderr)
    return proc.stdout.strip()


def build_fixture(root):
    """Build a mainline commit, an older feature branch, and a later merge."""
    source = root / "source"
    source.mkdir()
    git(source, "init", "-q", "-b", "main")
    git(source, "config", "user.name", "Fixture")
    git(source, "config", "user.email", "fixture@example.invalid")

    (source / "base.txt").write_text("base\n", encoding="utf-8")
    git(source, "add", "base.txt")
    git(source, "commit", "-q", "-m", "base", date=BASE_DATE)
    base = git(source, "rev-parse", "HEAD")

    git(source, "checkout", "-q", "-b", "feature")
    (source / "feature.txt").write_text("feature\n", encoding="utf-8")
    git(source, "add", "feature.txt")
    git(source, "commit", "-q", "-m", "feature before cut",
        date=FEATURE_DATE)
    feature = git(source, "rev-parse", "HEAD")

    git(source, "checkout", "-q", "main")
    (source / "main.txt").write_text("main\n", encoding="utf-8")
    git(source, "add", "main.txt")
    git(source, "commit", "-q", "-m", "main before cut", date=MAIN_DATE)
    main = git(source, "rev-parse", "HEAD")

    git(source, "merge", "--no-ff", "-q", "feature", "-m",
        "merge after cut", date=MERGE_DATE)
    merge = git(source, "rev-parse", "HEAD")

    origin = root / "origin.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(source), str(origin)],
                   check=True, capture_output=True, text=True)
    return {
        "source": source,
        "origin": origin,
        "base": base,
        "feature": feature,
        "main": main,
        "merge": merge,
    }


def pair(repo="example/repo", instance_id="fixture-1", created_a=CUT,
         created_b="2025-01-20T00:00:00Z"):
    return {
        "instance_id": instance_id,
        "repo": repo,
        "pr_a": 1,
        "pr_b": 2,
        "label": "conflict",
        "language": "Python",
        "created_a": created_a,
        "created_b": created_b,
        "tree_files": 3,
    }


class TemporaryRoot(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="history-test-",
                                               dir="/tmp/opencode")
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()


class FixtureTests(TemporaryRoot):
    def setUp(self):
        super().setUp()
        self.fixture = build_fixture(self.root)

    def test_legacy_query_leaks_later_merged_branch(self):
        source = self.fixture["source"]
        legacy = git(source, "log", f"--before={CUT}",
                     "--format=%H").splitlines()
        self.assertEqual(len(legacy), 3)
        self.assertIn(self.fixture["feature"], legacy)
        self.assertNotIn(self.fixture["merge"], legacy)

    def test_first_parent_anchor_excludes_later_merged_branch(self):
        anchor = collector.resolve_cutoff(self.fixture["source"],
                                          collector._timestamp(CUT))
        self.assertEqual(anchor["commit"], self.fixture["main"])
        self.assertEqual(anchor["committed_at"], "2025-01-03T12:00:00Z")
        stats = collector._log_stats(self.fixture["source"],
                                     anchor["commit"],
                                     collector._timestamp(CUT), 365)
        self.assertEqual(stats["commits"], 2)
        paths = {item["path"] for item in stats["top_paths"]}
        self.assertIn("main.txt", paths)
        self.assertIn("base.txt", paths)
        self.assertNotIn("feature.txt", paths)

    def test_no_anchor_before_first_commit(self):
        anchor = collector.resolve_cutoff(
            self.fixture["source"], collector._timestamp("2024-01-01T00:00:00Z"))
        self.assertIsNone(anchor)

    def test_process_records_anchor_and_legacy_difference(self):
        scratch = self.root / "scratch"
        record = collector.process(
            pair(), scratch, 60, source=str(self.fixture["source"]),
            compare_legacy=True)
        self.assertIsNone(record["error"], record["error"])
        self.assertTrue(record["clone_ok"])
        self.assertTrue(record["clone_performed"])
        self.assertEqual(record["anchor"]["commit"], self.fixture["main"])
        self.assertEqual(record["commits_total_before"], 2)
        self.assertEqual(record["legacy_commits_total_before"], 3)
        self.assertEqual(record["commits_90d"], 2)
        self.assertEqual(record["legacy_commits_90d"], 3)
        paths = {item["path"] for item in record["top_paths_365d"]}
        self.assertNotIn("feature.txt", paths)

    def test_repeated_process_reuses_valid_clone(self):
        scratch = self.root / "scratch"
        first = collector.process(pair(instance_id="first"), scratch, 60,
                                  source=str(self.fixture["source"]))
        second = collector.process(pair(instance_id="second"), scratch, 60,
                                   source=str(self.fixture["source"]))
        self.assertTrue(first["clone_performed"])
        self.assertFalse(second["clone_performed"])
        self.assertEqual(second["anchor"], first["anchor"])

    def test_partial_cache_is_quarantined(self):
        scratch = self.root / "scratch"
        slug = "example__repo"
        broken = scratch / "repos" / slug
        broken.mkdir(parents=True)
        (broken / "junk").write_text("partial", encoding="utf-8")
        record = collector.process(pair(), scratch, 60,
                                   source=str(self.fixture["source"]))
        self.assertIsNone(record["error"], record["error"])
        self.assertTrue(record["repo_cache_recovered"])
        self.assertEqual(record["anchor"]["commit"], self.fixture["main"])
        quarantined = list((scratch / "quarantine").iterdir())
        self.assertEqual(len(quarantined), 1)
        self.assertTrue((quarantined[0] / "junk").exists())

    def test_clone_failure_leaves_no_cache(self):
        scratch = self.root / "scratch"
        target = scratch / "repos" / "missing__repo"
        with self.assertRaises(collector.CloneError):
            collector._ensure_repo(target, str(self.root / "absent"),
                                   scratch, 30)
        self.assertFalse(target.exists())
        temp = scratch / "tmp"
        self.assertEqual(list(temp.iterdir()) if temp.exists() else [], [])


class ConcurrencyTests(TemporaryRoot):
    def test_same_repo_concurrent_calls_clone_once(self):
        fixture = build_fixture(self.root)
        scratch = self.root / "scratch"
        target = scratch / "repos" / "example__repo"
        original = collector._clone_repo
        calls = []

        def slow_clone(source, dest, timeout):
            calls.append(dest)
            time.sleep(0.2)
            return original(source, dest, timeout)

        barrier = threading.Barrier(4)

        def worker():
            barrier.wait()
            return collector._ensure_repo(target, str(fixture["origin"]),
                                          scratch, 60)

        with mock.patch.object(collector, "_clone_repo", slow_clone):
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(lambda _: worker(), range(4)))
        self.assertEqual(len(calls), 1)
        self.assertEqual(sum(1 for item in results if item["performed"]), 1)
        self.assertTrue(collector._is_valid_repo(target))


class CheckpointTests(TemporaryRoot):
    def test_stale_schema_and_changed_manifest_are_skipped(self):
        path = self.root / "checkpoint.jsonl"
        current = pair()
        good = collector._empty_record(current)
        old_schema = dict(good, collector_schema="history-legacy-v0")
        changed = dict(good, pair_key="0" * 16)
        rows = [good, old_schema, changed, {"broken": True}]
        path.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\nnot-json\n",
            encoding="utf-8")
        done, stats = collector.load_checkpoint(
            path, {current["instance_id"]: current})
        self.assertEqual(list(done), [current["instance_id"]])
        self.assertEqual(stats["bad_lines"], 1)
        self.assertEqual(stats["stale_skipped"], 3)


class CloneCommandTests(unittest.TestCase):
    def test_github_source_uses_gh_repo_clone(self):
        command = collector._clone_command("owner/repo", Path("/tmp/x"))
        self.assertEqual(command[:5], ["gh", "repo", "clone", "owner/repo",
                                       "/tmp/x"])
        self.assertEqual(command[5], "--")
        self.assertIn("--filter=blob:none", command)
        self.assertIn("--no-checkout", command)
        self.assertIn("--single-branch", command)
        self.assertIn("--quiet", command)

    def test_local_source_uses_git_clone(self):
        command = collector._clone_command("/tmp/local/repo",
                                           Path("/tmp/x"))
        self.assertEqual(command[:2], ["git", "clone"])


class SummaryTests(TemporaryRoot):
    def test_public_summary_contains_aggregates_only(self):
        records = [
            {
                "collector_schema": collector.COLLECTOR_SCHEMA,
                "repo": "SecretOrg/SecretRepo",
                "clone_ok": True,
                "clone_performed": True,
                "clone_seconds": 2.0,
                "clone_bytes": 1000,
                "error": None,
                "error_kind": None,
                "history_available": True,
                "commits_total_before": 10,
                "legacy_commits_total_before": 12,
                "commits_90d": 5,
                "legacy_commits_90d": 7,
                "path_events_90d": 6,
                "authors_90d": 2,
                "elapsed_seconds": 3.0,
            },
            {
                "collector_schema": collector.COLLECTOR_SCHEMA,
                "repo": "Other/PrivateName",
                "clone_ok": False,
                "clone_performed": False,
                "clone_seconds": 0.0,
                "clone_bytes": 0,
                "error": "CloneError: denied",
                "error_kind": "clone_failed",
                "history_available": False,
                "elapsed_seconds": 1.0,
            },
        ]
        summary = collector._public_summary(
            records, 2, {"pairs": 652, "repositories": 598}, 4.0,
            {"bad_lines": 0, "stale_skipped": 0})
        text = json.dumps(summary)
        self.assertNotIn("SecretOrg", text)
        self.assertNotIn("PrivateName", text)
        self.assertNotIn("instance_id", text)
        self.assertEqual(summary["coverage"]["ok"], 1)
        self.assertEqual(summary["coverage"]["failed"], 1)
        self.assertEqual(summary["failures"], {"clone_failed": 1})
        self.assertEqual(
            summary["legacy_comparison"]["total_commits_excess"], 2)
        self.assertEqual(
            summary["legacy_comparison"]["window_commits_excess"], 2)
        self.assertIn("full_run_estimate", summary)
        self.assertEqual(
            summary["full_run_estimate"]["asu_trigger"]["command"],
            "sbatch slurm/history-full.sbatch")


class CliTests(TemporaryRoot):
    def test_documented_flags_still_work(self):
        fixture = build_fixture(self.root)
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps([
            pair(repo=str(fixture["origin"]), instance_id="cli-1")]),
            encoding="utf-8")
        full = self.root / "full.json"
        full.write_text(json.dumps([
            pair(repo="owner/one", instance_id="a"),
            pair(repo="owner/two", instance_id="b"),
        ]), encoding="utf-8")
        out = self.root / "out.json"
        public = self.root / "public.json"
        code = collector.main([
            "--manifest", str(manifest), "--out", str(out),
            "--scratch", str(self.root / "scratch"), "--workers", "1",
            "--clone-timeout", "30", "--limit", "1", "--compare-legacy",
            "--public-out", str(public), "--full-manifest", str(full),
        ])
        self.assertEqual(code, 0)
        payload = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(payload["pairs"], 1)
        self.assertEqual(payload["ok"], 1)
        self.assertTrue(payload["records"][0]["history_available"])
        summary = json.loads(public.read_text(encoding="utf-8"))
        self.assertEqual(summary["scope"]["records"], 1)
        self.assertEqual(summary["scope"]["full_manifest"]["pairs"], 2)

    def test_failed_checkpoint_row_is_retried(self):
        fixture = build_fixture(self.root)
        pair_row = pair(repo=str(fixture["origin"]), instance_id="retry-1")
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps([pair_row]), encoding="utf-8")
        out = self.root / "retry.json"
        failed = collector._empty_record(pair_row)
        failed["error"] = "CloneError: previous attempt failed"
        failed["error_kind"] = "clone_failed"
        out.with_suffix(".jsonl").write_text(
            json.dumps(failed) + "\n", encoding="utf-8")
        code = collector.main([
            "--manifest", str(manifest), "--out", str(out),
            "--scratch", str(self.root / "scratch"), "--workers", "1",
            "--clone-timeout", "30",
        ])
        self.assertEqual(code, 0)
        payload = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(payload["ok"], 1)
        self.assertTrue(payload["records"][0]["clone_performed"])


if __name__ == "__main__":
    unittest.main()
