"""Offline checks for staged source snapshot retrieval."""

import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import source_snapshot_experiment as experiment  # noqa: E402
def table_for(pair):
    table = {"pairs": [pair], "built_at": "fixture"}
    body = {key: value for key, value in table.items() if key != "built_at"}
    table["table_sha256"] = hashlib.sha256(
        experiment.canonical_json(body)).hexdigest()
    return table


def directory_digest(root):
    digest = hashlib.sha256()
    for path in sorted(Path(root).rglob("*")):
        if not path.is_file():
            continue
        rel = PurePosixPath(path.relative_to(root).as_posix())
        data = path.read_bytes()
        experiment._frame_tree_item(digest, rel, data)
    return digest.hexdigest()


class SnapshotTests(unittest.TestCase):
    def test_python_ast_and_lexical_fallback_rank_source_content(self):
        sources = {
            "src/cache_store.py": (
                "class CacheStore:\n    def invalidate_session(self):\n"
                "        return session_cache\n"),
            "lib/other.rs": "fn unrelated() { let item = 1; }\n",
        }
        candidates = experiment.rank_candidates(
            "invalidate the session cache store", sources)
        self.assertEqual(candidates[0]["path"], "src/cache_store.py")
        self.assertGreater(candidates[0]["symbol_score"], 0)
        symbols = experiment.source_symbols(
            "src/cache_store.py", sources["src/cache_store.py"])
        self.assertTrue({"cache", "store"}.issubset(symbols))
        lexical = experiment.source_symbols("lib/other.rs", sources["lib/other.rs"])
        self.assertIn("unrelated", lexical)

    def test_archive_digest_is_checked_and_source_is_read(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "snapshot.tar"
            payload = b"class CacheStore:\n    pass\n"
            with tarfile.open(path, "w") as archive:
                info = tarfile.TarInfo("src/cache_store.py")
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
            digest = experiment.sha256_file(path)
            self.assertEqual(experiment.load_archive_snapshot(path, digest), {
                "src/cache_store.py": payload.decode("utf-8")})
            with self.assertRaisesRegex(experiment.InputError, "digest mismatch"):
                experiment.load_archive_snapshot(path, "0" * 64)

    def test_archive_traversal_and_symlink_are_rejected_without_extraction(self):
        with tempfile.TemporaryDirectory() as temp:
            archive_path = Path(temp) / "unsafe.tar"
            with tarfile.open(archive_path, "w") as archive:
                info = tarfile.TarInfo("../escape.py")
                payload = b"def escape(): pass\n"
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
            digest = experiment.sha256_file(archive_path)
            with self.assertRaisesRegex(experiment.InputError, "unsafe member path"):
                experiment.load_archive_snapshot(archive_path, digest)
            self.assertFalse((Path(temp).parent / "escape.py").exists())

            symlink_path = Path(temp) / "link.tar"
            with tarfile.open(symlink_path, "w") as archive:
                link = tarfile.TarInfo("src/link.py")
                link.type = tarfile.SYMTYPE
                link.linkname = "../../outside.py"
                archive.addfile(link)
            digest = experiment.sha256_file(symlink_path)
            with self.assertRaisesRegex(experiment.InputError, "link or special"):
                experiment.load_archive_snapshot(symlink_path, digest)

    def test_directory_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "snapshot"
            root.mkdir()
            (root / "main.py").write_text("class Example: pass\n", encoding="utf-8")
            target = Path(temp) / "target"
            target.write_text("secret", encoding="utf-8")
            try:
                (root / "escape.py").symlink_to(target)
            except OSError:
                self.skipTest("symlinks are unavailable")
            with self.assertRaisesRegex(experiment.InputError, "symlink"):
                experiment.load_directory_snapshot(root, "0" * 64)

    def test_directory_digest_command_matches_ingestion_digest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "snapshot"
            root.mkdir()
            (root / "module.py").write_text("def refresh_cache(): pass\n",
                                             encoding="utf-8")
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = experiment.main(["--hash-directory", str(root)])
            self.assertEqual(code, 0)
            self.assertEqual(stdout.getvalue().strip(), directory_digest(root))

    def test_shard_resume_is_deterministic_and_output_omits_task_text(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            snapshot = root / "snapshot"
            (snapshot / "pkg").mkdir(parents=True)
            (snapshot / "pkg/cache_store.py").write_text(
                "class CacheStore:\n    def invalidate_session(self):\n"
                "        return session_cache\n", encoding="utf-8")
            (snapshot / "pkg/session.py").write_text(
                "def refresh_session():\n    return cache_store\n", encoding="utf-8")
            pair = {
                "instance_id": "nc-fixture", "repo": "example/cache",
                "pr_a": 7, "pr_b": 9,
                "title_a": "Drop stale cache entries",
                "title_b": "Refresh session state",
                "issue_title_a": "Invalidate the session cache",
                "issue_body_a": "CacheStore must clear old sessions.",
                "issue_title_b": "Refresh a session from cache",
                "issue_body_b": "The cache store handles sessions.",
                "label": "conflict", "conflict_paths": ["pkg/leak.py"],
            }
            table_path = root / "table.json"
            table_path.write_text(json.dumps(table_for(pair)), encoding="utf-8")
            manifest = {
                "schema": experiment.SCHEMA,
                "pairs": [{
                    "instance_id": "nc-fixture", "repo": "example/cache",
                    "task_a_id": "pr:7", "task_b_id": "pr:9",
                    "anchor_commit": "a" * 40, "tree_oid": "b" * 40,
                    "snapshot_kind": "directory", "snapshot_path": "snapshot",
                    "snapshot_sha256": directory_digest(snapshot),
                }],
            }
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            output_dir = root / "private" / "results"
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                exit_code = experiment.main([
                    "--manifest", str(manifest_path),
                    "--table", str(table_path),
                    "--output-dir", str(output_dir),
                    "--shard-index", "0", "--shard-count", "1",
                ])
            self.assertEqual(exit_code, 0)
            cli_summary = json.loads(stdout.getvalue())
            self.assertEqual(cli_summary["pairs"], 1)
            path, first = experiment.run_shard(
                manifest_path, table_path, output_dir, shard_index=0, shard_count=1)
            path2, second = experiment.run_shard(
                manifest_path, table_path, output_dir, shard_index=0, shard_count=1)
            self.assertEqual(path, path2)
            self.assertEqual(first["rows"], second["rows"])
            row = first["rows"][0]
            self.assertEqual(first["text_variant"], "issue")
            self.assertEqual(row["status"], "ok")
            self.assertEqual(row["features"]["candidate_overlap_count"], 2)
            self.assertTrue(os.stat(output_dir).st_mode & 0o077 == 0)
            serialized = path.read_text(encoding="utf-8")
            self.assertNotIn("Invalidate the session cache", serialized)
            self.assertNotIn("conflict_paths", serialized)
            self.assertNotIn("label", serialized)

    def test_text_variant_changes_config_resume_and_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            snapshot = root / "snapshot"
            snapshot.mkdir()
            (snapshot / "cache.py").write_text(
                "def invalidate_cache(): pass\n", encoding="utf-8")
            pair = {
                "instance_id": "nc-variant", "repo": "example/cache",
                "pr_a": 11, "pr_b": 12,
                "title_a": "Refresh session state",
                "title_b": "Drop stale cache entries",
                "issue_title_a": "Invalidate the session cache",
                "issue_body_a": "Clear old sessions.",
                "issue_title_b": "Refresh a session from cache",
                "issue_body_b": "Read the cache.",
                "label": "clean",
            }
            table_path = root / "table.json"
            table_path.write_text(json.dumps(table_for(pair)), encoding="utf-8")
            manifest = {"schema": experiment.SCHEMA, "pairs": [{
                "instance_id": "nc-variant", "repo": "example/cache",
                "task_a_id": "pr:11", "task_b_id": "pr:12",
                "anchor_commit": "a" * 40, "tree_oid": "b" * 40,
                "snapshot_kind": "directory", "snapshot_path": "snapshot",
                "snapshot_sha256": directory_digest(snapshot),
            }]}
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            output_dir = root / "private"
            _path, issue = experiment.run_shard(
                manifest_path, table_path, output_dir, 0, 1,
                text_variant="issue")
            _path, title = experiment.run_shard(
                manifest_path, table_path, output_dir, 0, 1,
                text_variant="pr_title")
            self.assertEqual(issue["text_variant"], "issue")
            self.assertEqual(title["text_variant"], "pr_title")
            self.assertNotEqual(issue["config_sha256"], title["config_sha256"])
            self.assertEqual(
                title["rows"][0]["task_text_sha256"]["a"],
                hashlib.sha256(b"Refresh session state").hexdigest())
            self.assertEqual(
                issue["rows"][0]["task_text_sha256"]["a"],
                hashlib.sha256(
                    b"Invalidate the session cache\nClear old sessions."
                ).hexdigest())
            _path, issue_again = experiment.run_shard(
                manifest_path, table_path, output_dir, 0, 1,
                text_variant="issue")
            self.assertEqual(issue_again["config_sha256"],
                             issue["config_sha256"])
            self.assertEqual(issue_again["rows"], issue["rows"])

    def test_repository_shards_are_stable(self):
        assignments = [experiment.repository_shard("owner/repo", 32)
                       for _ in range(10)]
        self.assertEqual(len(set(assignments)), 1)
        self.assertTrue(0 <= assignments[0] < 32)

    def test_manifest_retains_pair_when_anchor_is_unavailable(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pair = {"instance_id": "nc-missing", "repo": "owner/repo",
                    "pr_a": 4, "pr_b": 5, "label": "clean"}
            table_path = root / "table.json"
            table_path.write_text(json.dumps(table_for(pair)), encoding="utf-8")
            manifest = {"schema": experiment.SCHEMA, "pairs": [{
                "instance_id": "nc-missing", "repo": "owner/repo",
                "task_a_id": "pr:4", "task_b_id": "pr:5",
                "stage_status": "no_anchor",
            }]}
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            _path, output = experiment.run_shard(
                manifest_path, table_path, root / "private", 0, 1)
            self.assertEqual(output["rows"][0]["status"], "staging_no_anchor")


if __name__ == "__main__":
    unittest.main()
