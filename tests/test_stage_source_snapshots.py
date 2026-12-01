"""Focused safety checks for pinned public source archive staging."""

import hashlib
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import stage_source_snapshots as stage  # noqa: E402


def git_blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


class ArchiveStagingTests(unittest.TestCase):
    def test_history_anchor_requires_source_manifest_fingerprint_and_cut(self):
        source_pair = {
            "instance_id": "nc-fixture", "repo": "owner/repo",
            "pr_a": 3, "pr_b": 4, "label": "clean", "language": "Python",
            "created_a": "2025-05-01T00:00:00Z",
            "created_b": "2025-05-02T00:00:00Z", "tree_files": 12,
        }
        pair = {key: value for key, value in source_pair.items()
                if key != "tree_files"}
        commit = "a" * 40
        record = {
            "instance_id": source_pair["instance_id"],
            "repo": source_pair["repo"], "label": source_pair["label"],
            "language": source_pair["language"],
            "created_a": source_pair["created_a"],
            "created_b": source_pair["created_b"],
            "tree_files": source_pair["tree_files"],
            "collector_schema": stage.HISTORY_SCHEMA,
            "cut_basis": stage.CUT_BASIS,
            "pair_key": stage.history.pair_key(source_pair),
            "cut": source_pair["created_a"], "clone_ok": True, "error": None,
            "history_available": True,
            "anchor": {"commit": commit, "committed_at": "2025-04-30T00:00:00Z"},
        }
        self.assertEqual(stage._valid_history_record(record, pair, source_pair), commit)
        record["pair_key"] = "0" * 16
        with self.assertRaisesRegex(stage.StageError, "fingerprint"):
            stage._valid_history_record(record, pair, source_pair)

    def test_archive_is_verified_and_normalized_to_repo_relative_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive_path = root / "source.tar.gz"
            normalized = root / "normalized.tar"
            content = b"class SessionCache: pass\n"
            with tarfile.open(archive_path, "w:gz") as archive:
                directory = tarfile.TarInfo("sample-abc123/")
                directory.type = tarfile.DIRTYPE
                archive.addfile(directory)
                item = tarfile.TarInfo("sample-abc123/src/cache.py")
                item.size = len(content)
                archive.addfile(item, io.BytesIO(content))
            entries = [{"path": "src/cache.py", "type": "blob",
                        "mode": "100644", "sha": git_blob(content)}]
            result = stage.normalize_and_verify_archive(archive_path, normalized,
                                                        entries)
            self.assertEqual(result["files"], 1)
            self.assertTrue(result["complete_regular_blob_match"])
            with tarfile.open(normalized) as archive:
                self.assertEqual([m.name for m in archive.getmembers()],
                                 ["src/cache.py"])

    def test_oversized_blob_is_verified_but_omitted_with_small_files_retained(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive_path = root / "source.tar.gz"
            normalized = root / "normalized.tar"
            small = b"def usable(): return True\n"
            large = b"x" * (stage.MAX_FILE_BYTES + 37)
            with tarfile.open(archive_path, "w:gz") as archive:
                for name, content in (("src/usable.py", small),
                                      ("src/generated.py", large)):
                    item = tarfile.TarInfo(f"repo/{name}")
                    item.size = len(content)
                    archive.addfile(item, io.BytesIO(content))
            entries = [
                {"path": "src/usable.py", "type": "blob", "mode": "100644",
                 "sha": git_blob(small)},
                {"path": "src/generated.py", "type": "blob", "mode": "100644",
                 "sha": git_blob(large)},
            ]

            result = stage.normalize_and_verify_archive(archive_path, normalized,
                                                        entries)

            self.assertEqual(result["files"], 2)
            self.assertEqual(result["normalized_file_count"], 1)
            self.assertEqual(result["omitted_oversized_file_count"], 1)
            self.assertEqual(result["omitted_oversized_bytes"], len(large))
            self.assertEqual(result["oversized_source_coverage"], {
                "verified_omitted_files": 1,
                "verified_omitted_bytes": len(large),
            })
            self.assertTrue(result["complete_regular_blob_match"])
            self.assertFalse(result["normalized_snapshot_complete_tree"])
            with tarfile.open(normalized) as archive:
                members = archive.getmembers()
                self.assertEqual([member.name for member in members],
                                 ["src/usable.py"])
                self.assertEqual(archive.extractfile(members[0]).read(), small)

    def test_mismatched_oversized_blob_is_rejected_after_streaming(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive_path = root / "source.tar.gz"
            normalized = root / "normalized.tar"
            data = b"x" * (stage.MAX_FILE_BYTES + 1)
            with tarfile.open(archive_path, "w:gz") as archive:
                item = tarfile.TarInfo("repo/src/large.py")
                item.size = len(data)
                archive.addfile(item, io.BytesIO(data))
            entries = [{"path": "src/large.py", "type": "blob",
                        "mode": "100644", "sha": "0" * 40}]
            with self.assertRaisesRegex(stage.StageError, "do not match"):
                stage.normalize_and_verify_archive(archive_path, normalized,
                                                   entries)

    def test_member_hash_reads_are_bounded_and_expanded_cap_still_applies(self):
        class ReadRecorder(io.BytesIO):
            def __init__(self, value):
                super().__init__(value)
                self.read_sizes = []

            def read(self, size=-1):
                self.read_sizes.append(size)
                return super().read(size)

        data = b"z" * (stage.MAX_FILE_BYTES + 1)
        stream = ReadRecorder(data)
        actual, retained = stage._read_and_hash_member(
            stream, len(data), 40, retain=False)
        self.assertEqual(actual, git_blob(data))
        self.assertIsNone(retained)
        self.assertTrue(stream.read_sizes)
        self.assertLessEqual(max(stream.read_sizes), stage.HASH_CHUNK_BYTES)

        with tempfile.TemporaryDirectory() as temp:
            archive_path = Path(temp) / "source.tar.gz"
            normalized = Path(temp) / "normalized.tar"
            data = b"a" * 31
            with tarfile.open(archive_path, "w:gz") as archive:
                item = tarfile.TarInfo("repo/src/too-large.py")
                item.size = len(data)
                archive.addfile(item, io.BytesIO(data))
            entries = [{"path": "src/too-large.py", "type": "blob",
                        "mode": "100644", "sha": git_blob(data)}]
            original_limit = stage.MAX_TOTAL_BYTES
            stage.MAX_TOTAL_BYTES = 30
            try:
                with self.assertRaisesRegex(stage.StageError, "256 MiB"):
                    stage.normalize_and_verify_archive(archive_path, normalized,
                                                       entries)
            finally:
                stage.MAX_TOTAL_BYTES = original_limit

    def test_archive_traversal_and_unpinned_bytes_are_rejected(self):
        for unsafe in ("/absolute.py", "src//empty.py", "src/./dot.py"):
            with self.subTest(path=unsafe):
                with self.assertRaises(stage.StageError):
                    stage._safe_relative(unsafe)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive_path = root / "source.tar.gz"
            normalized = root / "normalized.tar"
            content = b"def safe(): pass\n"
            with tarfile.open(archive_path, "w:gz") as archive:
                item = tarfile.TarInfo("repo/../escape.py")
                item.size = len(content)
                archive.addfile(item, io.BytesIO(content))
            with self.assertRaisesRegex(stage.StageError, "traversal"):
                stage.normalize_and_verify_archive(archive_path, normalized, [])

            with tarfile.open(archive_path, "w:gz") as archive:
                item = tarfile.TarInfo("repo/src/safe.py")
                item.size = len(content)
                archive.addfile(item, io.BytesIO(content))
            entries = [{"path": "src/safe.py", "type": "blob",
                        "mode": "100644", "sha": "0" * 40}]
            with self.assertRaisesRegex(stage.StageError, "do not match"):
                stage.normalize_and_verify_archive(archive_path, normalized,
                                                   entries)

    def test_public_summary_contains_only_aggregate_fields(self):
        row = {
            "instance_id": "private-pair", "repo": "private-owner/private-repo",
            "stage_status": "ready", "snapshot_path": "/private/path/source.tar",
            "snapshot_sha256": "a" * 64, "elapsed_seconds": 1.25,
            "provenance": {"blob_count": 4, "gitlinks": 1,
                           "normalized_file_count": 3,
                           "omitted_oversized_file_count": 1,
                           "omitted_oversized_bytes": 700000,
                           "raw_archive_bytes": 100, "archive_request_seconds": 0.5},
        }
        encoded = json.dumps(stage.public_summary([row], "b" * 64, "c" * 64))
        for private_value in ("private-pair", "private-owner", "private-repo",
                              "/private/path", "source.tar"):
            self.assertNotIn(private_value, encoded)
        self.assertIn('"verified_blob_count": 4', encoded)
        self.assertIn('"omitted_oversized_source_file_count": 1', encoded)
        self.assertIn('"omitted_oversized_source_bytes": 700000', encoded)

    def test_prior_compatible_small_snapshot_is_versioned_for_reuse(self):
        row = {
            "stage_status": "ready",
            "provenance": {
                "complete_regular_blob_match": True,
                "files": 4,
                "blob_count": 4,
            },
        }
        compatible = stage._compatible_prior_row(row)
        self.assertEqual(compatible["provenance"]["staging_policy_version"],
                         stage.STAGING_POLICY_VERSION)
        self.assertEqual(compatible["provenance"]["omitted_oversized_file_count"], 0)
        self.assertFalse(compatible["provenance"]["normalized_snapshot_complete_tree"])
        self.assertIsNone(stage._compatible_prior_row({
            "provenance": {"complete_regular_blob_match": False,
                           "files": 4, "blob_count": 4},
        }))

    def test_prior_manifest_with_unknown_policy_is_invalidated(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "prior.json"
            document = {
                "schema": stage.SCHEMA,
                "staging_policy_version": "unknown-policy-v9",
                "input_history_sha256": "a" * 64,
                "source_manifest_sha256": "b" * 64,
                "table_sha256": "c" * 64,
                "pairs": [{"instance_id": "pair"}],
            }
            stage.atomic_json(path, document)
            self.assertEqual(stage._load_prior(
                path, "a" * 64, "b" * 64, "c" * 64), {})

    def test_offline_summary_drops_pair_ids_and_candidate_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "offline.json"
            manifest_sha = "d" * 64
            path.write_text(json.dumps({
                "schema": "source-retrieval-shard-v1",
                "manifest_sha256": manifest_sha,
                "rows": [{"instance_id": "private-pair", "repo": "owner/repo",
                          "status": "ok", "candidates_a": [{"path": "secret/path.py"}],
                          "candidates_b": []}],
            }), encoding="utf-8")
            summary = stage.public_summary([], "a" * 64, "b" * 64,
                                           offline_results=path,
                                           stage_manifest_sha=manifest_sha)
            encoded = json.dumps(summary)
            for private_value in ("private-pair", "owner/repo", "secret/path.py"):
                self.assertNotIn(private_value, encoded)
            self.assertEqual(summary["offline_reader"]["status_counts"], {"ok": 1})
            self.assertEqual(summary["offline_reader"]["candidate_entries_a"], 1)
            with self.assertRaisesRegex(stage.StageError, "different stage manifest"):
                stage.summarize_offline_results(path, "e" * 64)

    def test_reader_size_exclusion_has_a_stable_aggregate_code(self):
        self.assertEqual(stage.exclusion_code(
            stage.StageError("archive file exceeds the 512 KiB cap")),
            "reader_file_size_limit")


if __name__ == "__main__":
    unittest.main()
