"""Fixture tests for the SweRankEmbed dev benchmark script."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from experiment_swerank_embed_dev import (  # noqa: E402
    DOC_CHAR_CAP,
    MAX_LENGTH,
    MODEL_REVISION,
    ProtocolFailure,
    PROTOCOL_VERSION,
    cache_key,
    canonical_path,
    overlap,
    snapshot_docs,
    top5,
    top_tail,
    verify_model_dir,
    verify_protocol,
    write_cache,
)


def _make_tar(path: Path, members: dict[str, bytes]) -> None:
    with tarfile.open(path, mode="w") as archive:
        for name, payload in members.items():
            info = tarfile.TarInfo(name="./" + name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))


def test_canonical_path_rules():
    assert canonical_path("src/a.py") == "src/a.py"
    assert canonical_path("/abs/a.py") is None
    assert canonical_path("a//b.py") is None
    assert canonical_path("a/../b.py") is None
    assert canonical_path("a\x01b") is None
    assert canonical_path("back\\slash.py") is None
    assert canonical_path("trailing/") is None


def test_snapshot_docs_matches_inventory_rules(tmp_path):
    members = {
        "src/keep.py": b"def f():\n    return 1\n",
        "src/binary.py": b"\xff\xfe\x00bad",
        "node_modules/junk.js": b"x",
        ".git/config": b"ignored dir file",
        "empty.txt": b"",
        "sub/dir/long.py": b"# " + b"x" * (DOC_CHAR_CAP * 8),
    }
    row = {"snapshot_path": str(tmp_path / "snap.tar"),
           "snapshot_kind": "tar",
           "snapshot_sha256": None}
    _make_tar(row["snapshot_path"], members)
    row["snapshot_sha256"] = sha256_file(Path(row["snapshot_path"]))
    paths, docs, seconds, replaced = snapshot_docs(row)
    assert "src/keep.py" in paths
    assert "node_modules/junk.js" not in paths
    assert ".git/config" not in paths
    by_path = dict(zip(paths, docs))
    assert by_path["src/keep.py"].startswith("src/keep.py\ndef f():")
    assert by_path["empty.txt"] == "empty.txt\n"
    assert by_path["src/binary.py"].count("\ufffd") >= 1
    assert len(by_path["sub/dir/long.py"]) <= len("sub/dir/long.py\n") + DOC_CHAR_CAP
    assert replaced == 1 and seconds >= 0.0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_cache_key_binds_model_cap_and_paths():
    base = cache_key("abc", ["a.py", "b.py"])
    assert base == cache_key("abc", ["a.py", "b.py"])
    assert base != cache_key("abd", ["a.py", "b.py"])
    assert base != cache_key("abc", ["b.py", "a.py"])
    assert MAX_LENGTH == 512 and MODEL_REVISION


def test_top5_tiebreak_is_deterministic():
    paths = ["b.py", "a.py", "c.py", "d.py", "e.py", "f.py"]
    matrix = np.array([[0.5], [0.5], [0.4], [0.3], [0.2], [0.1]], dtype=np.float16)

    class FakeEmbedder:
        def embed_query(self, text):
            return np.array([0.9], dtype=np.float16)

    assert top5(FakeEmbedder(), matrix, paths, "query") == [
        "a.py", "b.py", "c.py", "d.py", "e.py"]


def test_overlap_counts_intersection():
    assert overlap(["a", "b", "c"], ["b", "c", "d"]) == 2
    assert overlap([], []) == 0


def test_top_tail_tie_aware_expected_positives():
    labels = [1, 0, 1, 0]
    scores = [0.9, 0.9, 0.5, 0.1]
    result = top_tail(labels, scores, 0.5)
    assert result["pairs"] == 2
    assert result["expected_positives"] == pytest.approx(1.0)
    assert result["precision"] == pytest.approx(0.5)


def test_protocol_hash_roundtrip(tmp_path):
    doc = {"protocol_version": PROTOCOL_VERSION, "nested": {"a": 1}}
    body = json.dumps(doc, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode()
    doc["protocol_sha256"] = hashlib.sha256(body).hexdigest()
    path = tmp_path / "p.json"
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    assert verify_protocol(path)["protocol_version"] == PROTOCOL_VERSION
    doc["nested"]["a"] = 2
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    with pytest.raises(ProtocolFailure):
        verify_protocol(path)


def test_write_cache_roundtrip(tmp_path):
    # Regression: np.savez appends ".npz" to a bare ".tmp" stem, so the
    # old two-step write raised FileNotFoundError on every cold cache.
    cache_path = tmp_path / "abc123.npz"
    paths = ["a.py", "b.py"]
    matrix = np.zeros((2, 4), dtype="float16")
    write_cache(cache_path, paths, matrix)
    assert cache_path.is_file()
    with np.load(cache_path, allow_pickle=True) as blob:
        assert list(blob["paths"]) == paths
        assert blob["emb"].shape == (2, 4)
    assert not list(tmp_path.glob("*.tmp*"))


def test_verify_model_dir_rejects_changed_file(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    pin_path = tmp_path / "model-pin.json"
    pin_path.write_text(json.dumps(
        {"local_dir_sha256": {"config.json": "0" * 64}}))
    with pytest.raises(ProtocolFailure, match="hash changed"):
        verify_model_dir(model_dir, pin_path)
    good = tmp_path / "good-pin.json"
    good.write_text(json.dumps(
        {"local_dir_sha256":
         {"config.json": hashlib.sha256(b"{}").hexdigest()}}))
    assert verify_model_dir(model_dir, good) == {
        "config.json": hashlib.sha256(b"{}").hexdigest()}
