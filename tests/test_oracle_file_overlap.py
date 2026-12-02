"""Fixture tests for the oracle file-overlap diagnostic."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from experiment_oracle_file_overlap import (  # noqa: E402
    PROTOCOL_VERSION,
    ProtocolFailure,
    churn_weight,
    oracle_scores,
    top_tail,
    verify_protocol,
)


def test_oracle_scores_counts_operation_mix():
    scores = oracle_scores(
        [{"path": "a.py", "status": "modified", "additions": 10, "deletions": 2},
         {"path": "b.py", "status": "added", "additions": 5, "deletions": 0},
         {"path": "d.py", "status": "removed", "additions": 0, "deletions": 9}],
        [{"path": "a.py", "status": "modified", "additions": 1, "deletions": 1},
         {"path": "c.py", "status": "added", "additions": 0, "deletions": 0},
         {"path": "d.py", "status": "modified", "additions": 2, "deletions": 0}])
    assert abs(scores["oracle_file_jaccard"] - 2 / 4) < 1e-9
    assert scores["oracle_both_modify"] == 1
    assert scores["oracle_add_add"] == 0
    assert scores["shared_paths"] == 2
    assert scores["files_a"] == 3 and scores["files_b"] == 3
    expected_churn = (min(1, 12 / 50) * min(1, 2 / 50)
                      + min(1, 9 / 50) * min(1, 2 / 50))
    assert abs(scores["oracle_churn_shared"] - expected_churn) < 1e-9
    assert scores["op_pairs"] == {"modified|modified": 1, "removed|modified": 1}


def test_oracle_scores_empty_side_is_zero():
    scores = oracle_scores([], [{"path": "a.py", "status": "added",
                                 "additions": 1, "deletions": 0}])
    assert scores["oracle_file_jaccard"] == 0.0
    assert scores["shared_paths"] == 0


def test_churn_weight_saturates():
    assert churn_weight(100, 100) == 1.0
    assert churn_weight(0, 0) == 0.0
    assert churn_weight(25, 0) == 0.5


def test_top_tail_tie_aware_expected_positives():
    result = top_tail([1, 0, 1, 0], [0.9, 0.9, 0.5, 0.1], 0.5)
    assert result["pairs"] == 2
    assert result["expected_positives"] == pytest.approx(1.0)


def test_protocol_hash_roundtrip(tmp_path):
    doc = {"protocol_version": PROTOCOL_VERSION, "nested": {"a": 1}}
    body = json.dumps(doc, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode()
    doc["protocol_sha256"] = hashlib_sha(body)
    path = tmp_path / "p.json"
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    assert verify_protocol(path)["protocol_version"] == PROTOCOL_VERSION
    doc["nested"]["a"] = 2
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    with pytest.raises(ProtocolFailure):
        verify_protocol(path)


def hashlib_sha(body: bytes) -> str:
    import hashlib
    return hashlib.sha256(body).hexdigest()
