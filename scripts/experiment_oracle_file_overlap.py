#!/usr/bin/env python3
"""Common-base oracle file-overlap diagnostic (protocol oracle-file-overlap-dev-1).

Uses actual historical changed-file lists as offline diagnostic supervision to
bound what perfect file-level localization could achieve on the strict
prestart development cohort. Scores are written before labels are attached.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from collisionguard.prestart_learned import (  # noqa: E402
    attach_dev_labels,
    load_dev_cohort,
    sha256_file,
)
from evaltools.bootstrap import cluster_bootstrap, paired_difference  # noqa: E402
from evaltools.metrics import average_precision, prevalence  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

PROTOCOL_VERSION = "oracle-file-overlap-dev-1"
BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20261206
EMBED_SCORE_SCHEMA = "collisionguard-swerank-embed-dev-scores-v1"
EXPECTED_MODEL_REVISION = "745d2a06103a66d3cfa600aa52fc0d3523010daa"
PRIVATE_ROOT = Path("/home/satyal/cse-572/Project/data/private")


class ProtocolFailure(RuntimeError):
    pass


def resolve(relative: str) -> Path:
    local = ROOT / relative
    if local.exists():
        return local
    prefix = "data/private/"
    if relative.startswith(prefix):
        candidate = PRIVATE_ROOT / relative[len(prefix):]
        if candidate.exists():
            return candidate
    raise FileNotFoundError(relative)


def verify_protocol(path: Path) -> dict:
    document = json.loads(path.read_text(encoding="utf-8"))
    expected = document.get("protocol_sha256")
    body = {key: value for key, value in document.items()
            if key != "protocol_sha256"}
    actual = hashlib.sha256(json.dumps(
        body, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False).encode()).hexdigest()
    if expected != actual:
        raise ProtocolFailure("protocol hash mismatch")
    if document.get("protocol_version") != PROTOCOL_VERSION:
        raise ProtocolFailure("unexpected protocol version")
    return document


def churn_weight(additions: float, deletions: float) -> float:
    return min(1.0, (additions + deletions) / 50.0)


def oracle_scores(files_a: list[dict], files_b: list[dict]) -> dict:
    map_a = {entry["path"]: entry for entry in files_a
             if isinstance(entry, dict) and isinstance(entry.get("path"), str)}
    map_b = {entry["path"]: entry for entry in files_b
             if isinstance(entry, dict) and isinstance(entry.get("path"), str)}
    shared = set(map_a) & set(map_b)
    union = set(map_a) | set(map_b)
    both_modify = 0
    add_add = 0
    churn = 0.0
    op_pairs = {}
    for path in shared:
        status_a = map_a[path].get("status")
        status_b = map_b[path].get("status")
        op_pairs[f"{status_a}|{status_b}"] = op_pairs.get(
            f"{status_a}|{status_b}", 0) + 1
        if status_a == "modified" and status_b == "modified":
            both_modify += 1
        if status_a == "added" and status_b == "added":
            add_add += 1
        churn += (churn_weight(map_a[path].get("additions") or 0.0,
                               map_a[path].get("deletions") or 0.0)
                  * churn_weight(map_b[path].get("additions") or 0.0,
                                 map_b[path].get("deletions") or 0.0))
    return {
        "oracle_file_jaccard": len(shared) / len(union) if union else 0.0,
        "oracle_both_modify": both_modify,
        "oracle_add_add": add_add,
        "oracle_churn_shared": churn,
        "shared_paths": len(shared),
        "files_a": len(map_a),
        "files_b": len(map_b),
        "op_pairs": op_pairs,
    }


def top_tail(labels, scores, fraction):
    count = max(1, math.ceil(len(labels) * fraction))
    order = sorted(range(len(labels)), key=lambda i: -scores[i])
    positives = sum(labels)
    expected = 0.0
    remaining = count
    position = 0
    while remaining > 0 and position < len(order):
        boundary = scores[order[position]]
        end = position + 1
        while end < len(order) and scores[order[end]] == boundary:
            end += 1
        group = order[position:end]
        take = min(remaining, len(group))
        expected += take * sum(labels[i] for i in group) / len(group)
        remaining -= take
        position += end - position
    return {
        "pairs": count,
        "expected_positives": expected,
        "precision": expected / count,
        "recall": expected / positives if positives else None,
    }


def evaluate(rows, labels, comparators) -> dict:
    clusters = [row["repo"] for row in rows]
    y = [labels[row["instance_id"]] for row in rows]
    result = {
        "pairs": len(rows),
        "repositories": len(set(clusters)),
        "conflicts": sum(y),
        "prevalence": prevalence(y),
        "comparators": {},
        "paired": {},
        "bootstrap": {"unit": "repository", "resamples": BOOTSTRAP,
                      "seed": BOOTSTRAP_SEED},
    }
    for name, scores in comparators.items():
        result["comparators"][name] = {
            "average_precision": float(average_precision(y, scores)),
            "roc_auc": float(roc_auc_score(y, scores)),
            "top_20_percent": top_tail(y, scores, 0.20),
            "ap_interval": cluster_bootstrap(
                y, scores, clusters, average_precision,
                n_boot=BOOTSTRAP, seed=BOOTSTRAP_SEED),
            "auc_interval": cluster_bootstrap(
                y, scores, clusters, roc_auc_score,
                n_boot=BOOTSTRAP, seed=BOOTSTRAP_SEED),
        }
    oracle_names = [name for name in comparators if name.startswith("oracle_")]
    predicted_names = [name for name in comparators if not name.startswith("oracle_")]
    for oracle in oracle_names:
        for predicted in predicted_names:
            key = f"{oracle}_minus_{predicted}"
            result["paired"][key + "_ap"] = paired_difference(
                y, comparators[oracle], comparators[predicted], clusters,
                average_precision, n_boot=BOOTSTRAP, seed=BOOTSTRAP_SEED)
            result["paired"][key + "_auc"] = paired_difference(
                y, comparators[oracle], comparators[predicted], clusters,
                roc_auc_score, n_boot=BOOTSTRAP, seed=BOOTSTRAP_SEED)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / (
        "data/natural-cohort-2026-11/oracle-file-overlap-dev-protocol.json"))
    parser.add_argument("--embed-scores", type=Path, default=PRIVATE_ROOT / (
        "research/natural-cohort-2026-11/swerank-embed-dev-scores.json"))
    parser.add_argument("--out", type=Path, default=ROOT / (
        "data/natural-cohort-2026-11/oracle-file-overlap-dev-result.json"))
    parser.add_argument("--rows-out", type=Path, default=PRIVATE_ROOT / (
        "research/natural-cohort-2026-11/oracle-file-overlap-dev-rows.json"))
    parser.add_argument("--authorize-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.authorize_run:
        raise SystemExit("--authorize-run is required")
    started = time.perf_counter()
    protocol = verify_protocol(args.protocol)
    embed_doc = json.loads(args.embed_scores.read_text(encoding="utf-8"))
    if embed_doc.get("schema") != EMBED_SCORE_SCHEMA:
        raise SystemExit("embed score schema mismatch")
    if embed_doc.get("protocol_version") != "swerank-embed-dev-1":
        raise SystemExit("embed score protocol version mismatch")
    if embed_doc.get("model_revision") != EXPECTED_MODEL_REVISION:
        raise SystemExit("embed score model revision mismatch")
    by_id = {row["instance_id"]: row for row in embed_doc["pairs"]}

    repo_data_path = PRIVATE_ROOT / "research/natural-cohort-2026-11/repo-data.jsonl"
    repo_data = {}
    with repo_data_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            repo_data[row["instance_id"]] = row

    dropped = {}
    rows = []
    for instance_id, embed_row in by_id.items():
        record = repo_data.get(instance_id)
        if record is None or record.get("status") != "ok":
            dropped["repo_data_missing_or_not_ok"] = dropped.get(
                "repo_data_missing_or_not_ok", 0) + 1
            continue
        if record.get("files_truncated") or record.get("tree_truncated"):
            dropped["truncated"] = dropped.get("truncated", 0) + 1
            continue
        files_a = record.get("files_a") or []
        files_b = record.get("files_b") or []
        if not files_a or not files_b:
            dropped["empty_changed_files"] = dropped.get(
                "empty_changed_files", 0) + 1
            continue
        scores = oracle_scores(files_a, files_b)
        rows.append({
            "instance_id": instance_id,
            "repo": embed_row["repo"],
            "score_oracle_file_jaccard": scores.pop("oracle_file_jaccard"),
            "score_oracle_both_modify": scores.pop("oracle_both_modify"),
            "score_oracle_add_add": scores.pop("oracle_add_add"),
            "score_oracle_churn_shared": scores.pop("oracle_churn_shared"),
            "oracle_detail": scores,
            "score_fixed": embed_row["score_fixed"],
            "score_learned": embed_row["score_learned"],
            "score_embed": embed_row["score_embed"],
            "score_blend": embed_row["score_blend"],
        })
    if len(rows) < 16:
        raise SystemExit("fewer than 16 scored pairs after attrition")

    comparators = {}
    for name in ("oracle_file_jaccard", "oracle_both_modify",
                 "oracle_add_add", "oracle_churn_shared",
                 "fixed", "learned", "embed", "blend"):
        key = f"score_{name}"
        comparators[name] = [row[key] for row in rows]

    # Labels are attached only after every scored ID has passed attrition.
    cohort_rows = [{"instance_id": row["instance_id"], "repo": row["repo"]}
                   for row in rows]
    labels = attach_dev_labels(
        cohort_rows,
        resolve("data/private/research/natural-cohort-2026-11/table.json"),
        resolve("data/natural-cohort-2026-11/sealed-split.json"))
    y = [labels[row["instance_id"]] for row in rows]

    conflict_shared = sum(
        1 for row, label in zip(rows, y)
        if label and row["oracle_detail"]["shared_paths"] > 0)
    clean_shared = sum(
        1 for row, label in zip(rows, y)
        if not label and row["oracle_detail"]["shared_paths"] > 0)
    op_mix = {}
    for row, label in zip(rows, y):
        for op, count in row["oracle_detail"]["op_pairs"].items():
            key = f"label_{label}:{op}"
            op_mix[key] = op_mix.get(key, 0) + count

    metric = evaluate(rows, labels, comparators)
    result = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": protocol.get("protocol_sha256"),
        "status": "exploratory_development_not_confirmatory",
        "generated_at": datetime.datetime.now(
            datetime.timezone.utc).isoformat(),
        "cohort": {
            "scored_pairs": len(rows),
            "repositories": len({row["repo"] for row in rows}),
            "conflicts": sum(y),
            "prevalence": prevalence(y),
            "dropped": dropped,
        },
        "results": metric,
        "ceiling": {
            "conflicts_with_shared_path": conflict_shared,
            "conflicts_total": sum(y),
            "clean_with_shared_path": clean_shared,
            "clean_total": sum(1 for label in y if not label),
            "operation_mix": op_mix,
        },
        "wall_seconds": time.perf_counter() - started,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    private_rows = {
        "schema": "collisionguard-oracle-file-overlap-dev-rows-v1",
        "protocol_version": PROTOCOL_VERSION,
        "rows": rows,
    }
    args.rows_out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    args.rows_out.write_bytes((json.dumps(
        private_rows, sort_keys=True, indent=2) + "\n").encode())
    os.chmod(args.rows_out, 0o600)
    print(json.dumps({"ap": {k: v["average_precision"]
                             for k, v in metric["comparators"].items()},
                      "auc": {k: v["roc_auc"]
                              for k, v in metric["comparators"].items()},
                      "ceiling": result["ceiling"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
