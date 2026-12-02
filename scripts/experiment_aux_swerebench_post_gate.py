#!/usr/bin/env python3
"""One post-gate exploratory downstream conflict-overlap check.

The original external gate failed. This is not stage 2 and not confirmatory.
It applies the retained 62-fit external ranker coefficients unchanged to the
canonical strict natural development cohort. Scores are frozen before labels
are joined. No retraining, tuning, blend, solver call or sealed data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path, PurePosixPath

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from collisionguard.aux_swerebench_ranker import (  # noqa: E402
    FEATURES,
    TOP_K,
    score_paths,
    task_candidates,
)
from collisionguard.prestart_learned import (  # noqa: E402
    MAX_FILES,
    SKIP_DIRS,
    GuardError,
    ProtocolError,
    _ignored,
    _timing_summary,
    attach_dev_labels,
    load_dev_cohort,
    sha256_file,
)
from evaltools.bootstrap import cluster_bootstrap, paired_difference  # noqa: E402
from evaltools.metrics import average_precision, prevalence  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

PROTOCOL_VERSION = "aux-swerebench-ranker-post-gate-dev-1"
BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20261205
MIN_PAIRS = 16
PRIVATE_ROOT = Path("/home/satyal/cse-572/Project/data/private")


class PostGateError(RuntimeError):
    pass


def canonical_path(value) -> str | None:
    if type(value) is not str or not value or "\\" in value or "\0" in value:
        return None
    if value.startswith("/") or value.endswith("/"):
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        return None
    if any(part in ("", ".", "..") for part in value.split("/")):
        return None
    return value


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
        raise PostGateError("post-gate protocol hash mismatch")
    if document.get("protocol_version") != PROTOCOL_VERSION:
        raise PostGateError("unexpected post-gate protocol version")
    return document


def path_inventory(row: dict) -> tuple[list[str], float]:
    started = time.perf_counter()
    path = Path(row["snapshot_path"])
    kind = row.get("snapshot_kind")
    paths = []
    if kind == "directory":
        if path.is_symlink() or not path.is_dir():
            raise PostGateError("snapshot directory is missing")
        for current, dirs, names in os.walk(path, topdown=True,
                                            followlinks=False):
            current_path = Path(current)
            dirs[:] = sorted(name for name in dirs
                             if name.lower() not in SKIP_DIRS)
            if any((current_path / name).is_symlink() for name in dirs):
                raise PostGateError("snapshot has a symlink directory")
            for name in sorted(names):
                item = current_path / name
                relative = PurePosixPath(
                    item.relative_to(path).as_posix())
                if _ignored(relative):
                    continue
                if item.is_symlink() or not item.is_file():
                    raise PostGateError("snapshot has a non-regular file")
                value = canonical_path(relative.as_posix())
                if value is not None:
                    paths.append(value)
                if len(paths) > MAX_FILES:
                    raise PostGateError("snapshot exceeds the file cap")
    elif kind == "tar":
        if not path.is_file():
            raise PostGateError("snapshot archive is missing")
        if sha256_file(path) != row.get("snapshot_sha256"):
            raise PostGateError("snapshot archive digest mismatch")
        with tarfile.open(path, mode="r|*") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                value = canonical_path(member.name.removeprefix("./"))
                if value is None or _ignored(PurePosixPath(value)):
                    continue
                paths.append(value)
                if len(paths) > MAX_FILES:
                    raise PostGateError("snapshot exceeds the file cap")
    else:
        raise PostGateError("unknown snapshot kind")
    if not paths:
        raise PostGateError("snapshot has no eligible paths")
    if len(paths) != len(set(paths)):
        raise PostGateError("snapshot has duplicate paths")
    return sorted(set(paths)), time.perf_counter() - started


def top_tail(labels, scores, fraction):
    """Tie-aware expected positives in the top fraction."""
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
        position = end
    return {
        "pairs": count,
        "expected_positives": expected,
        "precision": expected / count,
        "recall": expected / positives if positives else None,
    }


def evaluate(rows, labels, learned, fixed) -> dict:
    clusters = [row["repo"] for row in rows]
    y = [labels[row["instance_id"]] for row in rows]
    if len(y) < MIN_PAIRS:
        raise PostGateError("fewer than 16 scored pairs")
    if len(set(y)) < 2:
        raise PostGateError("scored cohort lacks both outcome classes")
    result = {
        "pairs": len(rows),
        "repositories": len({row["repo"] for row in rows}),
        "conflicts": sum(y),
        "prevalence": prevalence(y),
        "learned": {},
        "fixed": {},
        "paired": {},
        "bootstrap": {
            "unit": "repository", "resamples": BOOTSTRAP,
            "seed": BOOTSTRAP_SEED,
        },
    }
    for name, scores in (("learned", learned), ("fixed", fixed)):
        result[name] = {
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
    result["paired"]["ap_difference"] = paired_difference(
        y, learned, fixed, clusters, average_precision,
        n_boot=BOOTSTRAP, seed=BOOTSTRAP_SEED)
    result["paired"]["auc_difference"] = paired_difference(
        y, learned, fixed, clusters, roc_auc_score,
        n_boot=BOOTSTRAP, seed=BOOTSTRAP_SEED)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / (
        "data/natural-cohort-2026-11/"
        "aux-swerebench-ranker-post-gate-protocol.json"))
    parser.add_argument("--out", type=Path, default=ROOT / (
        "data/natural-cohort-2026-11/"
        "aux-swerebench-ranker-post-gate-result.json"))
    parser.add_argument("--score-out", type=Path, default=PRIVATE_ROOT / (
        "research/natural-cohort-2026-11/"
        "post-gate-ranker-overlap-scores.json"))
    parser.add_argument("--authorize-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.authorize_run:
        raise SystemExit("--authorize-run is required")
    started = time.perf_counter()
    protocol = verify_protocol(args.protocol)
    protocol_sha = protocol["protocol_sha256"]

    result_path = resolve(protocol["model"]["source_path"])
    if sha256_file(result_path) != protocol["model"]["source_sha256"]:
        raise SystemExit("model result hash changed")
    result_doc = json.loads(result_path.read_text(encoding="utf-8"))
    model = result_doc["model"]
    if list(model.get("features", [])) != list(FEATURES):
        raise SystemExit("feature order mismatch")
    if model.get("training_tasks") != 62 or result_doc["stage"]["fit_tasks"] != 62:
        raise SystemExit("model was not fitted on 62 tasks")
    if len(model["coefficients"]) != len(FEATURES):
        raise SystemExit("coefficient width mismatch")

    prestart = resolve(protocol["cohort"]["prestart_protocol_path"])
    if sha256_file(prestart) != protocol["cohort"]["prestart_protocol_sha256"]:
        raise SystemExit("prestart protocol changed")
    prestart_doc = json.loads(prestart.read_text(encoding="utf-8"))
    inputs = prestart_doc["inputs"]
    table_path = resolve(inputs["private_table_path"])
    sealed_path = resolve(inputs["sealed_split_path"])
    stage_path = resolve(inputs["stage_manifest_path"])
    for key, path in (("private_table", table_path),
                      ("sealed_split", sealed_path),
                      ("stage_manifest", stage_path)):
        if sha256_file(path) != inputs[f"{key}_sha256"]:
            raise SystemExit(f"{key} hash changed")

    records, audit = load_dev_cohort(
        table_path, sealed_path, stage_path, require_snapshot=True)
    if any(record["instance_id"] in set(
            json.loads(sealed_path.read_text())["test_ids"])
            for record in records):
        raise SystemExit("sealed ID reached the cohort")
    strict = [row for row in records if row["strict"]]
    if len(strict) != 60:
        raise SystemExit(f"strict cohort count changed: {len(strict)}")

    derived_rows_path = Path(
        "/home/satyal/collisionguard-private/aux-swerebench-dev-20261202/"
        "derived-20261202/derived-rows.jsonl")
    if not derived_rows_path.is_file():
        raise SystemExit("training rows are missing")
    if sha256_file(derived_rows_path) != protocol[
            "training_selection"]["derived_rows_sha256"]:
        raise SystemExit("training rows hash changed")
    training_ids = set()
    training_repos = set()
    check_ids = set()
    check_repos = set()
    with derived_rows_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["split"] == "fit":
                training_ids.add(row["task_id"])
                training_repos.add(row["repo"].casefold())
            elif row["split"] == "check":
                check_ids.add(row["task_id"])
                check_repos.add(row["repo"].casefold())
    kept = []
    dropped = Counter()
    for row in strict:
        repo = row["repo"].casefold()
        if row["instance_id"] in training_ids or repo in training_repos:
            dropped["external_fit_overlap"] += 1
            continue
        if row["instance_id"] in check_ids or repo in check_repos:
            dropped["external_check_overlap"] += 1
            continue
        kept.append(row)
    if len(kept) < MIN_PAIRS:
        raise SystemExit("too few pairs after overlap exclusion")

    scored = []
    inventory_seconds = 0.0
    for row in kept:
        paths, seconds = path_inventory(row)
        inventory_seconds += seconds
        pair = {"instance_id": row["instance_id"], "repo": row["repo"]}
        top = {}
        for side in ("a", "b"):
            fake = {
                "task_id": f"{row['instance_id']}:{side}",
                "tree_paths": paths,
                "task_text": row[f"task_{side}"],
                "changed_paths": [],
            }
            candidate = task_candidates(fake)
            top[side] = {
                "learned": score_paths(candidate, model),
                "fixed": candidate["char_top5"],
                "seconds": candidate["seconds"],
                "char_seconds": candidate["char_seconds"],
            }
        pair["score_learned"] = len(
            set(top["a"]["learned"]) & set(top["b"]["learned"]))
        pair["score_fixed"] = len(
            set(top["a"]["fixed"]) & set(top["b"]["fixed"]))
        pair["path_count"] = len(paths)
        pair["seconds_learned"] = sum(
            top[side]["seconds"] for side in ("a", "b"))
        pair["seconds_fixed"] = sum(
            top[side]["char_seconds"] for side in ("a", "b"))
        scored.append(pair)

    args.score_out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    score_doc = {
        "schema": "collisionguard-post-gate-overlap-scores-v1",
        "protocol_sha256": protocol_sha,
        "pairs": scored,
    }
    score_bytes = (json.dumps(score_doc, sort_keys=True, indent=2) + "\n").encode()
    args.score_out.write_bytes(score_bytes)
    os.chmod(args.score_out, 0o600)
    score_sha = hashlib.sha256(score_bytes).hexdigest()

    labels = attach_dev_labels(kept, table_path, sealed_path)
    learned = [row["score_learned"] for row in scored]
    fixed = [row["score_fixed"] for row in scored]
    metric = evaluate(scored, labels, learned, fixed)
    learned_latencies = [row["seconds_learned"] for row in scored]
    fixed_latencies = [row["seconds_fixed"] for row in scored]
    path_counts = [row["path_count"] for row in scored]
    output = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": protocol_sha,
        "protocol_path": str(args.protocol),
        "status": "post_gate_exploratory_not_confirmatory",
        "generated_at": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(),
        "model": {
            "source_sha256": protocol["model"]["source_sha256"],
            "training_tasks": 62,
            "assigned_fit_tasks": 64,
            "fit_attrition": 2,
            "retrained": False,
            "features": list(FEATURES),
        },
        "cohort": {
            "sealed_manifest_sha256": audit["sealed_manifest_sha256"],
            "dev_ids": audit["dev_ids"],
            "test_ids": audit["test_ids"],
            "strict_assigned_pairs": len(strict),
            "strict_assigned_repositories": len({r["repo"] for r in strict}),
            "pairs_scored": len(scored),
            "repositories_scored": metric["repositories"],
            "conflicts": metric["conflicts"],
            "prevalence": metric["prevalence"],
            "dropped": dict(dropped),
            "coverage": len(scored) / len(strict),
            "mean_paths": sum(path_counts) / len(path_counts),
            "min_paths": min(path_counts),
            "max_paths": max(path_counts),
        },
        "scores": {
            "learned": {
                "average_precision": metric["learned"]["average_precision"],
                "average_precision_interval": metric["learned"]["ap_interval"],
                "roc_auc": metric["learned"]["roc_auc"],
                "roc_auc_interval": metric["learned"]["auc_interval"],
                "top_20_percent": metric["learned"]["top_20_percent"],
            },
            "fixed": {
                "average_precision": metric["fixed"]["average_precision"],
                "average_precision_interval": metric["fixed"]["ap_interval"],
                "roc_auc": metric["fixed"]["roc_auc"],
                "roc_auc_interval": metric["fixed"]["auc_interval"],
                "top_20_percent": metric["fixed"]["top_20_percent"],
            },
            "paired": metric["paired"],
            "bootstrap": metric["bootstrap"],
        },
        "latency": {
            "inventory_seconds_total": inventory_seconds,
            "learned": _timing_summary(learned_latencies),
            "fixed": _timing_summary(fixed_latencies),
            "elapsed_seconds": time.perf_counter() - started,
            "processes": 1,
            "blas_threads": 1,
            "api_spend_usd": 0.0,
        },
        "score_file": {
            "path": str(args.score_out),
            "sha256": score_sha,
            "row_level": True,
            "private": True,
        },
        "support": {
            "conflicts": metric["conflicts"],
            "pairs": metric["pairs"],
            "note": "nine conflicts is below a confident-claim support gate; report positive, negative or null equally",
        },
        "privacy": {
            "aggregate_only": True,
            "row_level_outputs": False,
            "sealed_included": False,
        },
        "limits": [
            "Post-gate exploratory downstream check, not stage 2 and not confirmatory.",
            "The original external gate failed; this result cannot reverse it.",
            "No retraining, tuning, blend, calibration, solver call or sealed data.",
            "The 64/32 cap-violating stage and its result are not used.",
            "Strict cohort uses both issues before the earlier PR; timing is a proxy, not a dispatch timestamp.",
            "External development evidence only; no product or dispatch benefit claim.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    print(json.dumps({
        "cohort": output["cohort"],
        "learned": output["scores"]["learned"],
        "fixed": output["scores"]["fixed"],
        "paired": output["scores"]["paired"],
        "latency": output["latency"],
        "score_file_sha256": score_sha,
        "output": str(args.out),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (PostGateError, GuardError, ProtocolError, FileNotFoundError) as exc:
        raise SystemExit(f"error: {exc}") from exc
