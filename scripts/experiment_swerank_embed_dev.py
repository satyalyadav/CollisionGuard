#!/usr/bin/env python3
"""SweRankEmbed-Small dev-cohort benchmark (protocol swerank-embed-dev-1).

Benchmarks the pinned SweRankEmbed-Small encoder against the unchanged fixed
lexical ranker and the retained 62-fit external ranker on the canonical strict
prestart development cohort. Scores are computed and written before labels are
attached. Exploratory development evidence, not confirmatory.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import resource
import sys
import tarfile
import time
from pathlib import Path, PurePosixPath

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from collisionguard.aux_swerebench_ranker import (  # noqa: E402
    FEATURES,
    TOP_K,
    score_paths,
    task_candidates,
)
from collisionguard.prestart_learned import (  # noqa: E402
    MAX_FILES,
    ProtocolError,
    _ignored,
    attach_dev_labels,
    load_dev_cohort,
    sha256_file,
)
from evaltools.bootstrap import cluster_bootstrap, paired_difference  # noqa: E402
from evaltools.metrics import average_precision, prevalence  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

PROTOCOL_VERSION = "swerank-embed-dev-1"
BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20261206
MIN_PAIRS = 16
PRIVATE_ROOT = Path("/home/satyal/cse-572/Project/data/private")
MODEL_REVISION = "745d2a06103a66d3cfa600aa52fc0d3523010daa"
REMOTE_CODE_REVISION = "92d97331f1f4"
QUERY_PREFIX = "Represent this query for searching relevant code: "
DOC_CHAR_CAP = 4000
BATCH_SIZE = 64
MAX_LENGTH = 512
POST_GATE_EXPECTED = {
    "fixed": {"average_precision": 0.176, "roc_auc": 0.446},
    "learned": {"average_precision": 0.204, "roc_auc": 0.532},
}
# Comparator regression checks compare against the checkpoint document's
# values, which are rounded to three decimals.
REGRESSION_TOL = 5e-4


def verify_model_dir(model_dir: Path, pin_path: Path) -> dict:
    """Check the local model dir against the pin's recorded local hashes."""
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    local = pin.get("local_dir_sha256")
    if not local:
        raise ProtocolFailure(
            "model pin lacks local_dir_sha256; regenerate the pin file")
    checked = {}
    for name, want in sorted(local.items()):
        got = sha256_file(model_dir / name)
        checked[name] = got
        if got != want:
            raise ProtocolFailure(f"model file {name} hash changed")
    return checked

torch = None


class ProtocolFailure(RuntimeError):
    pass


def lazy_torch():
    global torch
    if torch is None:
        import torch as _torch
        torch = _torch
    return torch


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
        raise ProtocolFailure("protocol hash mismatch")
    if document.get("protocol_version") != PROTOCOL_VERSION:
        raise ProtocolFailure("unexpected protocol version")
    return document


def snapshot_docs(row: dict) -> tuple[list[str], list[str], float, int]:
    """Canonical path list (same rules as the post-gate inventory) plus the
    document text per path, read in a second pass that must match exactly."""
    started = time.perf_counter()
    path = Path(row["snapshot_path"])
    kind = row.get("snapshot_kind")
    paths = []
    if kind == "tar":
        if not path.is_file():
            raise ProtocolFailure("snapshot archive is missing")
        if sha256_file(path) != row.get("snapshot_sha256"):
            raise ProtocolFailure("snapshot archive digest mismatch")
        with tarfile.open(path, mode="r|*") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                value = canonical_path(member.name.removeprefix("./"))
                if value is None or _ignored(PurePosixPath(value)):
                    continue
                paths.append(value)
                if len(paths) > MAX_FILES:
                    raise ProtocolFailure("snapshot exceeds the file cap")
    else:
        raise ProtocolFailure(f"unsupported snapshot kind: {kind}")
    paths = sorted(set(paths))
    if not paths:
        raise ProtocolFailure("snapshot has no eligible paths")
    docs: dict[str, str] = {}
    replaced = 0
    with tarfile.open(path, mode="r|*") as archive:
        for member in archive:
            if not member.isfile():
                continue
            value = canonical_path(member.name.removeprefix("./"))
            if value is None or value not in paths:
                continue
            handle = archive.extractfile(member)
            if handle is None:
                docs[value] = value
                continue
            raw = handle.read(DOC_CHAR_CAP * 4 + 1024)
            text = raw.decode("utf-8", errors="replace")
            if "\ufffd" in text:
                replaced += 1
            docs[value] = f"{value}\n{text[:DOC_CHAR_CAP]}"
    missing = [p for p in paths if p not in docs]
    if missing:
        raise ProtocolFailure(f"content pass missed {len(missing)} paths")
    return paths, [docs[p] for p in paths], time.perf_counter() - started, replaced


class Embedder:
    """Pinned SweRankEmbed-Small, offline, bf16 CUDA, frozen usage."""

    def __init__(self, model_dir: str):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir, trust_remote_code=True, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            model_dir, add_pooling_layer=False, trust_remote_code=True,
            local_files_only=True)
        self.model.eval().to("cuda", dtype=torch.bfloat16)
        self.device = "cuda"

    def _encode(self, texts: list[str], is_query: bool) -> "object":
        import numpy as np
        torch = self.torch
        prefix = QUERY_PREFIX if is_query else ""
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        out = np.empty((len(texts), 768), dtype=np.float16)
        with torch.no_grad():
            for start in range(0, len(order), BATCH_SIZE):
                chunk = order[start:start + BATCH_SIZE]
                batch = [prefix + texts[i] for i in chunk]
                enc = self.tokenizer(
                    batch, padding=True, truncation=True,
                    max_length=MAX_LENGTH, return_tensors="pt").to(self.device)
                emb = self.model(**enc)[0][:, 0]
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)
                out[chunk] = emb.cpu().to(torch.float16).numpy()
        return out

    def embed_documents(self, texts: list[str]):
        return self._encode(texts, is_query=False)

    def embed_query(self, text: str):
        return self._encode([text], is_query=True)[0]


def cache_key(snapshot_sha: str, paths: list[str]) -> str:
    digest = hashlib.sha256()
    digest.update(MODEL_REVISION.encode())
    digest.update(str(DOC_CHAR_CAP).encode())
    digest.update(str(MAX_LENGTH).encode())
    digest.update(snapshot_sha.encode())
    for path in paths:
        digest.update(b"\n")
        digest.update(path.encode())
    return digest.hexdigest()[:32]


def write_cache(cache_path: Path, paths: list[str], matrix) -> None:
    """Write one atomic .npz cache entry.

    np.savez appends ".npz" to any target name that does not already end
    with it, so the temporary file must be named "*.tmp.npz" for os.replace
    to find it. Regression guard: a plain ".tmp" stem made every cold-cache
    write raise FileNotFoundError.
    """
    import numpy as np
    tmp = cache_path.with_suffix(".tmp.npz")
    np.savez(tmp, paths=np.array(paths, dtype=object), emb=matrix)
    os.replace(tmp, cache_path)


def load_or_build_cache(row: dict, embedder: Embedder, cache_dir: Path,
                        timings: dict) -> tuple[list[str], "object"]:
    import numpy as np
    paths, docs, inventory_seconds, replaced = snapshot_docs(row)
    timings["inventory_seconds"] += inventory_seconds
    timings["replacement_char_files"] += replaced
    key = cache_key(row["snapshot_sha256"], paths)
    cache_path = cache_dir / f"{key}.npz"
    started = time.perf_counter()
    if cache_path.is_file():
        blob = np.load(cache_path, allow_pickle=True)
        if list(blob["paths"]) != paths:
            raise ProtocolFailure("cache path mismatch")
        matrix = blob["emb"]
        timings["cache_hits"] += 1
    else:
        matrix = embedder.embed_documents(docs)
        cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_cache(cache_path, paths, matrix)
    timings["embed_seconds"] += time.perf_counter() - started
    return paths, matrix


def top5(embedder: Embedder, matrix, paths: list[str], query: str) -> list[str]:
    import numpy as np
    vector = embedder.embed_query(query)
    scores = matrix.astype(np.float32) @ vector.astype(np.float32)
    order = sorted(range(len(paths)), key=lambda i: (-scores[i], paths[i]))
    return [paths[i] for i in order[:TOP_K]]


def overlap(list_a: list[str], list_b: list[str]) -> int:
    return len(set(list_a) & set(list_b))


def retrieval_targets(paths: list[str], files) -> tuple[set[str], int, int] | None:
    """Actual changed paths restricted to the pinned pre-coding tree.

    Added files are counted but cannot be retrieval targets: the pinned tree
    predates them, so no tree-only ranker could retrieve them.
    """
    if not files:
        return None
    tree = set(paths)
    targets = set()
    added = 0
    usable = 0
    for entry in files:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            continue
        usable += 1
        if entry.get("status") == "added":
            added += 1
            continue
        if entry["path"] in tree:
            targets.add(entry["path"])
    if not targets:
        return None
    return targets, added, usable


def recall_at_k(targets: set[str], ranked: list[str], k: int) -> float:
    return len(targets & set(ranked[:k])) / len(targets)


RECALL_K = (5, 10, 20)


def full_rank_embed(embedder, matrix, paths: list[str], query: str) -> list[str]:
    import numpy as np
    vector = embedder.embed_query(query)
    scores = matrix.astype(np.float32) @ vector.astype(np.float32)
    order = sorted(range(len(paths)), key=lambda i: (-scores[i], paths[i]))
    return [paths[i] for i in order]


def full_rank_learned(candidate: dict, model: dict) -> list[str]:
    import numpy as np
    scaler_mean = np.asarray(model["scaler_mean"])
    scaler_scale = np.asarray(model["scaler_scale"])
    coefficients = np.asarray(model["coefficients"])
    scored = []
    for item in candidate["rows"]:
        value = (np.asarray(item["vector"]) - scaler_mean) / scaler_scale
        scored.append((float(value @ coefficients), item["path"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [path for _score, path in scored]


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


def evaluate_retrieval(task_rows, labels, clusters) -> dict:
    """Recall at k per task side, clustered bootstrap at task level."""
    comparators = ("embed", "fixed", "learned")
    result = {"tasks": len(task_rows), "comparators": {}, "paired": {}}
    for name in comparators:
        for k in RECALL_K:
            values = [row[f"{name}_recall_{k}"] for row in task_rows]
            result["comparators"].setdefault(name, {})[f"recall_{k}"] = {
                "mean": sum(values) / len(values),
                "interval": cluster_bootstrap(
                    [labels[row["instance_id"]] for row in task_rows],
                    values, clusters,
                    lambda _y, v: sum(v) / len(v),
                    n_boot=BOOTSTRAP, seed=BOOTSTRAP_SEED),
            }
    for name in comparators:
        result["paired"][f"{name}_minus_fixed_recall_5"] = paired_difference(
            [labels[row["instance_id"]] for row in task_rows],
            [row[f"{name}_recall_5"] for row in task_rows],
            [row["fixed_recall_5"] for row in task_rows], clusters,
            lambda _y, v: sum(v) / len(v), n_boot=BOOTSTRAP, seed=BOOTSTRAP_SEED)
    return result


def evaluate(rows, labels, scores_by_comparator) -> dict:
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
    for name, scores in scores_by_comparator.items():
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
    for name, base in (("embed_minus_fixed", ("swerank_embed", "fixed_lexical")),
                       ("embed_minus_learned", ("swerank_embed", "learned_62fit")),
                       ("blend_minus_fixed", ("blend_swerank_lexical", "fixed_lexical"))):
        result["paired"][name] = paired_difference(
            y, scores_by_comparator[base[0]], scores_by_comparator[base[1]],
            clusters, average_precision, n_boot=BOOTSTRAP, seed=BOOTSTRAP_SEED)
        result["paired"][name + "_auc"] = paired_difference(
            y, scores_by_comparator[base[0]], scores_by_comparator[base[1]],
            clusters, roc_auc_score, n_boot=BOOTSTRAP, seed=BOOTSTRAP_SEED)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / (
        "data/natural-cohort-2026-11/swerank-embed-dev-protocol.json"))
    parser.add_argument("--out", type=Path, default=ROOT / (
        "data/natural-cohort-2026-11/swerank-embed-dev-result.json"))
    parser.add_argument("--score-out", type=Path, default=PRIVATE_ROOT / (
        "research/natural-cohort-2026-11/swerank-embed-dev-scores.json"))
    parser.add_argument("--cache-dir", type=Path, default=PRIVATE_ROOT / (
        "research/swerank-embed-cache-20261202"))
    parser.add_argument("--model-dir", type=Path,
                        default=ROOT / "models/SweRankEmbed-Small-745d2a06")
    parser.add_argument("--phase", choices=["embed", "score", "all"],
                        default="all")
    parser.add_argument("--authorize-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.authorize_run:
        raise SystemExit("--authorize-run is required")
    wall_started = time.perf_counter()
    protocol = verify_protocol(args.protocol)
    cohort = protocol["cohort"]

    # The local model directory must match the pin's recorded as-loaded
    # hashes (the remote-code provenance entries in the pin cover the
    # upstream blobs; the auto_map rewrite changed config.json locally).
    verify_model_dir(args.model_dir,
                     args.model_dir.parent / f"{args.model_dir.name}-pin.json")

    model_source = resolve(protocol["model_source_path"])
    if sha256_file(model_source) != protocol["model_source_sha256"]:
        raise SystemExit("model result hash changed")
    result_doc = json.loads(model_source.read_text(encoding="utf-8"))
    model = result_doc["model"]
    if list(model.get("features", [])) != list(FEATURES):
        raise SystemExit("feature order mismatch")
    if model.get("training_tasks") != 62 or result_doc["stage"]["fit_tasks"] != 62:
        raise SystemExit("model was not fitted on 62 tasks")
    if len(model["coefficients"]) != len(FEATURES):
        raise SystemExit("coefficient width mismatch")

    prestart = resolve(cohort["prestart_protocol_path"])
    if sha256_file(prestart) != cohort["prestart_protocol_sha256"]:
        raise SystemExit("prestart protocol changed")
    table_path = resolve(cohort["private_table_path"])
    sealed_path = resolve(cohort["sealed_split_path"])
    stage_path = resolve(cohort["stage_manifest_path"])
    for key, path in (("private_table", table_path),
                      ("sealed_split", sealed_path),
                      ("stage_manifest", stage_path)):
        if sha256_file(path) != cohort[f"{key}_sha256"]:
            raise SystemExit(f"{key} hash changed")

    records, audit = load_dev_cohort(
        table_path, sealed_path, stage_path, require_snapshot=True)
    if any(record["instance_id"] in set(
            json.loads(sealed_path.read_text())["test_ids"])
            for record in records):
        raise SystemExit("sealed ID reached the cohort")
    strict = [row for row in records if row["strict"]]
    if len(strict) != cohort["expected"]["pairs"]:
        raise SystemExit(f"strict cohort count changed: {len(strict)}")

    derived_rows_path = Path(
        "/home/satyal/collisionguard-private/aux-swerebench-dev-20261202/"
        "derived-20261202/derived-rows.jsonl")
    if not derived_rows_path.is_file():
        raise SystemExit("training rows are missing")
    if sha256_file(derived_rows_path) != protocol[
            "training_selection"]["derived_rows_sha256"]:
        raise SystemExit("training rows hash changed")
    training_ids, training_repos, check_ids, check_repos = set(), set(), set(), set()
    with derived_rows_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["split"] == "fit":
                training_ids.add(row["task_id"])
                training_repos.add(row["repo"].casefold())
            elif row["split"] == "check":
                check_ids.add(row["task_id"])
                check_repos.add(row["repo"].casefold())
    kept, dropped = [], {}
    for row in strict:
        repo = row["repo"].casefold()
        if row["instance_id"] in training_ids or repo in training_repos:
            dropped["external_fit_overlap"] = dropped.get("external_fit_overlap", 0) + 1
            continue
        if row["instance_id"] in check_ids or repo in check_repos:
            dropped["external_check_overlap"] = dropped.get("external_check_overlap", 0) + 1
            continue
        kept.append(row)
    if len(kept) < MIN_PAIRS:
        raise SystemExit("too few pairs after overlap exclusion")

    timings = {"inventory_seconds": 0.0, "embed_seconds": 0.0,
               "cache_hits": 0, "replacement_char_files": 0}
    per_pair = []
    if args.phase in ("embed", "all"):
        embedder = Embedder(str(args.model_dir))
        for index, row in enumerate(kept):
            paths, matrix = load_or_build_cache(
                row, embedder, args.cache_dir, timings)
            per_pair.append({"row": row, "paths": paths, "matrix": matrix})
            print(f"[embed {index + 1}/{len(kept)}] {row['instance_id']} "
                  f"paths={len(paths)}", flush=True)
        if args.phase == "embed":
            print(json.dumps({"cache_dir": str(args.cache_dir),
                              "timings": timings}, indent=1))
            return 0
    else:
        embedder = Embedder(str(args.model_dir))
        for row in kept:
            paths, matrix = load_or_build_cache(
                row, embedder, args.cache_dir, timings)
            per_pair.append({"row": row, "paths": paths, "matrix": matrix})

    scores = {name: [] for name in ("swerank_embed", "fixed_lexical",
                                    "learned_62fit", "blend_swerank_lexical")}
    rows_out = []
    embed_seconds = []
    comparator_seconds = []
    py_share = []
    repo_data_path = PRIVATE_ROOT / "research/natural-cohort-2026-11/repo-data.jsonl"
    repo_data = {}
    with repo_data_path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            repo_data[record["instance_id"]] = record
    retrieval_rows = []
    retrieval_attrition = {}
    for entry in per_pair:
        row = entry["row"]
        paths = entry["paths"]
        matrix = entry["matrix"]
        py_share.append(sum(1 for p in paths if p.endswith(".py")) / len(paths))
        started = time.perf_counter()
        tops = {}
        full = {}
        for side in ("a", "b"):
            fake = {
                "task_id": f"{row['instance_id']}:{side}",
                "tree_paths": paths,
                "task_text": row[f"task_{side}"],
                "changed_paths": [],
            }
            candidate = task_candidates(fake)
            tops[side] = {
                "fixed": candidate["char_top5"],
                "learned": score_paths(candidate, model),
                "embed": top5(embedder, matrix, paths, row[f"task_{side}"]),
                "seconds": candidate["seconds"],
            }
            full[side] = {
                "embed": full_rank_embed(embedder, matrix, paths,
                                         row[f"task_{side}"]),
                "fixed": candidate["char_order"],
                "learned": full_rank_learned(candidate, model),
            }
        comparator_seconds.append(tops["a"]["seconds"] + tops["b"]["seconds"])
        embed_seconds.append(time.perf_counter() - started)
        pair = {
            "instance_id": row["instance_id"],
            "repo": row["repo"],
            "path_count": len(paths),
            "top5_fixed_a": tops["a"]["fixed"],
            "top5_fixed_b": tops["b"]["fixed"],
            "top5_learned_a": tops["a"]["learned"],
            "top5_learned_b": tops["b"]["learned"],
            "top5_embed_a": tops["a"]["embed"],
            "top5_embed_b": tops["b"]["embed"],
            "score_fixed": overlap(tops["a"]["fixed"], tops["b"]["fixed"]),
            "score_learned": overlap(tops["a"]["learned"], tops["b"]["learned"]),
            "score_embed": overlap(tops["a"]["embed"], tops["b"]["embed"]),
            "seconds_embed_warm": embed_seconds[-1],
            "seconds_comparators": comparator_seconds[-1],
        }
        pair["score_blend"] = pair["score_embed"] + pair["score_fixed"]
        record = repo_data.get(row["instance_id"])
        if record is None or record.get("status") != "ok" or \
                record.get("files_truncated") or record.get("tree_truncated"):
            retrieval_attrition[record.get("status", "missing") if record
                                else "missing"] = retrieval_attrition.get(
                record.get("status", "missing") if record else "missing", 0) + 1
        else:
            for side in ("a", "b"):
                target = retrieval_targets(paths, record.get(f"files_{side}"))
                if target is None:
                    retrieval_attrition["no_targets"] = (
                        retrieval_attrition.get("no_targets", 0) + 1)
                    continue
                targets, added, usable = target
                retrieval_rows.append({
                    "instance_id": row["instance_id"],
                    "side": side,
                    "repo": row["repo"],
                    "targets": len(targets),
                    "added_excluded": added,
                    "changed_files_reported": usable,
                })
                for name in ("embed", "fixed", "learned"):
                    for k in RECALL_K:
                        retrieval_rows[-1][f"{name}_recall_{k}"] = recall_at_k(
                            targets, full[side][name], k)
        rows_out.append(pair)
        print(f"[score {len(rows_out)}/{len(kept)}] {row['instance_id']} "
              f"embed={pair['score_embed']} fixed={pair['score_fixed']} "
              f"learned={pair['score_learned']}", flush=True)

    args.score_out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    score_doc = {
        "schema": "collisionguard-swerank-embed-dev-scores-v1",
        "protocol_version": PROTOCOL_VERSION,
        "model_revision": MODEL_REVISION,
        "pairs": rows_out,
    }
    score_bytes = (json.dumps(score_doc, sort_keys=True, indent=2) + "\n").encode()
    args.score_out.write_bytes(score_bytes)
    os.chmod(args.score_out, 0o600)

    labels = attach_dev_labels(kept, table_path, sealed_path)
    scores_by_comparator = {
        "swerank_embed": [row["score_embed"] for row in rows_out],
        "fixed_lexical": [row["score_fixed"] for row in rows_out],
        "learned_62fit": [row["score_learned"] for row in rows_out],
        "blend_swerank_lexical": [row["score_blend"] for row in rows_out],
    }
    metric = evaluate(rows_out, labels, scores_by_comparator)
    for name, expected in POST_GATE_EXPECTED.items():
        comparator = {"fixed": "fixed_lexical", "learned": "learned_62fit"}[name]
        for metric_name, want in expected.items():
            got = float(metric["comparators"][comparator][metric_name])
            # The checkpoint document reports rounded values (three
            # decimals); REGRESSION_TOL covers the rounding.
            if abs(got - want) > REGRESSION_TOL:
                raise SystemExit(
                    f"regression check failed for {name} {metric_name}: "
                    f"{got} != {want}")
    retrieval = None
    if retrieval_rows:
        retrieval_clusters = [row["repo"] for row in retrieval_rows]
        retrieval = evaluate_retrieval(retrieval_rows, labels,
                                       retrieval_clusters)
        retrieval["attrition"] = retrieval_attrition
        retrieval["added_files_mean"] = (
            sum(row["added_excluded"] for row in retrieval_rows)
            / len(retrieval_rows))
        retrieval["targets_mean"] = (
            sum(row["targets"] for row in retrieval_rows)
            / len(retrieval_rows))

    py_dominant = [index for index, share in enumerate(py_share) if share >= 0.5]
    slice_result = None
    if 0 < len(py_dominant) < len(rows_out):
        slice_rows = [rows_out[i] for i in py_dominant]
        slice_labels = {k: v for k, v in labels.items()}
        y_slice = [labels[row["instance_id"]] for row in slice_rows]
        slice_result = {
            "repos": len({row["repo"] for row in slice_rows}),
            "pairs": len(slice_rows),
            "conflicts": sum(y_slice),
            "note": "descriptive only, no interval claims at this size",
        }
        for name, values in scores_by_comparator.items():
            subset = [values[i] for i in py_dominant]
            ap = float(average_precision(y_slice, subset))
            slice_result[name] = {
                "average_precision": ap if ap == ap else None,
            }

    def pctl(values, fraction):
        ordered = sorted(values)
        index = min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)
        return ordered[index]

    result = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": protocol.get("protocol_sha256"),
        "status": "exploratory_development_not_confirmatory",
        "generated_at": datetime.datetime.now(
            datetime.timezone.utc).isoformat(),
        "model": protocol["model"],
        "cohort": {
            "pairs": metric["pairs"],
            "repositories": metric["repositories"],
            "conflicts": metric["conflicts"],
            "prevalence": metric["prevalence"],
            "dropped": dropped,
            "dev_audit_ids": audit.get("dev_ids"),
        },
        "results": metric,
        "python_dominant_slice": slice_result,
        "language": {
            "python_dominant_repos": len(py_dominant),
            "mean_python_file_share": sum(py_share) / len(py_share),
        },
        "retrieval": retrieval,
        "runtime": {
            "cold_inventory_seconds": timings["inventory_seconds"],
            "embed_seconds_total": timings["embed_seconds"],
            "cache_hits": timings["cache_hits"],
            "files_with_replacement_chars": timings["replacement_char_files"],
            "embed_warm_per_pair_p50_s": pctl(embed_seconds, 0.50),
            "embed_warm_per_pair_p95_s": pctl(embed_seconds, 0.95),
            "embed_warm_per_pair_max_s": max(embed_seconds),
            "comparator_per_pair_p50_s": pctl(comparator_seconds, 0.50),
            "comparator_per_pair_p95_s": pctl(comparator_seconds, 0.95),
            "wall_seconds": time.perf_counter() - wall_started,
            "peak_rss_kb": resource.getrusage(
                resource.RUSAGE_SELF).ru_maxrss,
        },
        "score_file_sha256": hashlib.sha256(score_bytes).hexdigest(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"ap": {k: v["average_precision"]
                             for k, v in metric["comparators"].items()},
                      "auc": {k: v["roc_auc"]
                              for k, v in metric["comparators"].items()},
                      "wall_s": result["runtime"]["wall_seconds"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
