#!/usr/bin/env python3
"""One-shot external retrieval check on the retained 31 check rows.

Zero-shot SweRankEmbed against the frozen 62-fit ranker and the fixed lexical
ranker on pinned pre-coding trees whose contents are verified by git tree OID.
No fit, threshold or prompt change on the check rows. Exploratory development
evidence with a recorded training-exposure caveat, not confirmatory.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from collisionguard.aux_swerebench_ranker import (  # noqa: E402
    FEATURES,
    task_candidates,
)
from experiment_swerank_embed_dev import verify_model_dir  # noqa: E402
from evaltools.bootstrap import cluster_bootstrap, paired_difference  # noqa: E402

PROTOCOL_VERSION = "swerank-embed-external-check-1"
BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20261206
DOC_CHAR_CAP = 4000
MAX_LENGTH = 512
QUERY_PREFIX = "Represent this query for searching relevant code: "
BATCH_SIZE = 64
RECALL_K = (5, 10, 20)
PRIVATE_STAGE = Path(
    "/home/satyal/collisionguard-private/aux-swerebench-dev-20261202")
CLONE_ROOT = PRIVATE_ROOT = Path(
    "/home/satyal/collisionguard-private/swerank-external-check-20261202")


class ProtocolFailure(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


class Embedder:
    """Same frozen usage as the dev benchmark."""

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

    def _encode(self, texts: list[str], is_query: bool):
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
                    max_length=MAX_LENGTH, return_tensors="pt").to("cuda")
                emb = self.model(**enc)[0][:, 0]
                out[chunk] = torch.nn.functional.normalize(
                    emb, p=2, dim=1).cpu().to(torch.float16).numpy()
        return out

    def embed_documents(self, texts):
        return self._encode(texts, is_query=False)

    def embed_query(self, text):
        return self._encode([text], is_query=True)[0]


def recall_at_k(targets: set[str], ranked: list[str], k: int) -> float:
    return len(targets & set(ranked[:k])) / len(targets)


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


def checkout_tree(repo: str, base_commit: str, tree_oid: str,
                  dest: Path) -> None:
    """Blobless shallow fetch of one pinned commit, verified by tree OID."""
    if dest.is_dir():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    url = f"https://github.com/{repo}.git"
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    def run(*args: str) -> None:
        subprocess.run(
            ["git", "-C", str(dest), *args], check=True, env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=600)
    run("init", "-q")
    run("remote", "add", "origin", url)
    run("-c", "protocol.version=2", "fetch", "--depth", "1", "--filter=blob:none",
        "origin", base_commit)
    head_tree = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", f"{base_commit}^{{tree}}"],
        check=True, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, timeout=60).stdout.decode().strip()
    if head_tree != tree_oid:
        raise ProtocolFailure(
            f"tree OID mismatch for {repo} at {base_commit}: "
            f"{head_tree} != {tree_oid}")
    run("checkout", "-q", "--detach", base_commit)


def read_documents(root: Path, paths: list[str]) -> tuple[list[str], dict]:
    docs = []
    missing = 0
    replaced = 0
    for relative in paths:
        item = root / relative
        if not item.is_file() or item.is_symlink():
            docs.append(relative)
            missing += 1
            continue
        text = item.read_bytes()[:DOC_CHAR_CAP * 4 + 1024].decode(
            "utf-8", errors="replace")
        if "\ufffd" in text:
            replaced += 1
        docs.append(f"{relative}\n{text[:DOC_CHAR_CAP]}")
    return docs, {"missing": missing, "replacement_char_files": replaced}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / (
        "data/natural-cohort-2026-11/swerank-embed-external-check-protocol.json"))
    parser.add_argument("--out", type=Path, default=ROOT / (
        "data/natural-cohort-2026-11/swerank-embed-external-check-result.json"))
    parser.add_argument("--rows-out", type=Path, default=PRIVATE_ROOT / (
        "swerank-external-check-20261202/external-check-rows.json"))
    parser.add_argument("--model-dir", type=Path,
                        default=ROOT / "models/SweRankEmbed-Small-745d2a06")
    parser.add_argument("--authorize-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.authorize_run:
        raise SystemExit("--authorize-run is required")
    wall = time.perf_counter()
    protocol = verify_protocol(args.protocol)
    # Added after the 2026-12-02 run (post-run change, recorded in the audit
    # trail): the model directory is hash-verified against the pin's
    # local_dir_sha256 manifest on every start; the committed result JSON was
    # produced with the same directory contents verified manually.
    verify_model_dir(args.model_dir,
                     args.model_dir.parent / f"{args.model_dir.name}-pin.json")
    inputs = protocol["inputs"]
    for key in ("derived_rows_path", "tree_phase_staged_path",
                "tree_phase_manifest_path"):
        if sha256_file(Path(inputs[key])) != inputs[f"{key.split('/')[-1]}_sha256"
                                                    .replace("_path", "")]:
            raise SystemExit(f"{key} hash changed")
    model_source = json.loads((ROOT / (
        "data/natural-cohort-2026-11/aux-swerebench-ranker-attrition-check.json")
    ).read_text())
    if list(model_source["model"].get("features", [])) != list(FEATURES):
        raise SystemExit("frozen ranker feature order mismatch")

    derived = [json.loads(line) for line in
               open(inputs["derived_rows_path"], encoding="utf-8") if line.strip()]
    staged = {json.loads(line)["instance_id"]: json.loads(line)
              for line in open(inputs["tree_phase_staged_path"],
                               encoding="utf-8") if line.strip()}
    check = [row for row in derived if row["split"] == "check"]
    if len({row["repo"].casefold() for row in check}) != len(check):
        raise SystemExit("check rows are not one per repository")

    usable = []
    attrition = {}
    for row in check:
        stage = staged.get(row["task_id"])
        if stage is None or stage["tree_status"] != "complete" or \
                stage["tree_truncated"]:
            attrition["tree"] = attrition.get("tree", 0) + 1
            continue
        if not (row.get("task_text") or "").strip():
            attrition["empty_text"] = attrition.get("empty_text", 0) + 1
            continue
        tree = list(stage["blob_paths"])
        targets = set(row["changed_paths"]) & set(tree)
        added = sum(1 for p in row["changed_paths"] if p not in set(tree))
        if not targets:
            attrition["no_in_tree_target"] = (
                attrition.get("no_in_tree_target", 0) + 1)
            continue
        usable.append({"row": row, "stage": stage, "tree": tree,
                       "targets": targets, "added": added})
    if len(usable) < 20:
        raise SystemExit(f"too few usable check rows: {len(usable)}")

    embedder = Embedder(str(args.model_dir))
    model = model_source["model"]
    cache_dir = CLONE_ROOT / "embed-cache"
    import numpy as np
    per_task = []
    clone_seconds = 0.0
    for index, item in enumerate(usable):
        row, stage, tree = item["row"], item["stage"], item["tree"]
        repo_dest = CLONE_ROOT / "clones" / row["repo"].replace("/", "__")
        started = time.perf_counter()
        checkout_tree(row["repo"], row["base_commit"], stage["tree_sha256"],
                      repo_dest)
        clone_seconds += time.perf_counter() - started
        docs, read_stats = read_documents(repo_dest, tree)
        key = hashlib.sha256("\n".join(
            [stage["tree_sha256"], str(DOC_CHAR_CAP), str(MAX_LENGTH)]
            + tree).encode()).hexdigest()[:32]
        cache_path = cache_dir / f"{key}.npz"
        if cache_path.is_file():
            blob = np.load(cache_path, allow_pickle=True)
            matrix = blob["emb"]
        else:
            matrix = embedder.embed_documents(docs)
            cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            tmp = cache_path.with_suffix(".tmp")
            with open(tmp, "wb") as handle:
                np.savez(handle, paths=np.array(tree, dtype=object), emb=matrix)
            os.replace(tmp, cache_path)
        fake = {"task_id": row["task_id"], "tree_paths": tree,
                "task_text": row["task_text"], "changed_paths": []}
        candidate = task_candidates(fake)
        vector = embedder.embed_query(row["task_text"])
        scores = matrix.astype(np.float32) @ vector.astype(np.float32)
        embed_rank = [tree[i] for i in sorted(
            range(len(tree)), key=lambda i: (-scores[i], tree[i]))]
        entry = {
            "task_id": row["task_id"], "repo": row["repo"],
            "targets": len(item["targets"]), "added_excluded": item["added"],
            "tree_paths": len(tree),
            "missing_files": read_stats["missing"],
        }
        for name, ranked in (("embed", embed_rank),
                             ("fixed", candidate["char_order"]),
                             ("learned", full_rank_learned(candidate, model))):
            for k in RECALL_K:
                entry[f"{name}_recall_{k}"] = recall_at_k(
                    item["targets"], ranked, k)
        per_task.append(entry)
        print(f"[check {index + 1}/{len(usable)}] {row['task_id']} "
              f"targets={entry['targets']} embed@5={entry['embed_recall_5']:.2f} "
              f"fixed@5={entry['fixed_recall_5']:.2f} "
              f"learned@5={entry['learned_recall_5']:.2f}", flush=True)
        shutil.rmtree(repo_dest, ignore_errors=True)

    result = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": protocol["protocol_sha256"],
        "status": "exploratory_one_shot_external_check",
        "generated_at": datetime.datetime.now(
            datetime.timezone.utc).isoformat(),
        "cohort": {"tasks": len(per_task),
                   "repositories": len({t["repo"] for t in per_task}),
                   "attrition": attrition,
                   "missing_files_total": sum(t["missing_files"]
                                              for t in per_task),
                   "targets_mean": sum(t["targets"] for t in per_task) / len(per_task),
                   "added_excluded_mean": sum(t["added_excluded"] for t in per_task) / len(per_task)},
        "retrieval": {},
        "runtime": {"clone_seconds_total": clone_seconds,
                    "wall_seconds": time.perf_counter() - wall,
                    "peak_rss_kb": __import__(
                        "resource").getrusage(__import__("resource")
                                            .RUSAGE_SELF).ru_maxrss},
    }
    result["retrieval"]["paired"] = {}
    labels = [1] * len(per_task)  # recall has no labels; cluster by repo
    clusters = [t["repo"] for t in per_task]
    for name in ("embed", "fixed", "learned"):
        result["retrieval"][name] = {}
        for k in RECALL_K:
            values = [t[f"{name}_recall_{k}"] for t in per_task]
            result["retrieval"][name][f"recall_{k}"] = {
                "mean": sum(values) / len(values),
                "interval": cluster_bootstrap(
                    labels, values, clusters,
                    lambda _y, v: sum(v) / len(v),
                    n_boot=BOOTSTRAP, seed=BOOTSTRAP_SEED),
            }
    for name in ("embed", "learned"):
        result["retrieval"]["paired"][
            f"{name}_minus_fixed_recall_5"] = paired_difference(
            labels, [t[f"{name}_recall_5"] for t in per_task],
            [t["fixed_recall_5"] for t in per_task], clusters,
            lambda _y, v: sum(v) / len(v),
            n_boot=BOOTSTRAP, seed=BOOTSTRAP_SEED)

    args.rows_out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    args.rows_out.write_text(json.dumps(
        {"schema": "swerank-external-check-rows-v1",
         "protocol_version": PROTOCOL_VERSION, "tasks": per_task},
        indent=2, sort_keys=True) + "\n")
    os.chmod(args.rows_out, 0o600)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["retrieval"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
