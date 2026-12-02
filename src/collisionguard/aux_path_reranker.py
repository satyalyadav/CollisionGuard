"""Low-dimensional supervised reranking of a fixed path shortlist.

This is a development-only auxiliary-path experiment. It is deliberately not
the prior sparse token-by-path full-tree logistic: the candidate set is a fixed
20-path shortlist built without labels, and the reranker is a dense pointwise
logistic over static retrieval and identifier signals with matched hard
negatives. Touched paths are used only as training targets and evaluation
labels. No path or task text appears in the public aggregate.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from evaltools import splits
from evaltools.bootstrap import cluster_bootstrap, paired_difference
from evaltools.metrics import average_precision
from file_predictor import predict_files, predict_files_tfidf

from .prestart_history import cutoff_commit, tree_paths
from .prestart_learned import (
    BACKTICK_RE,
    EXPLICIT_PATH_RE,
    MODULE_PATH_RE,
    ProtocolError,
    _ap_minus_prevalence,
    _path_tokens,
    _task_tokens,
    _timing_summary,
    canonical_json,
    expected_top_capture,
    fit_logistic,
    fit_text_encoder,
    sha256_file,
    text_cosine,
)

PROTOCOL_VERSION = "aux-path-reranker-dev-1"
SHORTLIST_CAP = 20
TOP_K = 5
FEATURES = (
    "char_score",
    "char_rank_inverse",
    "token_score",
    "token_rank_inverse",
    "shortlist_rank_inverse",
    "path_token_overlap",
    "basename_token_overlap",
    "directory_token_overlap",
    "basename_identifier_match",
    "explicit_path_match",
    "path_depth_norm",
    "basename_length_norm",
    "test_path_indicator",
    "idf_token_overlap",
    "path_token_count_norm",
)
CANDIDATES = (
    "constant",
    "fixed_shortlist_overlap",
    "char_top5_overlap",
    "lexical_cosine",
    "rerank_overlap",
    "blend",
)
ALPHA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20261203


class ExperimentError(ValueError):
    """An input or bounded preflight failed."""


def load_protocol(path) -> dict:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = document.get("protocol_sha256")
    body = {key: value for key, value in document.items()
            if key != "protocol_sha256"}
    actual = hashlib.sha256(canonical_json(body)).hexdigest()
    if expected != actual:
        raise ProtocolError("aux-path protocol digest does not match")
    if document.get("protocol_version") != PROTOCOL_VERSION:
        raise ProtocolError("unexpected aux-path protocol version")
    return document


def _valid_path(value) -> bool:
    return isinstance(value, str) and bool(value) and not value.startswith("/")


def _changed(row, side) -> set[str]:
    return {item.get("path") for item in (row.get("files_" + side) or [])
            if _valid_path(item.get("path"))}


def load_repo_data(path, allowed_ids: set[str]) -> tuple[dict, dict]:
    """Read only allowed development IDs; sealed rows are skipped unread."""
    rows = {}
    seen = duplicates = 0
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ExperimentError(
                    f"invalid repo-data line {number}") from exc
            instance_id = row.get("instance_id")
            if instance_id not in allowed_ids:
                continue
            seen += 1
            if instance_id in rows:
                duplicates += 1
            rows[instance_id] = row
    return rows, {"seen": seen, "duplicates": duplicates}


def load_cohort(protocol: dict, private_root: Path, table_path,
                sealed_path, stage_path) -> tuple[list[dict], dict[int, int],
                                                   dict]:
    from .prestart_history import load_history_cohort

    rows, labels, audit = load_history_cohort(
        protocol, private_root, Path(protocol["inputs"]["clone_root"]),
        table_path, sealed_path, stage_path)
    allowed = {row["instance_id"] for row in rows}
    repo_rows, repo_audit = load_repo_data(
        Path(protocol["inputs"]["repo_data_path"]), allowed)
    if set(repo_rows) != allowed:
        raise ExperimentError("repo-data coverage differs from the strict cohort")
    kept = []
    dropped = Counter()
    for row in rows:
        cached = repo_rows[row["instance_id"]]
        if (cached.get("status") != "ok" or cached.get("tree_truncated")
                or cached.get("files_truncated")):
            dropped["repo_data_unusable"] += 1
            continue
        if not isinstance(cached.get("tree_paths"), list):
            dropped["no_tree_paths"] += 1
            continue
        changed = {side: _changed(cached, side) for side in ("a", "b")}
        if not changed["a"] and not changed["b"]:
            dropped["no_changed_paths"] += 1
            continue
        cutoff = cutoff_commit(row["clone"], row["anchor_commit"],
                               row["issue_cut"])
        if not cutoff:
            dropped["no_cutoff"] += 1
            continue
        tree = tree_paths(row["clone"], cutoff)
        if not tree:
            dropped["empty_cutoff_tree"] += 1
            continue
        row = dict(row)
        row["tree_paths"] = tree
        row["tree_set"] = set(tree)
        row["changed"] = changed
        row["cutoff"] = cutoff
        kept.append(row)
    if any(row["instance_id"] not in allowed for row in kept):
        raise ExperimentError("sealed ID reached the kept cohort")
    attrition = {
        "history_rows": len(rows),
        "repo_data_rows": len(repo_rows),
        "repo_data_seen": repo_audit["seen"],
        "repo_data_duplicates": repo_audit["duplicates"],
        "kept_rows": len(kept),
        "dropped": dict(dropped),
    }
    return kept, labels, attrition


def _explicit_paths(task: str, tree: set[str]) -> set[str]:
    raw = list(EXPLICIT_PATH_RE.findall(task or ""))
    raw.extend(MODULE_PATH_RE.findall(task or ""))
    for token in BACKTICK_RE.findall(task or ""):
        token = token.strip()
        if "/" in token or "." in token:
            raw.append(token)
    mapping = {path.casefold(): path for path in tree}
    resolved = set()
    for token in raw:
        value = token.strip().strip("()[]{}<>,;:'\"").replace("\\", "/")
        value = value.strip("./").casefold()
        if not value:
            continue
        if value in mapping:
            resolved.add(mapping[value])
            continue
        matches = sorted(path for key, path in mapping.items()
                         if key.endswith("/" + value))
        if matches:
            resolved.add(matches[0])
    return resolved


def _idf(tree_paths_list, task_tokens: set[str]) -> dict[str, float]:
    total = len(tree_paths_list)
    counts = Counter()
    for path in tree_paths_list:
        counts.update(task_tokens & _path_tokens(path))
    return {token: math.log((1 + total) / (1 + counts[token]))
            for token in task_tokens}


def _candidate_features(task_tokens, path, char_score, char_rank,
                        token_score, token_rank, rank, explicit,
                        idf: dict[str, float], tree_paths_list) -> list[float]:
    path_tokens = _path_tokens(path)
    basename = PurePosixPath(path).name
    stem = PurePosixPath(path).stem
    base_tokens = _path_tokens(stem)
    directory = str(PurePosixPath(path).parent)
    dir_tokens = _path_tokens(directory)
    task_idf = sum(idf.values()) or 1.0
    shared_idf = sum(idf.get(token, 0.0)
                     for token in task_tokens & path_tokens)
    identifier = 1.0 if stem.casefold() in task_tokens else 0.0
    return [
        float(char_score),
        1.0 / (1.0 + char_rank) if char_rank else 0.0,
        float(token_score),
        1.0 / (1.0 + token_rank) if token_rank else 0.0,
        1.0 / (1.0 + rank),
        len(task_tokens & path_tokens) / len(task_tokens)
        if task_tokens else 0.0,
        len(task_tokens & base_tokens) / len(task_tokens)
        if task_tokens else 0.0,
        len(task_tokens & dir_tokens) / len(task_tokens)
        if task_tokens else 0.0,
        identifier,
        1.0 if path in explicit else 0.0,
        min(len(PurePosixPath(path).parts) / 10.0, 1.0),
        min(len(basename) / 60.0, 1.0),
        1.0 if {"test", "tests", "spec", "specs"} & path_tokens else 0.0,
        shared_idf / task_idf,
        min(len(path_tokens) / 10.0, 1.0),
    ]


def build_shortlist(task: str, tree_paths_list: list[str],
                    tree_set: set[str]) -> dict:
    started = time.perf_counter()
    task_tokens = _task_tokens(task)
    char = [(path, float(score))
            for path, score in predict_files_tfidf(
                task, tree_paths_list, top_k=SHORTLIST_CAP)]
    token = [(path, float(score))
             for path, score in predict_files(
                 task, tree_paths_list, top_k=SHORTLIST_CAP)]
    explicit = _explicit_paths(task, tree_set)
    char_rank = {path: index + 1 for index, (path, _score) in enumerate(char)}
    token_rank = {path: index + 1 for index, (path, _score) in enumerate(token)}
    char_score = dict(char)
    token_score = dict(token)
    candidates = set(char_score) | set(token_score) | explicit
    ranked = []
    for path in candidates:
        fixed = (1.0 / (1.0 + char_rank.get(path, 10**9))
                 + 0.5 / (1.0 + token_rank.get(path, 10**9))
                 + (1.0 if path in explicit else 0.0))
        ranked.append((fixed, path))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    ranked = ranked[:SHORTLIST_CAP]
    idf = _idf(tree_paths_list, task_tokens)
    entries = []
    for rank, (fixed, path) in enumerate(ranked, 1):
        entries.append({
            "path": path,
            "fixed_score": fixed,
            "char_score": char_score.get(path, 0.0),
            "char_rank": char_rank.get(path, 0),
            "token_score": token_score.get(path, 0.0),
            "token_rank": token_rank.get(path, 0),
            "features": _candidate_features(
                task_tokens, path, char_score.get(path, 0.0),
                char_rank.get(path, 0), token_score.get(path, 0.0),
                token_rank.get(path, 0), rank, explicit, idf,
                tree_paths_list),
        })
    char_top5 = [path for path, _score in char[:TOP_K]]
    token_top5 = [path for path, _score in token[:TOP_K]]
    return {
        "entries": entries,
        "char_top5": char_top5,
        "token_top5": token_top5,
        "seconds": time.perf_counter() - started,
        "task_tokens": task_tokens,
    }


def build_tasks(rows) -> tuple[dict, dict]:
    shortlists = {}
    timings = []
    for row in rows:
        for side in ("a", "b"):
            started = time.perf_counter()
            shortlist = build_shortlist(
                row["task_" + side], row["tree_paths"], row["tree_set"])
            shortlists[(row["instance_id"], side)] = shortlist
            timings.append(time.perf_counter() - started)
    return shortlists, {"seconds": timings}


def _task_localization(shortlist: dict, changed: set[str],
                       tree: set[str]) -> dict:
    available = changed & tree
    if not available:
        return {"available": 0}
    paths = [entry["path"] for entry in shortlist["entries"]]
    positives = available & set(paths)
    fixed_top5 = set(paths[:TOP_K])
    fixed_hits = available & fixed_top5
    return {
        "available": len(available),
        "shortlist_positive": len(positives),
        "shortlist_coverage": len(positives) / len(available),
        "oracle_top5_recall": min(len(positives), TOP_K) / len(available),
        "oracle_top5_precision": min(len(positives), TOP_K) / TOP_K,
        "fixed_top5_recall": len(fixed_hits) / len(available),
        "fixed_top5_precision": len(fixed_hits) / TOP_K,
        "fixed_hits": len(fixed_hits),
        "available_count": len(available),
    }


def preflight(rows, labels, shortlists, timings,
              thresholds: dict | None = None) -> dict:
    tasks = []
    for row in rows:
        for side in ("a", "b"):
            shortlist = shortlists[(row["instance_id"], side)]
            tasks.append(_task_localization(
                shortlist, row["changed"][side], row["tree_set"]))
    available = [task for task in tasks if task["available"]]
    if not available:
        raise ExperimentError("no task has a changed path in the cutoff tree")
    coverage = sum(task["shortlist_coverage"] for task in available) / len(available)
    oracle_recall = sum(task["oracle_top5_recall"]
                        for task in available) / len(available)
    oracle_precision = sum(task["oracle_top5_precision"]
                           for task in available) / len(available)
    fixed_recall = sum(task["fixed_top5_recall"]
                       for task in available) / len(available)
    fixed_precision = sum(task["fixed_top5_precision"]
                          for task in available) / len(available)
    folds = _stratified_folds(rows, labels)
    training = []
    for train, _test in folds:
        total = with_positive = 0
        for index in train:
            row = rows[index]
            for side in ("a", "b"):
                changed = row["changed"][side] & row["tree_set"]
                if not changed:
                    continue
                total += 1
                paths = {entry["path"] for entry in shortlists[
                    (row["instance_id"], side)]["entries"]}
                if changed & paths:
                    with_positive += 1
        training.append((total, with_positive))
    training_fraction = (
        sum(value for _total, value in training)
        / sum(total for total, _value in training)
        if sum(total for total, _value in training) else 0.0)
    fold_localization = []
    for fold, (_train, test) in enumerate(folds):
        fold_tasks = []
        for index in test:
            row = rows[index]
            for side in ("a", "b"):
                fold_tasks.append(_task_localization(
                    shortlists[(row["instance_id"], side)],
                    row["changed"][side], row["tree_set"]))
        available_fold = [task for task in fold_tasks if task["available"]]
        if not available_fold:
            fold_localization.append({
                "fold": fold, "pairs": len(test), "tasks": 0})
            continue
        fold_localization.append({
            "fold": fold,
            "pairs": len(test),
            "tasks": len(available_fold),
            "mean_shortlist_coverage": sum(
                task["shortlist_coverage"]
                for task in available_fold) / len(available_fold),
            "oracle_top5_recall": sum(
                task["oracle_top5_recall"]
                for task in available_fold) / len(available_fold),
            "fixed_top5_recall": sum(
                task["fixed_top5_recall"]
                for task in available_fold) / len(available_fold),
        })
    thresholds = thresholds or {
        "tasks_with_available_changed_paths_min": 120,
        "mean_shortlist_coverage_min": 0.60,
        "oracle_top5_recall_min": 0.50,
        "training_tasks_with_positive_shortlist_fraction_min": 0.70,
        "runtime_seconds_max": 1800,
    }
    blocked = (
        len(available) < thresholds["tasks_with_available_changed_paths_min"]
        or coverage < thresholds["mean_shortlist_coverage_min"]
        or oracle_recall < thresholds["oracle_top5_recall_min"]
        or training_fraction < thresholds[
            "training_tasks_with_positive_shortlist_fraction_min"]
        or sum(timings["seconds"]) > thresholds["runtime_seconds_max"])
    return {
        "tasks": len(tasks),
        "tasks_with_available_changed_paths": len(available),
        "tasks_with_shortlist_positive": sum(
            1 for task in available if task["shortlist_positive"] > 0),
        "mean_shortlist_coverage": coverage,
        "oracle_top5_recall": oracle_recall,
        "oracle_top5_precision": oracle_precision,
        "fixed_top5_recall": fixed_recall,
        "fixed_top5_precision": fixed_precision,
        "training_tasks_with_positive_shortlist_fraction": training_fraction,
        "training_task_counts": training,
        "fold_localization": fold_localization,
        "shortlist_seconds": _timing_summary(timings["seconds"]),
        "thresholds": thresholds,
        "blocked": blocked,
    }


def _examples_for_task(shortlist, changed: set[str]) -> tuple[list, list] | None:
    entries = shortlist["entries"]
    positives = [entry for entry in entries if entry["path"] in changed]
    negatives = [entry for entry in entries if entry["path"] not in changed]
    if not positives or not negatives:
        return None
    take = max(1, min(len(positives), 5))
    hard = negatives[:take]
    return positives, hard


def _fit_reranker(rows, labels, shortlists, train_indices):
    features = []
    targets = []
    training_tasks = 0
    skipped = 0
    for index in train_indices:
        row = rows[index]
        for side in ("a", "b"):
            changed = row["changed"][side] & row["tree_set"]
            example = _examples_for_task(shortlists[
                (row["instance_id"], side)], changed)
            if example is None:
                skipped += 1
                continue
            positives, negatives = example
            training_tasks += 1
            for entry in positives:
                features.append(entry["features"])
                targets.append(1)
            for entry in negatives:
                features.append(entry["features"])
                targets.append(0)
    if not features:
        raise ExperimentError("no reranker training examples")
    matrix = np.asarray(features, dtype=np.float64)
    scaler = StandardScaler()
    matrix = scaler.fit_transform(matrix)
    model = LogisticRegression(
        C=0.5, class_weight="balanced", max_iter=1000, solver="liblinear",
        random_state=0)
    model.fit(matrix, targets)
    return model, scaler, {"training_tasks": training_tasks,
                           "skipped_tasks": skipped,
                           "examples": len(features)}


def _rerank(shortlist, model, scaler) -> list[str]:
    if not shortlist["entries"]:
        return []
    matrix = scaler.transform(np.asarray(
        [entry["features"] for entry in shortlist["entries"]],
        dtype=np.float64))
    probabilities = model.predict_proba(matrix)[:, 1]
    ranked = sorted(
        ((float(probability), entry["path"])
         for probability, entry in zip(probabilities, shortlist["entries"])),
        key=lambda item: (-item[0], item[1]))
    return [path for _score, path in ranked[:TOP_K]]


def _jaccard(first, second) -> float:
    first, second = set(first), set(second)
    union = first | second
    return len(first & second) / len(union) if union else 0.0


def _stratified_folds(rows, labels):
    folded = [{
        "instance_id": row["instance_id"],
        "repo": row["repo"],
        "task_a": row["task_a"],
        "task_b": row["task_b"],
        "family": row["title_key"],
        "label": labels[row["instance_id"]],
    } for row in rows]
    groups = splits.assign_groups(folded)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    folds = []
    for train, test in splitter.split(
            np.zeros((len(folded), 1)),
            [row["label"] for row in folded], groups=groups):
        train, test = train.tolist(), test.tolist()
        splits.assert_no_leakage(
            splits.take(folded, train), splits.take(folded, test))
        folds.append((train, test))
    return folds


def _pair_scores(rows, labels, shortlists, test_indices, reranked,
                 fixed_overlap, char_overlap, cosine, alpha) -> dict:
    scores = {name: [None] * len(rows) for name in CANDIDATES}
    for index in test_indices:
        row = rows[index]
        if index in reranked:
            rerank = _jaccard(reranked[index]["a"], reranked[index]["b"])
        else:
            rerank = 0.0
        scores["constant"][index] = None
        scores["fixed_shortlist_overlap"][index] = fixed_overlap[index]
        scores["char_top5_overlap"][index] = char_overlap[index]
        scores["lexical_cosine"][index] = cosine[index]
        scores["rerank_overlap"][index] = rerank
        scores["blend"][index] = alpha * rerank + (1.0 - alpha) * fixed_overlap[
            index]
    return scores


def _pooled(labels, values, clusters, n_boot):
    return {
        "average_precision": float(average_precision(labels, values)),
        "average_precision_interval": cluster_bootstrap(
            labels, values, clusters, average_precision, n_boot,
            BOOTSTRAP_SEED),
        "ap_minus_prevalence": _ap_minus_prevalence(
            labels, values, clusters, n_boot, BOOTSTRAP_SEED),
        "roc_auc": float(roc_auc_score(labels, values)),
        "top_20_percent": expected_top_capture(labels, values, 0.20),
    }


def run(protocol: dict, private_root: Path, table_path, sealed_path,
        stage_path) -> dict:
    started = time.perf_counter()
    rows, labels, attrition = load_cohort(
        protocol, private_root, table_path, sealed_path, stage_path)
    shortlists, timings = build_tasks(rows)
    pre = preflight(rows, labels, shortlists, timings,
                    protocol.get("preflight_stop"))
    if pre["blocked"]:
        return {
            "protocol_version": PROTOCOL_VERSION,
            "protocol_sha256": protocol["protocol_sha256"],
            "cohort": {"pairs": len(rows),
                       "repositories": len({row["repo"] for row in rows}),
                       "conflicts": sum(labels[row["instance_id"]]
                                        for row in rows)},
            "attrition": attrition,
            "preflight": pre,
            "blocked": True,
            "blocked_reason": "localization preflight thresholds not met",
            "efficiency": {
                "elapsed_seconds": time.perf_counter() - started,
                "processes": 1,
                "blas_threads": 1,
                "peak_rss_kb": _peak_rss(),
                "api_spend_usd": 0.0,
            },
            "limits": ["Pair stage not run; reranker was not fitted."],
        }
    folds = _stratified_folds(rows, labels)
    n = len(rows)
    y = [labels[row["instance_id"]] for row in rows]
    clusters = [row["repo"] for row in rows]
    scores = {name: [None] * n for name in CANDIDATES}
    fit_seconds = Counter()
    fold_details = []
    localization = []
    alphas = []
    for fold, (train, test) in enumerate(folds):
        started_fit = time.perf_counter()
        model, scaler, fit_info = _fit_reranker(
            rows, labels, shortlists, train)
        fit_seconds["reranker"] += time.perf_counter() - started_fit
        train_y = [labels[rows[i]["instance_id"]] for i in train]
        prior = sum(train_y) / len(train_y)
        encoder = fit_text_encoder([rows[i] for i in train])
        train_cosine = text_cosine(encoder, [rows[i] for i in train])
        test_cosine = text_cosine(encoder, [rows[i] for i in test])
        cosine = {index: float(value) for index, value in zip(test, test_cosine)}
        fixed_overlap = {}
        char_overlap = {}
        reranked = {}
        for index in train + test:
            row = rows[index]
            fixed_overlap[index] = _jaccard(
                [entry["path"] for entry in shortlists[
                    (row["instance_id"], "a")]["entries"][:TOP_K]],
                [entry["path"] for entry in shortlists[
                    (row["instance_id"], "b")]["entries"][:TOP_K]])
            char_overlap[index] = _jaccard(
                shortlists[(row["instance_id"], "a")]["char_top5"],
                shortlists[(row["instance_id"], "b")]["char_top5"])
            reranked[index] = {
                "a": _rerank(shortlists[(row["instance_id"], "a")],
                             model, scaler),
                "b": _rerank(shortlists[(row["instance_id"], "b")],
                             model, scaler),
            }
        # One train-fold fitted blend term: alpha selected on training pair AP.
        best_alpha = 0.5
        best_value = -1.0
        for alpha in ALPHA_GRID:
            values = []
            targets = []
            for index in train:
                values.append(
                    alpha * _jaccard(reranked[index]["a"], reranked[index]["b"])
                    + (1.0 - alpha) * fixed_overlap[index])
                targets.append(labels[rows[index]["instance_id"]])
            if len(set(targets)) < 2:
                continue
            value = float(average_precision(targets, values))
            if value > best_value + 1e-12 or (
                    abs(value - best_value) <= 1e-12 and alpha < best_alpha):
                best_value, best_alpha = value, alpha
        alphas.append(best_alpha)
        for index in test:
            scores["constant"][index] = prior
        test_scores = _pair_scores(
            rows, labels, shortlists, test, reranked, fixed_overlap,
            char_overlap, cosine, best_alpha)
        for name in CANDIDATES:
            for index in test:
                if name != "constant":
                    scores[name][index] = test_scores[name][index]
        for index in test:
            row = rows[index]
            task_rows = []
            for side in ("a", "b"):
                shortlist = shortlists[(row["instance_id"], side)]
                paths = [entry["path"] for entry in shortlist["entries"]]
                changed = row["changed"][side] & row["tree_set"]
                if not changed:
                    continue
                fixed = set(paths[:TOP_K])
                rerank = set(reranked[index][side])
                task_rows.append({
                    "available": len(changed),
                    "fixed_hits": len(fixed & changed),
                    "rerank_hits": len(rerank & changed),
                })
            if task_rows:
                available = sum(item["available"] for item in task_rows)
                localization.append({
                    "fold": fold,
                    "tasks": len(task_rows),
                    "available": available,
                    "fixed_recall": sum(item["fixed_hits"]
                                        for item in task_rows) / available,
                    "rerank_recall": sum(item["rerank_hits"]
                                         for item in task_rows) / available,
                    "fixed_precision": sum(item["fixed_hits"]
                                           for item in task_rows)
                    / (TOP_K * len(task_rows)),
                    "rerank_precision": sum(item["rerank_hits"]
                                            for item in task_rows)
                    / (TOP_K * len(task_rows)),
                })
        fold_details.append({
            "fold": fold,
            "train_pairs": len(train),
            "test_pairs": len(test),
            "train_repositories": len({rows[i]["repo"] for i in train}),
            "test_repositories": len({rows[i]["repo"] for i in test}),
            "training_conflicts": sum(train_y),
            "test_conflicts": sum(labels[rows[i]["instance_id"]]
                                  for i in test),
            "training_tasks": fit_info["training_tasks"],
            "skipped_tasks": fit_info["skipped_tasks"],
            "training_examples": fit_info["examples"],
            "alpha": best_alpha,
        })
    if any(value is None for values in scores.values() for value in values):
        raise ExperimentError("a pair candidate did not score every row")
    models = {}
    for name in CANDIDATES:
        models[name] = _pooled(y, scores[name], clusters, BOOTSTRAP)
    fixed_comparators = ["fixed_shortlist_overlap", "char_top5_overlap",
                         "lexical_cosine"]
    strongest = max(fixed_comparators, key=lambda name: models[name][
        "average_precision"])
    paired = {}
    for name in CANDIDATES:
        if name in ("blend", "constant"):
            continue
        change = paired_difference(
            y, scores["blend"], scores[name], clusters,
            average_precision, BOOTSTRAP, BOOTSTRAP_SEED)
        change["direction"] = f"blend minus {name}"
        change["share_blend_better"] = change.pop("share_a_better")
        paired[name] = change
    localization_summary = {
        "folds": localization,
        "mean_fixed_recall": _mean([item["fixed_recall"]
                                     for item in localization]),
        "mean_rerank_recall": _mean([item["rerank_recall"]
                                      for item in localization]),
        "mean_fixed_precision": _mean([item["fixed_precision"]
                                       for item in localization]),
        "mean_rerank_precision": _mean([item["rerank_precision"]
                                        for item in localization]),
        "note": "localization is task-level and separate from pair AP",
    }
    return {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": protocol["protocol_sha256"],
        "cohort": {"pairs": len(rows),
                   "repositories": len({row["repo"] for row in rows}),
                   "conflicts": sum(y), "prevalence": sum(y) / len(y)},
        "attrition": attrition,
        "preflight": pre,
        "folds": fold_details,
        "models": models,
        "paired_ap_vs_blend": paired,
        "strongest_fixed_comparator": strongest,
        "blend_minus_strongest": paired[strongest],
        "blend_minus_lexical": paired["lexical_cosine"],
        "localization": localization_summary,
        "alphas": alphas,
        "efficiency": {
            "total_seconds": time.perf_counter() - started,
            "shortlist_seconds": pre["shortlist_seconds"],
            "reranker_fit_seconds": fit_seconds["reranker"],
            "processes": 1,
            "blas_threads": 1,
            "peak_rss_kb": _peak_rss(),
            "api_spend_usd": 0.0,
        },
        "final_coefficients": final_coefficients(rows, labels, shortlists),
        "success": {
            "pair_gain_required": True,
            "localization_only_is_not_success": True,
            "blend_gain_over_strongest": paired[strongest]["point"],
            "blend_gain_interval": [paired[strongest]["low"],
                                    paired[strongest]["high"]],
        },
        "limits": [
            "Development evidence only; sealed test never read or scored.",
            "Cutoff tree is first-parent and no later than the earlier issue creation; changed paths come from the cached PR rows.",
            "Path-level supervision uses touched paths only as training targets and evaluation labels.",
            "Shortlist is fixed before fitting; no labels enter the shortlist or candidate features.",
            "Fifteen conflicts; localization and pair results are descriptive.",
        ],
    }


def _mean(values):
    return float(sum(values) / len(values)) if values else None


def _peak_rss():
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def final_coefficients(rows, labels, shortlists) -> dict:
    examples = []
    targets = []
    for row in rows:
        for side in ("a", "b"):
            changed = row["changed"][side] & row["tree_set"]
            example = _examples_for_task(
                shortlists[(row["instance_id"], side)], changed)
            if example is None:
                continue
            positives, negatives = example
            for entry in positives:
                examples.append(entry["features"])
                targets.append(1)
            for entry in negatives:
                examples.append(entry["features"])
                targets.append(0)
    matrix = np.asarray(examples, dtype=np.float64)
    scaler = StandardScaler()
    matrix = scaler.fit_transform(matrix)
    model = LogisticRegression(
        C=0.5, class_weight="balanced", max_iter=1000, solver="liblinear",
        random_state=0)
    model.fit(matrix, targets)
    return {
        "features": list(FEATURES),
        "coefficients": [float(value) for value in model.coef_[0]],
        "intercept": float(model.intercept_[0]),
        "C": 0.5,
        "scaler_mean": [float(value) for value in scaler.mean_],
        "scaler_scale": [float(value) for value in scaler.scale_],
        "examples": len(targets),
        "note": "descriptive final fit on all development training examples",
    }


def self_check(workdir=None) -> dict:
    import tempfile
    root = Path(workdir or tempfile.mkdtemp(prefix="aux-path-smoke-"))
    paths = ["src/auth.py", "src/billing.py", "tests/test_auth.py",
             "docs/readme.md"]
    tree = set(paths)
    shortlist = build_shortlist(
        "Fix login token in src/auth.py and tests/test_auth.py", paths, tree)
    if not shortlist["entries"]:
        raise AssertionError("shortlist is empty")
    features = shortlist["entries"][0]["features"]
    if len(features) != len(FEATURES):
        raise AssertionError("feature width mismatch")
    return {"shortlist_entries": len(shortlist["entries"]),
            "feature_width": len(features)}
