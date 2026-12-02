"""Sparse history-localized edit suggestions for pre-start conflict risk.

Development-only follow-up to the hashed text plus localization model. The
only history used is the first-parent history of an already-held anchor,
walked back to a commit no later than the earlier issue creation. Nothing
after that cutoff, the current branch, patch targets or file contents are
read.

The public aggregate contains counts and metrics only. The private checkpoint
contains numeric per-pair features, not task text, commit subjects or paths.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from evaltools import splits
from evaltools.bootstrap import cluster_bootstrap, paired_difference
from evaltools.metrics import average_precision

from .files import predict_files
from .prestart_learned import (
    ProtocolError,
    _ap_minus_prevalence,
    _timing_summary,
    _v02_scores,
    attach_dev_labels,
    canonical_json,
    expected_top_capture,
    fit_logistic,
    fit_text_encoder,
    load_dev_cohort,
    sha256_file,
    text_cosine,
)

PROTOCOL_VERSION = "prestart-history-localized-dev-1"
MAX_COMMITS = 300
MAX_LOG_BYTES = 8 * 1024**2
MAX_TREE_PATHS = 50000
TOP_RETRIEVED_COMMITS = 8
TOP_PATHS = 20
BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20261202
CANDIDATES = (
    "constant",
    "task_cosine",
    "lexical_overlap",
    "history_overlap",
    "fixed_blend",
    "lexical_logistic",
    "history_logistic",
    "v02_dev_refit",
)
BASELINES = (
    "constant",
    "task_cosine",
    "lexical_overlap",
    "history_overlap",
    "fixed_blend",
    "lexical_logistic",
    "v02_dev_refit",
)
HISTORY_FEATURES = (
    "hist_top1_shared",
    "hist_top3_share",
    "hist_top5_share",
    "hist_weighted_overlap",
    "hist_top5_jaccard",
    "hist_best_rank_inverse",
    "hist_candidate_jaccard",
    "hist_log_paths_a",
    "hist_log_paths_b",
    "hist_has_both",
    "hist_has_one",
    "hist_no_history",
)


class HistoryError(ValueError):
    """A bounded history collection step failed."""


def load_protocol(path) -> dict:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = document.get("protocol_sha256")
    body = {key: value for key, value in document.items()
            if key != "protocol_sha256"}
    actual = hashlib.sha256(canonical_json(body)).hexdigest()
    if expected != actual:
        raise ProtocolError("history protocol digest does not match")
    if document.get("protocol_version") != PROTOCOL_VERSION:
        raise ProtocolError("unexpected history protocol version")
    return document


def _parse_time(value):
    if not value:
        return None
    from datetime import datetime
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _git(clone, args, timeout=60) -> str:
    environment = dict(os.environ)
    environment["GIT_OPTIONAL_LOCKS"] = "0"
    environment["GIT_TERMINAL_PROMPT"] = "0"
    try:
        result = subprocess.run(
            ["git", "-C", str(clone), *args], capture_output=True,
            text=True, timeout=timeout, env=environment)
    except (OSError, subprocess.SubprocessError) as exc:
        raise HistoryError(f"git command failed: {exc}") from exc
    if result.returncode != 0:
        raise HistoryError("git command returned non-zero")
    return result.stdout


def clone_directory(history_root, repo: str) -> Path:
    return Path(history_root) / repo.replace("/", "__")


def cutoff_commit(clone, anchor: str, issue_cut, timeout=60):
    if not anchor or issue_cut is None:
        return None
    value = issue_cut.isoformat(timespec="seconds")
    output = _git(clone, [
        "rev-list", "--first-parent", "--before=" + value,
        "--max-count=1", anchor], timeout=timeout)
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    return lines[0] if lines else None


def cutoff_time(clone, commit: str, timeout=30):
    output = _git(clone, ["show", "-s", "--format=%cI", commit],
                  timeout=timeout)
    return _parse_time(output.strip())


def tree_paths(clone, commit: str, timeout=60) -> list[str]:
    output = _git(clone, ["ls-tree", "-r", "--name-only", commit],
                  timeout=timeout)
    paths = [line for line in output.splitlines() if line]
    if len(paths) > MAX_TREE_PATHS:
        raise HistoryError("cutoff tree exceeds the path cap")
    return paths


def parse_log(text: str) -> list[dict]:
    records = []
    current = None
    for line in text.splitlines():
        if line.startswith("@@"):
            if current is not None:
                records.append(current)
            parts = line[2:].split("\t", 2)
            if len(parts) != 3:
                current = None
                continue
            current = {"commit": parts[0], "date": parts[1],
                       "subject": parts[2], "paths": []}
        elif line.strip() and current is not None:
            current["paths"].append(line.strip())
    if current is not None:
        records.append(current)
    return [record for record in records if record["paths"]]


def commit_history(clone, commit: str, timeout=60) -> list[dict]:
    output = _git(clone, [
        "log", "--first-parent", "--no-merges",
        "--format=@@%H%x09%cI%x09%s", "--name-only",
        "--max-count=%d" % MAX_COMMITS, commit], timeout=timeout)
    if len(output.encode("utf-8")) > MAX_LOG_BYTES:
        raise HistoryError("commit log exceeds the byte cap")
    records = parse_log(output)
    if len(records) > MAX_COMMITS:
        raise HistoryError("commit log exceeds the commit cap")
    return records


def _top_paths(weights: dict[str, float]) -> dict:
    ordered = sorted(weights.items(), key=lambda item: (-item[1], item[0]))
    top = [path for path, _score in ordered[:TOP_PATHS]]
    return {
        "top1": top[0] if top else None,
        "top3": top[:3],
        "top5": top[:5],
        "top20": top,
        "ranks": {path: index + 1 for index, path in enumerate(top)},
        "weights": weights,
    }


def _task_history(task: str, vectorizer, matrix, records) -> dict:
    if not records:
        return {"top1": None, "top3": [], "top5": [], "top20": [],
                "ranks": {}, "weights": {}}
    query = vectorizer.transform([task])
    scores = (query @ matrix.T).toarray()[0]
    order = np.argsort(-scores)
    weights: dict[str, float] = {}
    for rank, index in enumerate(order[:TOP_RETRIEVED_COMMITS]):
        score = float(scores[index])
        if score <= 0:
            continue
        for path in records[index]["paths"]:
            weights[path] = weights.get(path, 0.0) + score / (1.0 + rank)
    if weights:
        norm = math.sqrt(sum(value * value for value in weights.values()))
        weights = {path: value / norm for path, value in weights.items()}
    return _top_paths(weights)


def history_features(task_a: str, task_b: str,
                     records: list[dict]) -> dict:
    empty = {name: 0.0 for name in HISTORY_FEATURES}
    if not records:
        empty["hist_no_history"] = 1.0
        return empty
    subjects = [record["subject"] or "" for record in records]
    if not any(subject.strip() for subject in subjects):
        empty["hist_no_history"] = 1.0
        return empty
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), sublinear_tf=True, lowercase=True,
        min_df=1, token_pattern=r"(?u)\b\w\w+\b")
    try:
        matrix = vectorizer.fit_transform(subjects)
    except ValueError:
        empty["hist_no_history"] = 1.0
        return empty
    first = _task_history(task_a, vectorizer, matrix, records)
    second = _task_history(task_b, vectorizer, matrix, records)
    weights_a, weights_b = first["weights"], second["weights"]
    shared = set(weights_a) & set(weights_b)
    top5_a, top5_b = set(first["top5"]), set(second["top5"])
    top20_a, top20_b = set(first["top20"]), set(second["top20"])
    union5 = top5_a | top5_b
    union20 = top20_a | top20_b
    best_rank = min((first["ranks"][path] + second["ranks"][path]
                     for path in shared
                     if path in first["ranks"] and path in second["ranks"]),
                    default=None)
    features = {
        "hist_top1_shared": (
            1.0 if first["top1"] and first["top1"] == second["top1"] else 0.0),
        "hist_top3_share": len(set(first["top3"]) & set(second["top3"])) / 3.0,
        "hist_top5_share": len(shared & top5_a & top5_b) / 5.0,
        "hist_weighted_overlap": sum(
            weights_a[path] * weights_b[path] for path in shared),
        "hist_top5_jaccard": len(top5_a & top5_b) / len(union5)
        if union5 else 0.0,
        "hist_best_rank_inverse": (
            1.0 / (1.0 + best_rank) if best_rank is not None else 0.0),
        "hist_candidate_jaccard": len(top20_a & top20_b) / len(union20)
        if union20 else 0.0,
        "hist_log_paths_a": math.log1p(len(weights_a)),
        "hist_log_paths_b": math.log1p(len(weights_b)),
        "hist_has_both": 1.0 if weights_a and weights_b else 0.0,
        "hist_has_one": 1.0 if bool(weights_a) != bool(weights_b) else 0.0,
        "hist_no_history": 0.0 if weights_a or weights_b else 1.0,
    }
    return features


def _path_rank(task: str, paths: list[str]) -> list[tuple[str, float]]:
    if not task.strip() or not paths:
        return []
    return [(path, float(score))
            for path, score in predict_files(task, paths, top_k=5)
            if score > 0]


def lexical_features(task_a: str, task_b: str,
                     paths: list[str]) -> dict:
    first = _path_rank(task_a, paths)
    second = _path_rank(task_b, paths)
    ranks_a = {path: index + 1 for index, (path, _score) in enumerate(first)}
    ranks_b = {path: index + 1 for index, (path, _score) in enumerate(second)}
    shared = set(ranks_a) & set(ranks_b)
    union = set(ranks_a) | set(ranks_b)
    harmonic = sum(1.0 / value for value in range(1, 6))
    weighted = sum((1.0 / ranks_a[path] + 1.0 / ranks_b[path]) / 2.0
                   for path in shared) / (2.0 * harmonic)
    return {
        "lexical_overlap": len(shared) / len(union) if union else 0.0,
        "lexical_weighted_overlap": weighted,
    }


def pair_entry(row: dict, issue_cut, clone: Path, history_root: Path,
               timeout: int = 60) -> dict:
    started = time.perf_counter()
    entry = {
        "instance_id": row["instance_id"],
        "status": "no_history",
        "cutoff_found": 0,
        "tree_files": 0,
        "commits_used": 0,
        "history_seconds": 0.0,
        "lexical_seconds": 0.0,
    }
    for name in HISTORY_FEATURES:
        entry[name] = 0.0
    entry["hist_no_history"] = 1.0
    entry["lexical_overlap"] = 0.0
    entry["lexical_weighted_overlap"] = 0.0
    anchor = row["anchor_commit"]
    cutoff = cutoff_commit(clone, anchor, issue_cut, timeout)
    if not cutoff:
        entry["elapsed_seconds"] = time.perf_counter() - started
        return entry
    cutoff_at = cutoff_time(clone, cutoff)
    if cutoff_at is None or cutoff_at > issue_cut:
        entry["status"] = "cutoff_after_issue"
        entry["elapsed_seconds"] = time.perf_counter() - started
        return entry
    entry["cutoff_found"] = 1
    tree = tree_paths(clone, cutoff, timeout)
    entry["tree_files"] = len(tree)
    lexical_started = time.perf_counter()
    entry.update(lexical_features(row["task_a"], row["task_b"], tree))
    entry["lexical_seconds"] = time.perf_counter() - lexical_started
    history_started = time.perf_counter()
    records = commit_history(clone, cutoff, timeout)
    entry.update(history_features(row["task_a"], row["task_b"], records))
    entry["history_seconds"] = time.perf_counter() - history_started
    entry["commits_used"] = len(records)
    entry["status"] = "ok"
    entry["elapsed_seconds"] = time.perf_counter() - started
    return entry


def load_history_cohort(protocol: dict, private_root: Path,
                        history_root: Path, table_path, sealed_path,
                        stage_path) -> tuple[list[dict], dict[int, int], dict]:
    records, audit = load_dev_cohort(
        table_path, sealed_path, stage_path, require_snapshot=False)
    labels = attach_dev_labels(records, table_path, sealed_path)
    table = json.loads(Path(table_path).read_text(encoding="utf-8"))
    pairs = {pair["instance_id"]: pair for pair in table["pairs"]}
    manifest = json.loads(Path(
        protocol["inputs"]["history_manifest_path"]).read_text(
            encoding="utf-8"))
    history = {record["instance_id"]: record
               for record in manifest.get("records", [])}
    rows = []
    for record in records:
        if not record["strict"]:
            continue
        history_record = history.get(record["instance_id"])
        if not history_record:
            continue
        if not (history_record.get("clone_ok")
                and history_record.get("history_available")):
            continue
        pair = pairs[record["instance_id"]]
        first = _parse_time(pair.get("issue_created_a"))
        second = _parse_time(pair.get("issue_created_b"))
        if not first or not second:
            continue
        issue_cut = min(first, second)
        clone = clone_directory(history_root, history_record["repo"])
        rows.append({
            **record,
            "issue_cut": issue_cut,
            "anchor_commit": history_record.get("anchor", {}).get("commit"),
            "clone": clone,
            "history_record": history_record,
        })
    audit["history_rows"] = len(rows)
    audit["history_repositories"] = len({row["repo"] for row in rows})
    audit["history_conflicts"] = sum(labels[row["instance_id"]]
                                     for row in rows)
    return rows, labels, audit


def preflight(protocol: dict, private_root: Path, history_root: Path,
              table_path, sealed_path, stage_path) -> dict:
    rows, labels, audit = load_history_cohort(
        protocol, private_root, history_root, table_path, sealed_path,
        stage_path)
    started = time.perf_counter()
    clones = anchors = cutoffs = trees = 0
    times = []
    tree_counts = []
    for row in rows:
        clone = row["clone"]
        if clone.is_dir():
            clones += 1
        if row["anchor_commit"]:
            anchors += 1
        try:
            cutoff = cutoff_commit(clone, row["anchor_commit"],
                                   row["issue_cut"])
        except HistoryError:
            cutoff = None
        seconds = time.perf_counter() - started
        if cutoff:
            cutoffs += 1
            try:
                paths = tree_paths(clone, cutoff)
                trees += 1
                tree_counts.append(len(paths))
            except HistoryError:
                pass
        times.append(seconds)
    total = time.perf_counter() - started
    conflicts = sum(labels[row["instance_id"]] for row in rows)
    coverage = clones / len(rows) if rows else 0.0
    blocked = (
        len(rows) < protocol["preflight"]["required_pairs_with_cutoff"]
        or conflicts < protocol["preflight"]["required_conflicts"]
        or coverage < protocol["preflight"]["required_clone_coverage"]
        or cutoffs < protocol["preflight"]["required_pairs_with_cutoff"]
        or total > protocol["preflight"]["runtime_bound_seconds"])
    return {
        "cohort": {"pairs": len(rows), "repositories": audit["history_repositories"],
                   "conflicts": conflicts,
                   "prevalence": conflicts / len(rows) if rows else 0.0},
        "coverage": {"clones": clones, "anchors": anchors,
                     "cutoff_commits": cutoffs, "trees": trees,
                     "clone_coverage": coverage},
        "tree_paths": {"min": min(tree_counts) if tree_counts else None,
                       "max": max(tree_counts) if tree_counts else None},
        "runtime": {"preflight_seconds": total},
        "blocked": blocked,
        "thresholds": protocol["preflight"],
        "audit": audit,
    }


def read_checkpoint(path) -> dict[str, dict]:
    result = {}
    if not Path(path).is_file():
        return result
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and row.get("instance_id"):
            result[row["instance_id"]] = row
    return result


def append_checkpoint(path, entry: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    line = json.dumps(entry, sort_keys=True) + "\n"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(descriptor, line.encode("utf-8"))
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def collect(protocol: dict, private_root: Path, history_root: Path,
            table_path, sealed_path, stage_path, checkpoint,
            deadline_seconds: int = 1800) -> dict:
    rows, labels, audit = load_history_cohort(
        protocol, private_root, history_root, table_path, sealed_path,
        stage_path)
    config_hash = hashlib.sha256(
        (protocol["protocol_sha256"] + "|collect-v1|"
         + sha256_file(Path(__file__))).encode()).hexdigest()
    existing = read_checkpoint(checkpoint)
    started = time.perf_counter()
    counts = Counter()
    for index, row in enumerate(rows):
        if time.perf_counter() - started > deadline_seconds:
            raise HistoryError("collection deadline reached; checkpoint kept")
        current = existing.get(row["instance_id"])
        if current and current.get("config_sha256") == config_hash:
            counts["resumed"] += 1
            continue
        try:
            entry = pair_entry(row, row["issue_cut"], row["clone"],
                               history_root)
        except HistoryError as exc:
            entry = {"instance_id": row["instance_id"],
                     "status": "blocked", "blocked_reason": str(exc)[:120],
                     "cutoff_found": 0, "tree_files": 0, "commits_used": 0,
                     "hist_no_history": 1.0}
            counts["blocked"] += 1
        entry["config_sha256"] = config_hash
        append_checkpoint(checkpoint, entry)
        existing[row["instance_id"]] = entry
        counts[entry.get("status", "unknown")] += 1
        if (index + 1) % 10 == 0:
            print(f"collected {index + 1}/{len(rows)} "
                  f"elapsed={time.perf_counter() - started:.1f}s")
    entries = [existing[row["instance_id"]] for row in rows]
    return {
        "pairs": len(rows),
        "conflicts": sum(labels[row["instance_id"]] for row in rows),
        "checkpoint": str(checkpoint),
        "config_sha256": config_hash,
        "status_counts": dict(counts),
        "elapsed_seconds": time.perf_counter() - started,
        "ok_entries": sum(1 for entry in entries if entry.get("status") == "ok"),
        "history_both": sum(1 for entry in entries
                            if entry.get("hist_has_both") == 1.0),
        "history_one": sum(1 for entry in entries
                           if entry.get("hist_has_one") == 1.0),
        "history_none": sum(1 for entry in entries
                            if entry.get("hist_no_history") == 1.0),
    }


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
        train = train.tolist()
        test = test.tolist()
        splits.assert_no_leakage(
            splits.take(folded, train), splits.take(folded, test))
        folds.append((train, test))
    return folds


def _randomize_scores(length):
    return [None] * length


def _fit_and_score(train_x, test_x, y_train):
    scaler = StandardScaler()
    train = scaler.fit_transform(train_x)
    test = scaler.transform(test_x)
    model = fit_logistic(train, y_train)
    return [float(value) for value in model.predict_proba(test)[:, 1]]


def evaluate(protocol: dict, rows, labels, entries: dict[str, dict],
             n_boot: int = BOOTSTRAP) -> dict:
    for row in rows:
        row["file_count"] = int(entries[row["instance_id"]].get(
            "tree_files", 0) or 0)
    folds = _stratified_folds(rows, labels)
    scores = {name: [None] * len(rows) for name in CANDIDATES}
    fit_seconds = Counter()
    fold_details = []
    for train, test in folds:
        train_rows = [rows[i] for i in train]
        test_rows = [rows[i] for i in test]
        y_train = [labels[row["instance_id"]] for row in train_rows]
        prior = sum(y_train) / len(y_train)
        encoder_started = time.perf_counter()
        encoder = fit_text_encoder(train_rows)
        cosine_train = text_cosine(encoder, train_rows)
        cosine_test = text_cosine(encoder, test_rows)
        fit_seconds["text_encoder"] += time.perf_counter() - encoder_started
        for index in test:
            scores["constant"][index] = prior
        for index, value in zip(test, cosine_test):
            scores["task_cosine"][index] = float(value)
            entry = entries[rows[index]["instance_id"]]
            lexical = float(entry.get("lexical_overlap", 0.0))
            history = float(entry.get("hist_weighted_overlap", 0.0))
            scores["lexical_overlap"][index] = lexical
            scores["history_overlap"][index] = history
            scores["fixed_blend"][index] = 0.5 * lexical + 0.5 * history

        train_lexical = np.asarray([
            [float(entries[row["instance_id"]].get("lexical_overlap", 0.0)),
             cosine] for row, cosine in zip(train_rows, cosine_train)])
        test_lexical = np.asarray([
            [float(entries[row["instance_id"]].get("lexical_overlap", 0.0)),
             cosine] for row, cosine in zip(test_rows, cosine_test)])
        started = time.perf_counter()
        lexical_scores = _fit_and_score(
            train_lexical, test_lexical, y_train)
        fit_seconds["lexical_logistic"] += time.perf_counter() - started
        for index, value in zip(test, lexical_scores):
            scores["lexical_logistic"][index] = value

        train_history = np.asarray([
            [float(entries[row["instance_id"]].get("lexical_overlap", 0.0)),
             float(entries[row["instance_id"]].get("hist_weighted_overlap", 0.0)),
             float(entries[row["instance_id"]].get("hist_has_both", 0.0)),
             cosine] for row, cosine in zip(train_rows, cosine_train)])
        test_history = np.asarray([
            [float(entries[row["instance_id"]].get("lexical_overlap", 0.0)),
             float(entries[row["instance_id"]].get("hist_weighted_overlap", 0.0)),
             float(entries[row["instance_id"]].get("hist_has_both", 0.0)),
             cosine] for row, cosine in zip(test_rows, cosine_test)])
        started = time.perf_counter()
        history_scores = _fit_and_score(
            train_history, test_history, y_train)
        fit_seconds["history_logistic"] += time.perf_counter() - started
        for index, value in zip(test, history_scores):
            scores["history_logistic"][index] = value

        started = time.perf_counter()
        v02 = _v02_scores(train_rows, test_rows, y_train)
        fit_seconds["v02_dev_refit"] += time.perf_counter() - started
        for index, value in zip(test, v02):
            scores["v02_dev_refit"][index] = value

        fold_details.append({
            "fold": len(fold_details),
            "train_pairs": len(train),
            "test_pairs": len(test),
            "train_repositories": len({rows[i]["repo"] for i in train}),
            "test_repositories": len({rows[i]["repo"] for i in test}),
            "training_conflicts": sum(y_train),
            "test_conflicts": sum(labels[rows[i]["instance_id"]]
                                  for i in test),
            "repository_disjoint": not (
                {rows[i]["repo"] for i in train}
                & {rows[i]["repo"] for i in test}),
        })
    if any(value is None for values in scores.values() for value in values):
        raise ValueError("a history candidate did not score every row")
    return _report(rows, labels, entries, scores, folds, fold_details,
                   fit_seconds, n_boot)


def _pooled_metrics(labels, values, clusters, n_boot):
    result = {
        "average_precision": float(average_precision(labels, values)),
        "roc_auc": float(roc_auc_score(labels, values)),
        "top_20_percent": expected_top_capture(labels, values, 0.20),
        "average_precision_interval": cluster_bootstrap(
            labels, values, clusters, average_precision, n_boot,
            BOOTSTRAP_SEED),
        "ap_minus_prevalence": _ap_minus_prevalence(
            labels, values, clusters, n_boot, BOOTSTRAP_SEED),
    }
    return result


def _fold_metrics(labels, values):
    result = {"pairs": len(labels), "conflicts": sum(labels)}
    if len(set(labels)) < 2:
        result["viable"] = False
        return result
    result.update({
        "viable": True,
        "average_precision": float(average_precision(labels, values)),
        "roc_auc": float(roc_auc_score(labels, values)),
        "ap_minus_prevalence": (
            float(average_precision(labels, values))
            - sum(labels) / len(labels)),
        "top_20_percent": expected_top_capture(labels, values, 0.20),
    })
    return result


def _report(rows, labels, entries, scores, folds, fold_details, fit_seconds,
            n_boot) -> dict:
    y = [labels[row["instance_id"]] for row in rows]
    clusters = [row["repo"] for row in rows]
    models = {}
    for name in CANDIDATES:
        models[name] = _pooled_metrics(y, scores[name], clusters, n_boot)
    strongest = max(BASELINES, key=lambda name: models[name][
        "average_precision"])
    paired = {}
    for name in CANDIDATES:
        if name == "history_logistic":
            continue
        change = paired_difference(
            y, scores["history_logistic"], scores[name], clusters,
            average_precision, n_boot, BOOTSTRAP_SEED)
        change["direction"] = f"history_logistic minus {name}"
        change["share_history_better"] = change.pop("share_a_better")
        paired[name] = change
    within = {name: [] for name in CANDIDATES}
    within_rows = []
    for fold, (train, test) in enumerate(folds):
        fold_labels = [labels[rows[i]["instance_id"]] for i in test]
        row = {"fold": fold, "pairs": len(test),
               "conflicts": sum(fold_labels), "models": {}}
        for name in CANDIDATES:
            metrics = _fold_metrics(fold_labels, [scores[name][i] for i in test])
            row["models"][name] = metrics
            if metrics.get("viable"):
                within[name].append(metrics)
        within_rows.append(row)

    def mean_metric(name, key):
        values = [row[key] for row in within[name] if key in row]
        return float(sum(values) / len(values)) if values else None

    paired_within = {}
    for candidate, comparator in (
            ("history_logistic", "lexical_logistic"),
            ("history_logistic", strongest),
            ("history_overlap", "task_cosine"),
            ("fixed_blend", "task_cosine")):
        differences = []
        for row in within_rows:
            first = row["models"][candidate].get("average_precision")
            second = row["models"][comparator].get("average_precision")
            if first is not None and second is not None:
                differences.append(first - second)
        paired_within[f"{candidate}_minus_{comparator}"] = {
            "per_fold": differences,
            "mean": sum(differences) / len(differences)
            if differences else None,
            "positive_folds": sum(1 for value in differences if value > 0),
            "folds": len(differences),
        }
    coverage = {
        "pairs": len(rows),
        "history_both": sum(1 for row in rows if entries[
            row["instance_id"]].get("hist_has_both") == 1.0),
        "history_one": sum(1 for row in rows if entries[
            row["instance_id"]].get("hist_has_one") == 1.0),
        "history_none": sum(1 for row in rows if entries[
            row["instance_id"]].get("hist_no_history") == 1.0),
        "tasks_without_history_a": sum(
            1 for row in rows if entries[row["instance_id"]].get(
                "hist_log_paths_a", 0.0) == 0.0),
        "tasks_without_history_b": sum(
            1 for row in rows if entries[row["instance_id"]].get(
                "hist_log_paths_b", 0.0) == 0.0),
        "median_tree_files": _median([entries[row["instance_id"]].get(
            "tree_files", 0) for row in rows]),
        "median_commits_used": _median([entries[row["instance_id"]].get(
            "commits_used", 0) for row in rows]),
    }
    elapsed = [float(entries[row["instance_id"]].get(
        "elapsed_seconds", 0.0)) for row in rows]
    return {
        "cohort": {"pairs": len(rows), "conflicts": sum(y),
                   "repositories": len(set(clusters)),
                   "prevalence": sum(y) / len(y)},
        "folds": fold_details,
        "models": models,
        "paired_ap_vs_history": paired,
        "strongest_baseline": strongest,
        "primary_minus_strongest": paired[strongest],
        "primary_minus_lexical_logistic": paired["lexical_logistic"],
        "within_fold": {
            "folds": within_rows,
            "mean": {
                name: {
                    "average_precision": mean_metric(name, "average_precision"),
                    "roc_auc": mean_metric(name, "roc_auc"),
                    "ap_minus_prevalence": mean_metric(
                        name, "ap_minus_prevalence"),
                } for name in CANDIDATES
            },
            "paired_ap": paired_within,
        },
        "coverage": coverage,
        "efficiency": {
            "collection_seconds_total": sum(elapsed),
            "collection_seconds": _timing_summary(elapsed),
            "fit_seconds_by_candidate": dict(fit_seconds),
            "processes": 1,
            "blas_threads": 1,
            "peak_rss_kb": _peak_rss_kb(),
            "api_spend_usd": 0.0,
        },
        "limits": [
            "Retrospective development evidence only; sealed test never read or scored.",
            "History is first-parent and cut at a commit no later than the earlier issue creation; later commits and current branches are excluded.",
            "Commit subjects and changed paths are used; file contents, patches and merge outcomes are not.",
            "Coverage is reported; no-history pairs keep lexical and text features with explicit fallback indicators.",
            "Fifteen conflicts is below a confident sample size; the result is descriptive.",
        ],
    }


def _median(values):
    ordered = sorted(values)
    if not ordered:
        return None
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _peak_rss_kb():
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def final_coefficients(rows, labels, entries) -> dict:
    y = [labels[row["instance_id"]] for row in rows]
    encoder = fit_text_encoder(rows)
    cosine = text_cosine(encoder, rows)
    train = np.asarray([
        [float(entries[row["instance_id"]].get("lexical_overlap", 0.0)),
         float(entries[row["instance_id"]].get("hist_weighted_overlap", 0.0)),
         float(entries[row["instance_id"]].get("hist_has_both", 0.0)),
         value] for row, value in zip(rows, cosine)])
    scaler = StandardScaler()
    matrix = scaler.fit_transform(train)
    model = fit_logistic(matrix, y)
    return {
        "features": ["lexical_overlap", "hist_weighted_overlap",
                     "hist_has_both", "task_cosine"],
        "coefficients": [float(value) for value in model.coef_[0]],
        "intercept": float(model.intercept_[0]),
        "C": 0.1,
        "scaler_mean": [float(value) for value in scaler.mean_],
        "scaler_scale": [float(value) for value in scaler.scale_],
        "note": "fitted on all development rows for descriptive coefficients only",
    }
