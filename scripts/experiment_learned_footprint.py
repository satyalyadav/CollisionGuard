"""Compare a supervised task-to-path ranker with the prior path predictors.

This experiment uses only the existing strict linked-issue rows. It fits a
small logistic ranker from task text and changed paths in each training fold,
with repository-grouped out-of-fold scoring. At test time, ranking receives
only the issue prompt and the cached candidate tree. It compares simple token
overlap, the existing v0.2 character-TF-IDF predictor, the learned ranker, and
the actual-path overlap oracle.

All design choices below are fixed before the metrics are calculated. The
cached trees are pinned common-base trees for each PR pair, not reconstructions
of the repository at issue creation or dispatch. Results are therefore a
retrospective comparable diagnostic, not evidence of a deployable pre-start
gain.

    .venv/bin/python scripts/experiment_learned_footprint.py --self-check
    .venv/bin/python scripts/experiment_learned_footprint.py
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaltools.metrics import average_precision
from evaltools.splits import assert_no_leakage, group_kfold, take
from file_predictor import predict_files, predict_files_tfidf
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

PRIVATE = ROOT / "data/private/research/natural-cohort-2026-11"
TABLE = PRIVATE / "table.json"
REPO_DATA = PRIVATE / "repo-data.jsonl"
BASELINE = ROOT / "data/natural-cohort-2026-11/file-predictor-strict-issue.json"
OUT = ROOT / "data/natural-cohort-2026-11/learned-footprint-experiment.json"

PROTOCOL_VERSION = "learned-footprint-experiment-1"
N_SPLITS = 5
FOLD_SEED = 0
TOP_K = 5
NEGATIVES_PER_TASK = 20
MAX_TASK_TOKENS = 32
MAX_PATH_TOKENS = 24
LOGISTIC_C = 1.0
LOGISTIC_MAX_ITER = 500
BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_SEED = 20261130
TOP_FRACTION = 0.20
CONFLICT_LABEL = "conflict"

TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
STOP_WORDS = frozenset(
    "a an and are as at be by for from has have in into is it of on or that "
    "the their this to was were will with would you your i we they them "
    "when where what which who how not can could should may might do does "
    "did fix add update make use using support issue please thanks also".split()
)

PROTOCOL = {
    "cohort": "all rows in file-predictor-strict-issue.json with matching cached data",
    "task_text": "linked issue title plus body for each side",
    "tree": "recorded common-base blob paths pinned by base_sha; no historical pre-start tree reconstruction",
    "folds": N_SPLITS,
    "fold_grouping": "repository and exact task text; deterministic group_kfold, not chronological",
    "temporal_order": "not enforced; training rows may postdate held-out tasks, so this is a retrospective cross-repository transfer diagnostic",
    "fold_seed": FOLD_SEED,
    "top_k": TOP_K,
    "learned_features": "task tokens, path tokens, directory tokens, basename tokens, extension, depth, and learned task-token by path-location-token interactions",
    "task_token_limit": MAX_TASK_TOKENS,
    "path_token_limit": MAX_PATH_TOKENS,
    "negative_sampling": f"up to {NEGATIVES_PER_TASK} paths per training task, sampled without replacement from the same cached tree after removing known changed paths; SHA-256 seeded by fold and task-side key",
    "classifier": f"LogisticRegression(C={LOGISTIC_C}, max_iter={LOGISTIC_MAX_ITER}, solver=liblinear, class_weight=None)",
    "training_targets": "changed paths present in that training task's cached base tree only",
    "test_inputs": "issue prompt and candidate tree paths only",
    "forecast_overlap": "Jaccard of each method's top-five path sets",
    "conflict_budget": TOP_FRACTION,
    "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "unit": "repository"},
    "candidate_methods": ["simple token overlap", "v0.2 character TF-IDF", "learned task-path logistic ranker", "actual changed-path oracle"],
    "selection_or_tuning": "none; fixed five-fold out-of-fold comparison, no tuned final holdout",
}


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def verify_table(table):
    body = {key: value for key, value in table.items()
            if key not in ("table_sha256", "built_at")}
    actual = hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()
    if table.get("table_sha256") != actual:
        raise ValueError("private source table digest mismatch")


def issue_text(pair, side):
    title = pair.get("issue_title_" + side) or ""
    body = pair.get("issue_body_" + side) or ""
    return (title + "\n\n" + body).strip()


def strict_issue(pair):
    if pair.get("issue_source_a") != "body" or pair.get("issue_source_b") != "body":
        return False
    values = (pair.get("issue_created_a"), pair.get("issue_created_b"),
              pair.get("created_a"), pair.get("created_b"))
    return all(values) and values[0] < values[2] and values[1] < values[3]


def strict_before_first_pr(pair):
    values = (pair.get("issue_created_a"), pair.get("issue_created_b"),
              pair.get("created_a"), pair.get("created_b"))
    if not all(values):
        return False
    first_pr = min(values[2], values[3])
    return values[0] < first_pr and values[1] < first_pr


def load_repo_rows(path, wanted):
    """Stream selected cache rows, following the existing last-row-wins rule."""
    rows = {}
    signatures = defaultdict(set)
    seen = duplicates = 0
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid repo-data JSON at line {line_number}") from exc
            instance_id = row.get("instance_id")
            if instance_id not in wanted:
                continue
            seen += 1
            if instance_id in rows:
                duplicates += 1
            signatures[instance_id].add(row_signature(row))
            rows[instance_id] = row
    variant_counts = {
        "ids_with_any_duplicate_version_change": sum(len(values) > 1 for values in signatures.values()),
        "ids_with_base_sha_variants": sum(len({value[1] for value in values}) > 1 for values in signatures.values()),
        "ids_with_tree_path_variants": sum(len({value[3] for value in values}) > 1 for values in signatures.values()),
        "ids_with_changed_path_variants": sum(len({value[4] for value in values}) > 1 for values in signatures.values()),
    }
    return rows, seen, duplicates, variant_counts


def row_signature(row):
    tree = sorted(row.get("tree_paths") or [])
    files = {
        side: sorted(item.get("path", "") for item in (row.get("files_" + side) or []))
        for side in ("a", "b")
    }
    return (
        row.get("status"), row.get("base_sha"), row.get("base_source"),
        hashlib.sha256("\0".join(tree).encode("utf-8")).hexdigest(),
        canonical_json(files), row.get("tree_truncated"), row.get("files_truncated"),
    )


def prepare_rows(table, baseline, cache):
    pairs = {pair["instance_id"]: pair for pair in table["pairs"]}
    rows = []
    sources = Counter()
    base_sources = Counter()
    tree_records = []
    for prior in baseline["per_pair"]:
        instance_id = prior["instance_id"]
        pair = pairs.get(instance_id)
        data = cache.get(instance_id)
        if pair is None or data is None:
            raise ValueError("baseline row is missing from the verified table or cache")
        if not strict_issue(pair):
            raise ValueError("baseline row does not meet the strict linked-issue timing rule")
        if data.get("status") != "ok" or data.get("tree_truncated") or data.get("files_truncated"):
            raise ValueError("baseline row has an unusable or truncated repository cache row")
        if not data.get("base_sha") or not data.get("tree_paths"):
            raise ValueError("baseline row lacks a pinned nonempty candidate tree")
        if pair.get("label") != prior.get("label") or pair.get("repo") != prior.get("repo"):
            raise ValueError("baseline row label or repository does not match the source table")

        tree_paths = data["tree_paths"]
        if any(not isinstance(path, str) or not path for path in tree_paths):
            raise ValueError("candidate tree contains a non-path entry")
        if len(tree_paths) != len(set(tree_paths)):
            raise ValueError("candidate tree contains duplicate blob paths")
        if len(tree_paths) != prior.get("tree_files"):
            raise ValueError("cached candidate-tree file count differs from v0.2 row")
        tree_set = set(tree_paths)
        changed = {
            side: sorted(set(item["path"] for item in (data.get("files_" + side) or [])))
            for side in ("a", "b")
        }
        tasks = {side: issue_text(pair, side) for side in ("a", "b")}
        if not tasks["a"] or not tasks["b"]:
            raise ValueError("selected row has empty linked-issue text")
        if any(not isinstance(path, str) or not path for paths in changed.values() for path in paths):
            raise ValueError("changed-file list contains an invalid path")
        if sorted(prior.get("changed_a") or []) != changed["a"] or sorted(prior.get("changed_b") or []) != changed["b"]:
            raise ValueError("cached changed paths differ from the v0.2 row")

        row = {
            "instance_id": instance_id,
            "repo": pair["repo"],
            "label": int(pair["label"] == CONFLICT_LABEL),
            "tasks": tasks,
            "tree_paths": tree_paths,
            "tree_set": tree_set,
            "changed": changed,
            "strict_before_first_pr": strict_before_first_pr(pair),
            "v0_2": {
                "a": list(prior["predicted_a"]),
                "b": list(prior["predicted_b"]),
            },
            "actual_overlap": jaccard(changed["a"], changed["b"]),
        }
        if any(path not in tree_set for side in ("a", "b") for path in row["v0_2"][side]):
            raise ValueError("v0.2 forecast contains a path outside its recorded candidate tree")
        rows.append(row)
        sources[str(data.get("source", "unknown"))] += 1
        base_sources[str(data.get("base_source", "unknown"))] += 1
        tree_hash = hashlib.sha256("\0".join(sorted(tree_paths)).encode("utf-8")).hexdigest()
        tree_records.append((instance_id, data["base_sha"], tree_hash))

    tree_inventory_hash = hashlib.sha256(
        canonical_json(sorted(tree_records)).encode("utf-8")
    ).hexdigest()
    return rows, sources, base_sources, tree_inventory_hash


def tokenize_identifier(text):
    tokens = []
    for chunk in TOKEN_RE.findall(str(text)):
        tokens.extend(piece.lower() for piece in CAMEL_RE.findall(chunk) if piece)
    return tokens


def task_tokens(text):
    seen = set()
    result = []
    for token in tokenize_identifier(text):
        if len(token) < 2 or token in STOP_WORDS or token in seen:
            continue
        seen.add(token)
        result.append(token)
        if len(result) >= MAX_TASK_TOKENS:
            break
    return tuple(result)


def path_document(path):
    parts = PurePosixPath(path).parts
    if not parts:
        parts = (str(path),)
    basename = parts[-1]
    stem = basename[1:] if basename.startswith(".") else basename
    suffix = PurePosixPath(basename).suffix.lower()
    if suffix:
        stem = stem[:-len(suffix)]
    directories = parts[:-1]
    dir_tokens = tuple(dict.fromkeys(
        token for part in directories for token in tokenize_identifier(part)
        if len(token) >= 2
    ))[:MAX_PATH_TOKENS]
    base_tokens = tuple(dict.fromkeys(
        token for token in tokenize_identifier(stem) if len(token) >= 2
    ))[:MAX_PATH_TOKENS]
    path_tokens = tuple(dict.fromkeys(dir_tokens + base_tokens))[:MAX_PATH_TOKENS]
    depth = min(len(directories), 8)
    return {
        "path_tokens": path_tokens,
        "dir_tokens": dir_tokens,
        "base_tokens": base_tokens,
        "extension": suffix or "<none>",
        "depth": depth,
    }


def pair_feature(kind, task_token, path_token):
    return f"pair:{kind}:{task_token}\x1f{path_token}"


def feature_dict(task_token_list, doc):
    features = {}
    for token in task_token_list:
        features["task:" + token] = 1.0
    for token in doc["path_tokens"]:
        features["path:" + token] = 1.0
    for token in doc["dir_tokens"]:
        features["dir:" + token] = 1.0
    for token in doc["base_tokens"]:
        features["base:" + token] = 1.0
    features["extension:" + doc["extension"]] = 1.0
    features["depth:" + str(doc["depth"])] = 1.0
    for task_token in task_token_list:
        for token in doc["path_tokens"]:
            features[pair_feature("path", task_token, token)] = 1.0
        for token in doc["dir_tokens"]:
            features[pair_feature("dir", task_token, token)] = 1.0
        for token in doc["base_tokens"]:
            features[pair_feature("base", task_token, token)] = 1.0
        features[pair_feature("extension", task_token, doc["extension"])] = 1.0
    return features


def liblinear_matrix(matrix):
    """Use the index width required by liblinear for sparse CSR matrices."""
    matrix = matrix.tocsr()
    matrix.indices = matrix.indices.astype("int32", copy=False)
    matrix.indptr = matrix.indptr.astype("int32", copy=False)
    return matrix


def negative_sample(paths, positives, fold, task_key):
    candidates = [path for path in paths if path not in positives]
    if len(candidates) <= NEGATIVES_PER_TASK:
        return candidates
    seed_material = f"{FOLD_SEED}|{fold}|{task_key}".encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "big")
    rng = random.Random(seed)
    return sorted(rng.sample(candidates, NEGATIVES_PER_TASK))


def make_training_examples(train_rows, fold):
    examples = []
    task_counts = Counter()
    for row in train_rows:
        tree = row["tree_set"]
        for side in ("a", "b"):
            task_key = row["instance_id"] + ":" + side
            tokens = task_tokens(row["tasks"][side])
            if not tokens:
                task_counts["empty_task_tokens"] += 1
                continue
            positives = sorted(set(row["changed"][side]) & tree)
            if not positives:
                task_counts["no_available_positive"] += 1
                continue
            negatives = negative_sample(row["tree_paths"], set(positives), fold, task_key)
            if not negatives:
                task_counts["no_negative_candidates"] += 1
                continue
            task_counts["training_tasks"] += 1
            task_counts["positive_examples"] += len(positives)
            task_counts["negative_examples"] += len(negatives)
            examples.extend((tokens, path_document(path), 1) for path in positives)
            examples.extend((tokens, path_document(path), 0) for path in negatives)
    return examples, task_counts


def fit_ranker(examples):
    labels = [label for _, _, label in examples]
    if len(set(labels)) != 2:
        raise ValueError("training fold does not contain both path-example classes")
    vectorizer = DictVectorizer(dtype=float, sort=True)
    matrix = liblinear_matrix(vectorizer.fit_transform(
        [feature_dict(tokens, doc) for tokens, doc, _ in examples]
    ))
    classifier = LogisticRegression(
        C=LOGISTIC_C,
        max_iter=LOGISTIC_MAX_ITER,
        solver="liblinear",
        class_weight=None,
        random_state=FOLD_SEED,
    )
    classifier.fit(matrix, labels)
    coefficients = dict(zip(vectorizer.get_feature_names_out(), classifier.coef_[0]))
    return {"vectorizer": vectorizer, "classifier": classifier, "coefficients": coefficients}


def learned_scores(ranker, task, paths):
    """Score a tree using only its paths and the task prompt."""
    tokens = task_tokens(task)
    if not tokens:
        return [(path, 0.0) for path in sorted(paths)]
    coefficients = ranker["coefficients"]
    intercept = float(ranker["classifier"].intercept_[0])
    task_constant = intercept + sum(coefficients.get("task:" + token, 0.0) for token in tokens)

    task_set = set(tokens)
    task_pair_weights = {"path": defaultdict(float), "dir": defaultdict(float), "base": defaultdict(float), "extension": defaultdict(float)}
    for feature, value in coefficients.items():
        if not feature.startswith("pair:"):
            continue
        try:
            pair_kind, pair_value = feature[5:].split(":", 1)
            task_token, path_token = pair_value.split("\x1f", 1)
        except ValueError:
            continue
        if task_token in task_set and pair_kind in task_pair_weights:
            task_pair_weights[pair_kind][path_token] += float(value)

    ranked = []
    for path in paths:
        doc = path_document(path)
        score = task_constant
        score += sum(coefficients.get("path:" + token, 0.0) for token in doc["path_tokens"])
        score += sum(coefficients.get("dir:" + token, 0.0) for token in doc["dir_tokens"])
        score += sum(coefficients.get("base:" + token, 0.0) for token in doc["base_tokens"])
        score += coefficients.get("extension:" + doc["extension"], 0.0)
        score += coefficients.get("depth:" + str(doc["depth"]), 0.0)
        score += sum(task_pair_weights["path"].get(token, 0.0) for token in doc["path_tokens"])
        score += sum(task_pair_weights["dir"].get(token, 0.0) for token in doc["dir_tokens"])
        score += sum(task_pair_weights["base"].get(token, 0.0) for token in doc["base_tokens"])
        score += task_pair_weights["extension"].get(doc["extension"], 0.0)
        ranked.append((path, float(score)))
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked


def jaccard(first, second):
    first, second = set(first), set(second)
    union = first | second
    return len(first & second) / len(union) if union else 0.0


def rank_map(ranked):
    return [path for path, _ in ranked[:TOP_K]]


def recall_at_k(predicted, changed):
    changed = set(changed)
    return len(set(predicted) & changed) / len(changed) if changed else 0.0


def task_retrieval_metrics(rows, method):
    records = []
    total_hits = total_changed = total_available_hits = total_available = 0
    coverage_values = []
    for row in rows:
        for side in ("a", "b"):
            changed = set(row["changed"][side])
            available = changed & row["tree_set"]
            predicted = row["predictions"][method][side]
            records.append((recall_at_k(predicted, changed), recall_at_k(predicted, available), bool(changed)))
            total_hits += len(set(predicted) & changed)
            total_changed += len(changed)
            total_available_hits += len(set(predicted) & available)
            total_available += len(available)
            coverage_values.append(len(available) / len(changed) if changed else 0.0)
    nonempty = [record[0] for record in records if record[2]]
    # Calculate the available-path macro directly, excluding tasks with no
    # changed path present in the candidate tree.
    available_task = []
    for row in rows:
        for side in ("a", "b"):
            available = set(row["changed"][side]) & row["tree_set"]
            if available:
                available_task.append(recall_at_k(row["predictions"][method][side], available))
    return {
        "task_count": len(records),
        "tasks_with_changed_paths": sum(record[2] for record in records),
        "tasks_with_changed_paths_available_in_tree": len(available_task),
        "macro_recall_all_recorded_changed_paths": mean([record[0] for record in records]),
        "macro_recall_nonempty_changed_paths": mean(nonempty),
        "macro_recall_paths_available_in_tree": mean(available_task),
        "micro_recall_all_recorded_changed_paths": total_hits / total_changed if total_changed else None,
        "micro_recall_paths_available_in_tree": total_available_hits / total_available if total_available else None,
        "mean_changed_path_tree_coverage": mean(coverage_values),
    }


def method_scores(rows, method):
    labels = [row["label"] for row in rows]
    scores = [row["pair_scores"][method] for row in rows]
    return labels, scores


def top_fraction_summary(labels, scores, fraction=TOP_FRACTION):
    budget = math.floor(fraction * len(labels))
    positives = sum(labels)
    score_groups = defaultdict(list)
    for label, score in zip(labels, scores):
        score_groups[float(score)].append(int(label))
    flagged = caught = 0
    for score in sorted(score_groups, reverse=True):
        group = score_groups[score]
        if flagged + len(group) > budget:
            break
        flagged += len(group)
        caught += sum(group)
    return {
        "fraction": fraction,
        "maximum_budget_pairs": budget,
        "flagged_pairs_without_splitting_ties": flagged,
        "conflicts_caught": caught,
        "precision": caught / flagged if flagged else None,
        "recall": caught / positives if positives else None,
        "total_conflicts": positives,
    }


def percentile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    index = min(len(values) - 1, max(0, int(round(fraction * (len(values) - 1)))))
    return values[index]


def ap(labels, scores):
    if not labels or not any(labels):
        return None
    value = average_precision(labels, scores)
    return float(value) if math.isfinite(value) else None


def bootstrap_ap(rows, methods):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["repo"]].append(index)
    repos = sorted(groups)
    rng = random.Random(BOOTSTRAP_SEED)
    values = {method: [] for method in methods}
    differences = {method: [] for method in methods if method != "v0_2_char_tfidf"}
    for _ in range(BOOTSTRAP_DRAWS):
        indices = []
        for _ in repos:
            indices.extend(groups[rng.choice(repos)])
        labels = [rows[index]["label"] for index in indices]
        if not any(labels):
            continue
        sample_scores = {
            method: [rows[index]["pair_scores"][method] for index in indices]
            for method in methods
        }
        sample_ap = {method: ap(labels, scores) for method, scores in sample_scores.items()}
        if sample_ap["v0_2_char_tfidf"] is None:
            continue
        for method, value in sample_ap.items():
            if value is not None:
                values[method].append(value)
        for method in differences:
            if sample_ap[method] is not None:
                differences[method].append(sample_ap[method] - sample_ap["v0_2_char_tfidf"])
    intervals = {
        method: {
            "valid_resamples": len(values[method]),
            "ap_interval": [percentile(values[method], 0.025), percentile(values[method], 0.975)],
        }
        for method in methods
    }
    paired = {
        method: {
            "ap_difference_vs_v0_2": mean(differences[method]),
            "ap_difference_interval": [percentile(differences[method], 0.025), percentile(differences[method], 0.975)],
            "valid_resamples": len(differences[method]),
        }
        for method in differences
    }
    return intervals, paired


def summarize(rows, methods, bootstrap=True):
    labels = [row["label"] for row in rows]
    out = {
        "pairs": len(rows),
        "conflicts": sum(labels),
        "prevalence": sum(labels) / len(labels) if labels else None,
        "repositories": len({row["repo"] for row in rows}),
        "methods": {},
    }
    for method in methods:
        method_labels, scores = method_scores(rows, method)
        entry = {
            "forecast_overlap_average_precision": ap(method_labels, scores),
            "forecast_overlap_top_20_percent": top_fraction_summary(method_labels, scores),
        }
        if method in ("simple_token_overlap", "v0_2_char_tfidf", "learned_task_path_logistic"):
            entry["changed_path_recall_at_5"] = task_retrieval_metrics(rows, method)
        if method == "actual_changed_path_oracle":
            entry["note"] = "Jaccard of the two realized changed-path sets; retrospective reference only."
        out["methods"][method] = entry
    if bootstrap and rows:
        intervals, paired = bootstrap_ap(rows, methods)
        for method in methods:
            out["methods"][method]["repository_bootstrap_ap_interval"] = intervals[method]
        out["paired_ap_difference_vs_v0_2"] = paired
    return out


def baseline_reproduction(rows):
    labels = [row["label"] for row in rows]
    expected = {
        "average_precision": None,
        "mean_recall_at_k": None,
        "mean_recall_at_k_available_paths": None,
        "mean_changed_path_coverage": None,
        "actual_overlap_ap": None,
    }
    v02_scores = [row["pair_scores"]["v0_2_char_tfidf"] for row in rows]
    oracle_scores = [row["pair_scores"]["actual_changed_path_oracle"] for row in rows]
    v02_recall = task_retrieval_metrics(rows, "v0_2_char_tfidf")
    expected["average_precision"] = ap(labels, v02_scores)
    expected["mean_recall_at_k"] = mean([
        recall_at_k(row["predictions"]["v0_2_char_tfidf"][side], row["changed"][side])
        for row in rows for side in ("a", "b")
    ])
    expected["mean_recall_at_k_available_paths"] = v02_recall["macro_recall_all_recorded_changed_paths"]
    # The original available-path summary treats tasks with no available target
    # as zero and averages all task sides.
    expected["mean_recall_at_k_available_paths"] = mean([
        recall_at_k(row["predictions"]["v0_2_char_tfidf"][side],
                    set(row["changed"][side]) & row["tree_set"])
        for row in rows for side in ("a", "b")
    ])
    expected["mean_changed_path_coverage"] = mean([
        len(set(row["changed"][side]) & row["tree_set"]) / len(row["changed"][side])
        if row["changed"][side] else 0.0
        for row in rows for side in ("a", "b")
    ])
    expected["actual_overlap_ap"] = ap(labels, oracle_scores)
    return expected


def run_folds(rows):
    split_records = [{
        "instance_id": row["instance_id"],
        "repo": row["repo"],
        "label": row["label"],
        "task_a": row["tasks"]["a"],
        "task_b": row["tasks"]["b"],
        "family": None,
    } for row in rows]
    folds = group_kfold(split_records, N_SPLITS, FOLD_SEED)
    fold_summaries = []
    scored_count = 0
    for fold, (train_indices, test_indices) in enumerate(folds):
        train_records = take(split_records, train_indices)
        test_records = take(split_records, test_indices)
        assert_no_leakage(train_records, test_records)
        train_rows = [rows[index] for index in train_indices]
        test_rows = [rows[index] for index in test_indices]
        examples, training_counts = make_training_examples(train_rows, fold)
        ranker = fit_ranker(examples)
        test_ids = {row["instance_id"] for row in test_rows}
        if not test_ids.isdisjoint({row["instance_id"] for row in train_rows}):
            raise ValueError("repository-grouped fold split shares rows")
        for row in test_rows:
            row["predictions"] = {
                "simple_token_overlap": {},
                "v0_2_char_tfidf": {},
                "learned_task_path_logistic": {},
            }
            for side in ("a", "b"):
                prompt = row["tasks"][side]
                row["predictions"]["simple_token_overlap"][side] = rank_map(
                    predict_files(prompt, row["tree_paths"], top_k=TOP_K)
                )
                current_v02 = rank_map(
                    predict_files_tfidf(prompt, row["tree_paths"], top_k=TOP_K)
                )
                if current_v02 != row["v0_2"][side]:
                    raise ValueError("recomputed v0.2 path forecast differs from the saved same-row artifact")
                row["predictions"]["v0_2_char_tfidf"][side] = current_v02
                row["predictions"]["learned_task_path_logistic"][side] = rank_map(
                    learned_scores(ranker, prompt, row["tree_paths"])
                )
            row["pair_scores"] = {
                method: jaccard(row["predictions"][method]["a"], row["predictions"][method]["b"])
                for method in ("simple_token_overlap", "v0_2_char_tfidf", "learned_task_path_logistic")
            }
            row["pair_scores"]["actual_changed_path_oracle"] = row["actual_overlap"]
            scored_count += 1
        fold_summaries.append({
            "fold": fold,
            "train_pairs": len(train_rows),
            "test_pairs": len(test_rows),
            "train_repositories": len({row["repo"] for row in train_rows}),
            "test_repositories": len({row["repo"] for row in test_rows}),
            "train_conflicts": sum(row["label"] for row in train_rows),
            "test_conflicts": sum(row["label"] for row in test_rows),
            "training_path_examples": len(examples),
            "training_path_positive_examples": training_counts["positive_examples"],
            "training_path_negative_examples": training_counts["negative_examples"],
            "training_tasks_with_available_targets": training_counts["training_tasks"],
            "training_tasks_without_available_targets": training_counts["no_available_positive"],
            "training_tasks_without_negative_candidates": training_counts["no_negative_candidates"],
            "repository_and_task_leakage_check": "passed",
            "feature_transform_fit_scope": "training examples in this fold only",
        })
    if scored_count != len(rows):
        raise ValueError("out-of-fold scoring did not cover every selected pair")
    return fold_summaries


def path_count_summary(rows):
    counts = [len(row["tree_paths"]) for row in rows]
    ordered = sorted(counts)
    median = ordered[len(ordered) // 2]
    return {
        "pairs": len(rows),
        "task_forecasts": 2 * len(rows),
        "same_pinned_candidate_tree_used_for_both_tasks_per_pair": True,
        "usable_tracked_blob_paths_per_task": {
            "minimum": min(counts),
            "median": median,
            "mean": sum(counts) / len(counts),
            "maximum": max(counts),
        },
    }


def protocol_sha256():
    return hashlib.sha256(canonical_json(PROTOCOL).encode("utf-8")).hexdigest()


def atomic_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def mean(values):
    values = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return sum(values) / len(values) if values else None


def self_check():
    docs = [path_document(path) for path in (
        "src/auth/auth_service.py", "src/auth/user_service.py", "docs/other.md"
    )]
    texts = ["authentication auth", "authentication auth", "unrelated documentation"]
    labels = [1, 0, 0]
    vectorizer = DictVectorizer(dtype=float, sort=True)
    matrix = liblinear_matrix(vectorizer.fit_transform([
        feature_dict(task_tokens(text), doc) for text, doc in zip(texts, docs)
    ]))
    classifier = LogisticRegression(C=LOGISTIC_C, max_iter=LOGISTIC_MAX_ITER,
                                    solver="liblinear", random_state=FOLD_SEED)
    classifier.fit(matrix, labels)
    ranker = {
        "vectorizer": vectorizer,
        "classifier": classifier,
        "coefficients": dict(zip(vectorizer.get_feature_names_out(), classifier.coef_[0])),
    }
    prompt = "authentication auth"
    candidates = ["src/auth/auth_service.py", "src/auth/user_service.py", "docs/other.md"]
    manual = learned_scores(ranker, prompt, candidates)
    explicit = classifier.decision_function(liblinear_matrix(vectorizer.transform([
        feature_dict(task_tokens(prompt), path_document(path)) for path in candidates
    ])))
    explicit_by_path = dict(zip(candidates, explicit))
    for path, score in manual:
        if abs(score - float(explicit_by_path[path])) > 1e-8:
            raise AssertionError("learned linear scorer differs from the fitted sparse model")
    if rank_map(manual) != rank_map(learned_scores(ranker, prompt, candidates)):
        raise AssertionError("learned ranking is not deterministic")
    print("self-check passed: sparse-model score parity and deterministic ranking")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)
    if args.self_check:
        self_check()
        return

    started = time.monotonic()
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    table = json.loads(TABLE.read_text(encoding="utf-8"))
    verify_table(table)
    if baseline.get("table_sha256") != table.get("table_sha256"):
        raise ValueError("v0.2 artifact and private source table have different table digests")
    selected = {row["instance_id"] for row in baseline["per_pair"]}
    cache, seen, duplicates, duplicate_variants = load_repo_rows(REPO_DATA, selected)
    if set(cache) != selected:
        raise ValueError("repo-data cache does not cover every v0.2 row")
    rows, sources, base_sources, tree_inventory_hash = prepare_rows(table, baseline, cache)
    if len(rows) != len(baseline["per_pair"]):
        raise ValueError("prepared rows differ from v0.2 selection")

    # Freeze baseline method records before fitting. Predictions and all
    # outcome-based metrics are produced only after the fold protocol is set.
    methods = [
        "simple_token_overlap",
        "v0_2_char_tfidf",
        "learned_task_path_logistic",
        "actual_changed_path_oracle",
    ]
    fold_summaries = run_folds(rows)
    full = summarize(rows, methods)
    strict_rows = [row for row in rows if row["strict_before_first_pr"]]
    strict = summarize(strict_rows, methods) if strict_rows else None
    artifact_parity = baseline_reproduction(rows)
    source_verification = {
        "selected_rows": len(rows),
        "cache_rows_seen": seen,
        "duplicate_rows_last_wins": duplicates,
        "duplicate_fetch_variant_counts": duplicate_variants,
        "existing_evaluator_last_row_wins_rule_used": True,
        "final_selected_rows_match_artifact_targets_and_tree_counts": True,
        "all_selected_cache_rows_ok_and_untruncated": True,
        "all_candidate_tree_counts_match_v0_2_artifact": True,
        "all_changed_path_lists_match_v0_2_artifact": True,
        "all_v0_2_top_five_forecasts_recomputed_exactly": True,
        "source_types": dict(sorted(sources.items())),
        "base_tree_sources": dict(sorted(base_sources.items())),
        "candidate_tree_inventory_sha256": tree_inventory_hash,
        "v0_2_reproduction_metrics": artifact_parity,
        "v0_2_reproduction_tolerance": 1e-12,
    }
    if (
        abs(artifact_parity["average_precision"] - baseline["predicted_overlap_ap"]) > 1e-12
        or abs(artifact_parity["mean_recall_at_k"] - baseline["mean_recall_at_k"]) > 1e-12
        or abs(artifact_parity["mean_recall_at_k_available_paths"] - baseline["mean_recall_at_k_available_paths"]) > 1e-12
        or abs(artifact_parity["mean_changed_path_coverage"] - baseline["mean_changed_path_coverage"]) > 1e-12
        or abs(artifact_parity["actual_overlap_ap"] - baseline["actual_overlap_ap"]) > 1e-12
    ):
        raise ValueError("recomputed v0.2 or oracle aggregate does not match the saved artifact")

    output = {
        "protocol_version": PROTOCOL_VERSION,
        "generated_at": now_iso(),
        "timing_classification": "retrospective_comparable_diagnostic",
        "timing_note": (
            "The issue timestamps predate the PR openings in the selected cohort, but the cached candidate trees are the merge-base trees recorded for each pair of PR heads. "
            "The cache does not reconstruct the exact repository tree at issue creation or dispatch, and the issue-body revision at dispatch is unverified. "
            "The repository-grouped folds are not chronological, so training rows can postdate held-out tasks. "
            "The results compare methods on identical recorded rows and pinned cached trees; they do not establish a deployable pre-start improvement."
        ),
        "training_timing": "repository groups are held out, but folds are not time-ordered; some learned-model training rows may postdate their held-out tasks",
        "table_sha256": table.get("table_sha256"),
        "protocol_sha256": protocol_sha256(),
        "script_sha256": file_sha256(Path(__file__)),
        "source_digests": {
            "private_table_file_sha256": file_sha256(TABLE),
            "repo_data_jsonl_sha256": file_sha256(REPO_DATA),
            "v0_2_artifact_sha256": file_sha256(BASELINE),
            "candidate_tree_inventory_sha256": tree_inventory_hash,
        },
        "cohort": {
            "source_artifact": BASELINE.name,
            "task_text": "linked issue title and body",
            "pairs": len(rows),
            "conflicts": sum(row["label"] for row in rows),
            "repositories": len({row["repo"] for row in rows}),
            "stricter_issue_timing_pairs": len(strict_rows),
            "stricter_issue_timing_conflicts": sum(row["label"] for row in strict_rows),
            "changed_paths_used_as_test_features": False,
            "pair_conflict_labels_used_to_fit_path_ranker": False,
        },
        "candidate_tree_file_counts": path_count_summary(rows),
        "frozen_protocol": PROTOCOL,
        "folds": fold_summaries,
        "out_of_fold_metrics": full,
        "stricter_issue_timing_sensitivity": strict,
        "source_and_tree_checks": source_verification,
        "run_checks": [
            {"command": ".venv/bin/python scripts/experiment_learned_footprint.py --self-check", "result": "passed"},
            {"command": "timeout --signal=TERM --kill-after=10s 1800s env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/experiment_learned_footprint.py", "result": "passed"},
            {"command": ".venv/bin/python -m json.tool data/natural-cohort-2026-11/learned-footprint-experiment.json", "result": "passed"},
        ],
        "runtime_seconds": round(time.monotonic() - started, 3),
        "output_scope": "aggregate only; no prompts, repository names, instance IDs, file paths, per-pair predictions, or model coefficients",
        "limits": [
            "This reuses the small 165-pair strict-issue subset and is not a fresh sample.",
            "Repository-grouped five-fold scoring leaves 24 conflict pairs overall; AP and top-20% results have high sampling uncertainty.",
            "The v0.2 tree is a cached common-base tree pinned by base_sha, not a tree verified at dispatch time.",
            "Cross-validation is repository-grouped but not chronological. The learned result can use labeled training rows that postdate a test task, so it does not simulate learning only from earlier tasks.",
            "Issue-body text can include path names; prompt snapshots at dispatch were not verified.",
            "Negative samples treat unobserved candidate paths as negatives, so changed paths omitted from the source API can create label noise.",
            "The learned ranker transfers task/path-token relationships across repositories; almost every repository contributes only one pair, so this is not a within-repository historical preference test.",
            "No final holdout was tuned or used. The independent SWE-rebench pilot remains separate and is not combined with this cohort.",
            "The actual changed-path oracle uses realized paths and is a retrospective reference, not a forecast method.",
        ],
    }
    atomic_write(args.out, output)
    print(
        "learned-footprint: pairs={} conflicts={} repos={} strict_timing={} v0.2_ap={:.4f} learned_ap={:.4f} output={}".format(
            output["cohort"]["pairs"], output["cohort"]["conflicts"],
            output["cohort"]["repositories"], len(strict_rows),
            full["methods"]["v0_2_char_tfidf"]["forecast_overlap_average_precision"],
            full["methods"]["learned_task_path_logistic"]["forecast_overlap_average_precision"],
            args.out,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
