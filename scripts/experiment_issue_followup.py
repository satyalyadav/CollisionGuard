#!/usr/bin/env python3
"""Frozen follow-up: compare the pre-start issue-text cosine with v0.2.

The script writes aggregate results only. It keeps the private task text,
repository identifiers, issue numbers, and pair IDs in memory.

First freeze the protocol, then execute it:
    .venv/bin/python scripts/experiment_issue_followup.py --freeze
    .venv/bin/python scripts/experiment_issue_followup.py --run
"""

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity

from collisionguard.features import pair_features
from collisionguard.model import EnsembleClassifier, raw_scores
from evaltools import splits
from evaltools.bootstrap import paired_difference
from run_natural_predictions import _canonical_fold_map
from build_natural_cohort import verify_table

PRIVATE = ROOT / "data/private/research/natural-cohort-2026-11"
TABLE = PRIVATE / "table.json"
REPO_DATA = PRIVATE / "repo-data.jsonl"
OUTPUT = ROOT / "data/natural-cohort-2026-11/issue-followup-experiment.json"
PROTOCOL_VERSION = "issue-followup-v1"
SPLITS = 5
SPLIT_SEED = 0
BOOTSTRAPS = 2000
BOOTSTRAP_SEED = 20261129
TEXT_VARIANTS = ("issue_title", "issue_title_body")
TOP_FRACTION = 0.20
GITHUB_SAMPLE_PAIRS = 30
GITHUB_BATCH = 10


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_table():
    table = json.loads(TABLE.read_text(encoding="utf-8"))
    verify_table(table)
    return table


def load_repo_cache():
    """Keep the last cached row for a pair, matching the prior cache reader."""
    rows = {}
    seen = duplicates = 0
    with REPO_DATA.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            data = json.loads(line)
            key = data.get("instance_id")
            if not key:
                continue
            seen += 1
            if key in rows:
                duplicates += 1
            rows[key] = data
    return rows, {"rows_seen": seen, "duplicate_ids_last_wins": duplicates}


def cached_tree_ok(pair, cache):
    if cache is None:
        return False
    paths = cache.get("tree_paths")
    return (
        cache.get("repo") == pair["repo"]
        and cache.get("label") == pair["label"]
        and isinstance(paths, list)
        and bool(paths)
        and not cache.get("tree_truncated", False)
    )


def text_for(pair, variant, side):
    title = (pair.get(f"issue_title_{side}") or "").strip()
    if variant == "issue_title":
        return title
    body = (pair.get(f"issue_body_{side}") or "").strip()
    return (title + "\n\n" + body).strip()


def valid_text_pair(pair, variant):
    a, b = text_for(pair, variant, "a"), text_for(pair, variant, "b")
    return bool(a and b and a.casefold() != b.casefold())


def early_issue(pair):
    values = (pair.get("issue_created_a"), pair.get("issue_created_b"),
              pair.get("created_a"), pair.get("created_b"))
    if any(not value for value in values):
        return False
    first_pr = min(values[2], values[3])
    return values[0] < first_pr and values[1] < first_pr


def eligible(table, cache_rows):
    rows = []
    counts = defaultdict(int)
    for pair in table["pairs"]:
        if pair.get("issue_source_a") != "body" or pair.get("issue_source_b") != "body":
            continue
        if not pair.get("issue_number_a") or not pair.get("issue_number_b"):
            continue
        if pair["issue_number_a"] == pair["issue_number_b"]:
            continue
        if not all(valid_text_pair(pair, variant) for variant in TEXT_VARIANTS):
            counts["excluded_text_variant"] += 1
            continue
        cache = cache_rows.get(pair["instance_id"])
        if not cached_tree_ok(pair, cache):
            counts["excluded_missing_or_incomplete_cache"] += 1
            continue
        row = {
            "pair": pair,
            "cache": cache,
            "repo": pair["repo"],
            "label": int(pair["label"] == "conflict"),
            "early_issue": early_issue(pair),
        }
        for variant in TEXT_VARIANTS:
            row[variant + "_a"] = text_for(pair, variant, "a")
            row[variant + "_b"] = text_for(pair, variant, "b")
        rows.append(row)
    return rows, dict(counts)


def title_training_rows(table, cache_rows):
    rows = []
    for pair in table["pairs"]:
        if not pair.get("title_a", "").strip() or not pair.get("title_b", "").strip():
            continue
        if pair["title_a"].strip().casefold() == pair["title_b"].strip().casefold():
            continue
        cache = cache_rows.get(pair["instance_id"])
        if not cached_tree_ok(pair, cache):
            continue
        rows.append({"pair": pair, "cache": cache, "repo": pair["repo"],
                     "label": int(pair["label"] == "conflict")})
    return rows


def make_fold_map(rows):
    records = [{
        "instance_id": row["pair"]["instance_id"],
        "repo": row["repo"],
        "label": row["label"],
        "task_a": row["issue_title_a"],
        "task_b": row["issue_title_b"],
        "family": None,
    } for row in rows]
    fold_map = {}
    for fold, (train, test) in enumerate(splits.group_kfold(records, SPLITS, SPLIT_SEED)):
        splits.assert_no_leakage(splits.take(records, train), splits.take(records, test))
        for index in test:
            fold_map[index] = fold
    if len(fold_map) != len(rows):
        raise ValueError("fold assignment does not cover every eligible row")
    return fold_map


def v02_features(row, task_a, task_b):
    pair = row["pair"]
    return pair_features(
        task_a, task_b, language=pair.get("language"),
        tree_files=len(row["cache"].get("tree_paths") or []),
        same_agent=pair.get("stratum") == "same",
        agent_a=pair.get("agent_a"), agent_b=pair.get("agent_b"))


def fit_v02_one_thread(rows):
    """Match v0.2's estimators while limiting the forest to one worker."""
    features = [v02_features(row, row["pair"]["title_a"], row["pair"]["title_b"])
                for row in rows]
    labels = [row["label"] for row in rows]
    vectorizer = DictVectorizer(sparse=False)
    matrix = vectorizer.fit_transform(features)
    logistic = LogisticRegression(class_weight="balanced", max_iter=5000, C=0.5)
    logistic.fit(matrix, labels)
    forest = ExtraTreesClassifier(
        n_estimators=800, min_samples_leaf=2, max_features="sqrt",
        class_weight="balanced", random_state=0, n_jobs=1)
    forest.fit(matrix, labels)
    return EnsembleClassifier(logistic, forest), vectorizer


def top_tail(labels, scores, fraction=TOP_FRACTION):
    count = max(1, math.ceil(len(labels) * fraction))
    order = sorted(range(len(labels)), key=lambda i: -scores[i])
    positives = sum(labels)
    expected_positives = 0.0
    remaining = count
    position = 0
    while remaining and position < len(order):
        boundary = scores[order[position]]
        end = position + 1
        while end < len(order) and scores[order[end]] == boundary:
            end += 1
        group = order[position:end]
        take = min(remaining, len(group))
        expected_positives += take * sum(labels[i] for i in group) / len(group)
        remaining -= take
        position = end
    return {"pairs": count, "precision": expected_positives / count,
            "recall": expected_positives / positives if positives else None}


def metric(labels, scores):
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "top_20_percent": top_tail(labels, scores),
    }


def issue_cosine(train_rows, test_rows, variant):
    docs = [text for row in train_rows
            for text in (row[variant + "_a"], row[variant + "_b"])]
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=1, sublinear_tf=True,
        strip_accents="unicode", lowercase=True, max_features=20000)
    vectorizer.fit(docs)
    left = vectorizer.transform([row[variant + "_a"] for row in test_rows])
    right = vectorizer.transform([row[variant + "_b"] for row in test_rows])
    return cosine_similarity(left, right, dense_output=True).diagonal().tolist()


def evaluate_scope(name, rows, title_rows, canonical_folds):
    labels = [row["label"] for row in rows]
    if len(set(labels)) != 2:
        raise ValueError(f"{name} cohort does not contain both labels")
    if len(rows) < SPLITS:
        raise ValueError(f"{name} cohort has fewer rows than folds")
    folds = {i: canonical_folds[rows[i]["pair"]["instance_id"]] for i in range(len(rows))}
    predictions = {variant + "_v02_pr_title_transfer": [None] * len(rows)
                   for variant in TEXT_VARIANTS}
    predictions["constant"] = [0.5] * len(rows)
    predictions.update({variant + "_tfidf_cosine": [None] * len(rows)
                        for variant in TEXT_VARIANTS})
    fit_seconds = 0.0
    score_seconds = defaultdict(float)
    fold_details = []
    for fold in range(SPLITS):
        test_idx = [i for i in range(len(rows)) if folds[i] == fold]
        if not test_idx:
            continue
        test_rows = [rows[i] for i in test_idx]
        eval_repos = {row["repo"] for row in test_rows}
        train_rows = [row for row in title_rows if row["repo"] not in eval_repos]
        y_train = [row["label"] for row in train_rows]
        if len(set(y_train)) != 2:
            raise ValueError(f"{name} fold {fold} PR-title training lacks both classes")
        start = time.perf_counter()
        model, vectorizer = fit_v02_one_thread(train_rows)
        fit_seconds += time.perf_counter() - start
        start = time.perf_counter()
        for variant in TEXT_VARIANTS:
            features = [v02_features(row, row[variant + "_a"], row[variant + "_b"])
                        for row in test_rows]
            values = raw_scores(model, vectorizer, features)
            score_seconds[variant + "_v02"] += time.perf_counter() - start
            start = time.perf_counter()
            for index, value in zip(test_idx, values):
                predictions[variant + "_v02_pr_title_transfer"][index] = value
        fold_details.append({
            "fold": fold, "test_pairs": len(test_rows),
            "test_repositories": len(eval_repos), "training_pairs": len(train_rows),
            "training_repositories": len({row["repo"] for row in train_rows}),
            "training_conflicts": sum(y_train),
            "evaluation_repositories_excluded": not bool(
                {row["repo"] for row in train_rows} & eval_repos),
        })

        cosine_train = [rows[i] for i in range(len(rows)) if folds[i] != fold]
        for variant in TEXT_VARIANTS:
            start = time.perf_counter()
            values = issue_cosine(cosine_train, test_rows, variant)
            score_seconds[variant + "_tfidf"] += time.perf_counter() - start
            for index, value in zip(test_idx, values):
                predictions[variant + "_tfidf_cosine"][index] = value
    if any(value is None for name, values in predictions.items() if name != "constant"
           for value in values):
        raise ValueError(f"{name} has missing out-of-fold scores")

    metrics = {key: metric(labels, values) for key, values in predictions.items()}
    paired = {}
    for variant in TEXT_VARIANTS:
        v02_name = variant + "_v02_pr_title_transfer"
        for model_name in ("constant", variant + "_tfidf_cosine"):
            paired[model_name] = paired_difference(
                labels, predictions[model_name], predictions[v02_name],
                [row["repo"] for row in rows], average_precision_score,
                BOOTSTRAPS, BOOTSTRAP_SEED)
            metrics[model_name]["paired_ap_difference_vs_v02"] = paired[model_name]
    return {
        "cohort": {"pairs": len(rows), "conflicts": sum(labels),
                   "repositories": len({row["repo"] for row in rows}),
                   "prevalence": sum(labels) / len(labels)},
        "models": metrics,
        "folds": fold_details,
        "compute_seconds": {
            "v02_fit_total": fit_seconds,
            "v02_score_total_both_text_variants": sum(
                score_seconds[variant + "_v02"] for variant in TEXT_VARIANTS),
            "tfidf_fit_and_score_by_variant": {
                variant: score_seconds[variant + "_tfidf"] for variant in TEXT_VARIANTS},
        },
    }


def parallact_smoke():
    features = json.loads((ROOT / "data/parallact-12/features.json").read_text())
    targets = json.loads((ROOT / "data/parallact-12/targets.json").read_text())
    by_id = {row["instance_id"]: row for row in targets}
    rows = []
    for row in features:
        target = by_id[row["instance_id"]]
        rows.append({"repo": row["repo"], "a": row["task_a"], "b": row["task_b"],
                     "label": int(target["label"] == "conflict")})
    scores = [None] * len(rows)
    for repo in sorted({row["repo"] for row in rows}):
        test = [i for i, row in enumerate(rows) if row["repo"] == repo]
        train = [row for row in rows if row["repo"] != repo]
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=1, sublinear_tf=True,
            strip_accents="unicode", lowercase=True, max_features=20000)
        vectorizer.fit([text for row in train for text in (row["a"], row["b"])])
        left = vectorizer.transform([rows[i]["a"] for i in test])
        right = vectorizer.transform([rows[i]["b"] for i in test])
        for i, value in zip(test, cosine_similarity(left, right).diagonal()):
            scores[i] = float(value)
    labels = [row["label"] for row in rows]
    return {"label": "tiny engineered cross-cohort smoke; not a fresh test",
            "pairs": len(rows), "conflicts": sum(labels),
            "repositories": len({row["repo"] for row in rows}),
            "folding": "leave-one-repository-out; TF-IDF fit excludes each evaluation repository",
            "model": metric(labels, scores)}


def github_edit_check(rows):
    """Check a deterministic 30-pair public sample; never emit issue text."""
    sample = sorted(rows, key=lambda row: hashlib.sha256(
        row["pair"]["instance_id"].encode()).digest())[:GITHUB_SAMPLE_PAIRS]
    issues = []
    for row in sample:
        pair = row["pair"]
        for side in ("a", "b"):
            issues.append({"repo": pair["repo"], "number": pair[f"issue_number_{side}"],
                           "created": pair.get(f"issue_created_{side}"),
                           "title": pair.get(f"issue_title_{side}") or "",
                           "body": pair.get(f"issue_body_{side}") or ""})
    counts = defaultdict(int)
    counts["sample_pairs"] = len(sample)
    try:
        subprocess.run(["gh", "--version"], check=True, capture_output=True, text=True,
                       timeout=10)
    except (OSError, subprocess.SubprocessError):
        return {"status": "blocked", "reason": "GitHub CLI unavailable", **counts}
    for offset in range(0, len(issues), GITHUB_BATCH):
        batch = issues[offset:offset + GITHUB_BATCH]
        aliases = []
        for index, item in enumerate(batch):
            owner, separator, name = item["repo"].partition("/")
            if not separator or not owner or not name or not str(item["number"]).isdigit():
                continue
            aliases.append(
                f'i{index}: repository(owner:{json.dumps(owner)},name:{json.dumps(name)}) '
                f'{{ isPrivate issue(number:{int(item["number"])}) '
                '{ createdAt lastEditedAt title body } }')
        if not aliases:
            counts["invalid_refs"] += len(batch)
            continue
        query = "query { " + " ".join(aliases) + " }"
        try:
            result = subprocess.run(
                ["gh", "api", "graphql", "-f", "query=" + query],
                check=False, capture_output=True, text=True, timeout=45)
            if result.returncode != 0:
                counts["query_failures"] += len(aliases)
                continue
            payload = json.loads(result.stdout)
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            counts["query_failures"] += len(aliases)
            continue
        if payload.get("errors"):
            counts["graphql_errors"] += len(aliases)
        data = payload.get("data") or {}
        for index, expected in enumerate(batch):
            item = data.get("i" + str(index))
            if item is None:
                counts["not_returned"] += 1
                continue
            if item.get("isPrivate") is True:
                counts["private_repositories_excluded"] += 1
                continue
            issue = item.get("issue")
            if issue is None:
                counts["public_repo_issue_unavailable"] += 1
                continue
            counts["public_issues_returned"] += 1
            if issue.get("createdAt") == expected["created"]:
                counts["created_at_matches"] += 1
            if issue.get("lastEditedAt") is None:
                counts["null_last_edited_at"] += 1
            else:
                counts["non_null_last_edited_at"] += 1
            if ((issue.get("title") or "") == expected["title"]
                    and (issue.get("body") or "") == expected["body"]):
                counts["cached_text_matches_current"] += 1
            else:
                counts["cached_text_differs_from_current"] += 1
    if counts["public_issues_returned"]:
        status = "completed_sample"
    elif counts["query_failures"] or counts["graphql_errors"]:
        status = "blocked_auth_or_graphql"
    else:
        status = "blocked_no_public_issue_coverage"
    return {"status": status,
            "method": "GitHub CLI GraphQL; public repositories only; fetched text compared in-process",
            "note": "Null lastEditedAt is no edit evidence; it does not prove the cache is historical.",
            **dict(counts)}


def freeze_protocol():
    table = load_table()
    cache_rows, cache_counts = load_repo_cache()
    rows, eligibility_counts = eligible(table, cache_rows)
    if not rows:
        raise ValueError("frozen eligibility selected no rows")
    fold_map = make_fold_map(rows)
    strict = [row for row in rows if row["early_issue"]]
    protocol = {
        "version": PROTOCOL_VERSION,
        "frozen_at": now_iso(),
        "dataset": {
            "table_sha256": table["table_sha256"],
            "cache_rows_seen": cache_counts["rows_seen"],
            "cache_duplicate_ids_last_wins": cache_counts["duplicate_ids_last_wins"],
        },
        "cohort_selection": {
            "main": "both issue links from PR body; distinct issue numbers; both issue title-only and title+body variants nonempty and distinct; exact pair/repo/label cache match with nonempty complete tree_paths",
            "strict_sensitivity": "main cohort rows where both linked issue created_at values precede the earlier PR created_at",
            "same_rows_for_all_model_comparisons": True,
            "main_pairs": len(rows),
            "main_conflicts": sum(row["label"] for row in rows),
            "strict_pairs": len(strict),
            "strict_conflicts": sum(row["label"] for row in strict),
            "eligibility_exclusions": eligibility_counts,
        },
        "training_and_scoring": {
            "model": "CollisionGuard v0.2 equal average of class-balanced logistic regression and 800-tree ExtraTrees; same features and hyperparameters; one forest worker for this run",
            "training_rows": "cached natural cohort rows with distinct nonempty PR titles and complete matching repo cache; exclude every repository in the evaluation fold",
            "text_variants": {
                "issue_title": "linked issue title only",
                "issue_title_body": "linked issue title, blank line, linked issue body",
            },
            "folds": SPLITS,
            "fold_seed": SPLIT_SEED,
            "fold_group": "repository; canonical natural cohort grouping",
            "baseline": "constant 0.5 and prior issue word TF-IDF cosine, vectorizer fitted on training-fold rows only; 1-2 word ngrams, sublinear_tf, unicode accent stripping, lowercase, max_features 20000",
            "metrics": ["average precision", "ROC AUC", "tie-aware precision and recall at top 20 percent", "paired AP difference with 95 percent repository bootstrap interval vs v0.2"],
            "bootstrap": {"unit": "repository", "resamples": BOOTSTRAPS,
                          "seed": BOOTSTRAP_SEED},
            "compute_time": "separate v0.2 fitting, v0.2 scoring, and per-variant TF-IDF fit+score wall time",
        },
        "limits": [
            "This is a reanalysis of cached natural-cohort rows, not a fresh test.",
            "Issue creation time does not prove the cached issue text was unchanged before coding.",
            "The public ParallACT diagnostic, if run, is a tiny engineered cross-cohort smoke only.",
            "No production artifact is loaded, changed, or shipped.",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({"protocol": protocol}, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    print(f"froze {len(rows)} main and {len(strict)} strict rows; no scores computed")


def run_protocol(skip_github=False):
    frozen = json.loads(OUTPUT.read_text(encoding="utf-8"))
    protocol = frozen.get("protocol")
    if not protocol or protocol.get("version") != PROTOCOL_VERSION:
        raise ValueError("freeze the protocol before running")
    table = load_table()
    if table["table_sha256"] != protocol["dataset"]["table_sha256"]:
        raise ValueError("natural cohort changed since protocol freeze")
    cache_rows, cache_counts = load_repo_cache()
    rows, eligibility_counts = eligible(table, cache_rows)
    if len(rows) != protocol["cohort_selection"]["main_pairs"]:
        raise ValueError("eligible row count changed since protocol freeze")
    canonical = _canonical_fold_map(table)
    strict_rows = [row for row in rows if row["early_issue"]]
    result = {
        "protocol": protocol,
        "generated_at": now_iso(),
        "reanalysis": True,
        "cohorts": {
            "main": evaluate_scope("main", rows, title_training_rows(table, cache_rows), canonical),
            "strict_timing_sensitivity": evaluate_scope(
                "strict", strict_rows, title_training_rows(table, cache_rows), canonical),
        },
        "github_edit_provenance": ({"status": "not_run"} if skip_github
                                    else github_edit_check(rows)),
        "parallact_cross_cohort_smoke": parallact_smoke(),
        "run_limits": {
            "uses_private_input": True,
            "output_contains_aggregate_metrics_only": True,
            "production_artifact_used_or_modified": False,
            "fresh_sample": False,
            "cache_rows_seen": cache_counts["rows_seen"],
            "cache_duplicate_ids_last_wins": cache_counts["duplicate_ids_last_wins"],
            "eligibility_exclusions_recomputed": eligibility_counts,
        },
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    for scope, data in result["cohorts"].items():
        print(scope, data["cohort"])
        for model_name, values in data["models"].items():
            top = values["top_20_percent"]
            print(f"  {model_name}: AP={values['average_precision']:.4f} "
                  f"AUC={values['roc_auc']:.4f} P20={top['precision']:.4f} "
                  f"R20={top['recall']:.4f}")
    print("GitHub provenance:", result["github_edit_provenance"])
    print("ParallACT smoke:", result["parallact_cross_cohort_smoke"])
    print(f"wrote aggregate artifact {OUTPUT.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--run", action="store_true")
    parser.add_argument("--skip-github", action="store_true")
    args = parser.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if args.freeze:
            freeze_protocol()
        else:
            run_protocol(skip_github=args.skip_github)


if __name__ == "__main__":
    main()
