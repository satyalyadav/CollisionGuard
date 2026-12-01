#!/usr/bin/env python3
"""Run one fixed issue-title cosine check on the development split only.

The timestamp filter is a retrospective proxy: both linked issues must have
been created before the earlier PR was created. The source has no task-dispatch
timestamps or issue-title history at dispatch. Output contains aggregate counts
and metrics only.
"""

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DEFAULT_TABLE = ROOT / "data/private/research/natural-cohort-2026-11/table.json"
DEFAULT_SPLIT = ROOT / "data/natural-cohort-2026-11/sealed-split.json"
FOLDS = 5
FOLD_SEED = 0
BOOTSTRAPS = 1000
BOOTSTRAP_SEED = 20261201


def _parse_timestamp(value):
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def _timestamp_proxy(pair):
    issue_a = _parse_timestamp(pair.get("issue_created_a"))
    issue_b = _parse_timestamp(pair.get("issue_created_b"))
    pr_a = _parse_timestamp(pair.get("created_a"))
    pr_b = _parse_timestamp(pair.get("created_b"))
    if any(value is None for value in (issue_a, issue_b, pr_a, pr_b)):
        return False
    first_pr = min(pr_a, pr_b)
    return issue_a < first_pr and issue_b < first_pr


def eligible_development_rows(table, dev_ids):
    """Return distinct body-linked issue titles created before the earlier PR."""
    counts = Counter()
    eligible = []
    development = [pair for pair in table["pairs"]
                   if str(pair.get("instance_id")) in dev_ids]
    for pair in development:
        if (pair.get("issue_source_a") != "body"
                or pair.get("issue_source_b") != "body"
                or not pair.get("issue_number_a")
                or not pair.get("issue_number_b")
                or pair.get("issue_number_a") == pair.get("issue_number_b")):
            counts["not_two_distinct_body_links"] += 1
            continue

        title_a = (pair.get("issue_title_a") or "").strip()
        title_b = (pair.get("issue_title_b") or "").strip()
        if not title_a or not title_b or title_a.casefold() == title_b.casefold():
            counts["missing_or_identical_issue_titles"] += 1
            continue

        if not _timestamp_proxy(pair):
            counts["not_created_before_earlier_pr"] += 1
            continue

        eligible.append({
            "instance_id": str(pair["instance_id"]),
            "repo": str(pair["repo"]).casefold(),
            "label": int(pair["label"] == "conflict"),
            "title_a": title_a,
            "title_b": title_b,
        })
    return development, eligible, dict(sorted(counts.items()))


def score_fold(train_rows, test_rows):
    """Fit unigram IDF on both titles from training pairs, then score test pairs."""
    vectorizer = TfidfVectorizer(lowercase=True, analyzer="word", ngram_range=(1, 1))
    train_titles = [title for row in train_rows for title in (row["title_a"], row["title_b"])]
    vectorizer.fit(train_titles)
    test_titles = [title for row in test_rows for title in (row["title_a"], row["title_b"])]
    vectors = vectorizer.transform(test_titles)
    scores = [float(vectors[2 * i].multiply(vectors[2 * i + 1]).sum())
              for i in range(len(test_rows))]
    return vectorizer, scores


def score_oof(rows, folds):
    scores = [None] * len(rows)
    for train_indices, test_indices in folds:
        train_rows = [rows[i] for i in train_indices]
        test_rows = [rows[i] for i in test_indices]
        _, fold_scores = score_fold(train_rows, test_rows)
        for index, score in zip(test_indices, fold_scores):
            scores[index] = score
    if any(score is None for score in scores):
        raise ValueError("the grouped folds did not score every development row")
    return scores


def evaluate(table_path, split_path):
    from evaltools import metrics
    from evaltools import splits
    from evaltools.bootstrap import cluster_bootstrap, paired_difference
    from evaltools.schema import normalize_records

    table = json.loads(Path(table_path).read_text(encoding="utf-8"))
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    dev_ids = set(split.get("dev_ids", []))
    test_ids = set(split.get("test_ids", []))
    if not dev_ids or not test_ids or dev_ids & test_ids:
        raise ValueError("the split does not contain disjoint development and test IDs")
    table_ids = [str(pair.get("instance_id")) for pair in table.get("pairs", [])]
    if len(table_ids) != len(set(table_ids)) or set(table_ids) != dev_ids | test_ids:
        raise ValueError("the table IDs do not match the frozen split")

    development, rows, exclusions = eligible_development_rows(table, dev_ids)
    repo_count = len({row["repo"] for row in rows})
    labels = [row["label"] for row in rows]
    result = {
        "protocol": "dev-issue-title-cosine-v1",
        "scope": "development split only; retrospective issue-created-before-earlier-PR proxy",
        "evidence": {
            "body_link_association_recorded": True,
            "issue_creation_before_earlier_pr_recorded": True,
            "task_dispatch_timestamp_recorded": False,
            "issue_title_version_at_dispatch_attested": False,
            "stacking_or_branch_lineage_recorded": False,
            "known_stacked_pairs_excluded": 0,
            "limitations": [
                "Issue creation before the earlier PR does not establish issue creation before task dispatch.",
                "Stored issue titles are not versioned at dispatch; later title edits are unknown.",
                "The pair table does not record stacked-pair or branch-lineage status.",
                "The cohort is retrospective and overlaps earlier experiments.",
            ],
        },
        "feasibility": {
            "development_pairs_in_split": len(development),
            "eligible_pairs": len(rows),
            "eligible_conflicts": sum(labels),
            "eligible_clean_pairs": len(labels) - sum(labels),
            "eligible_repositories": repo_count,
            "exclusions": exclusions,
        },
        "candidate": {
            "method": "lowercase word unigram TF-IDF cosine of linked issue titles",
            "idf_fit": "both titles from training-fold pairs only",
            "folds": FOLDS,
            "fold_seed": FOLD_SEED,
            "bootstrap": {
                "unit": "connected repository/task groups from evaltools.splits",
                "resamples": BOOTSTRAPS,
                "seed": BOOTSTRAP_SEED,
                "confidence": 0.95,
            },
            "status": "not_run",
        },
    }
    if set(labels) != {0, 1}:
        result["candidate"]["status"] = "insufficient_class_support"
        return result

    source_rows = [{
        "instance_id": row["instance_id"], "repo": row["repo"], "label": row["label"],
        "task_a": row["title_a"], "task_b": row["title_b"],
    } for row in rows]
    records = normalize_records(source_rows)
    try:
        groups = splits.assign_groups(records)
        group_count = len(set(groups))
        if group_count < FOLDS:
            result["candidate"]["status"] = "insufficient_group_support"
            result["feasibility"]["connected_groups"] = group_count
            return result
        folds = splits.group_kfold(records, FOLDS, seed=FOLD_SEED)
        for train_indices, test_indices in folds:
            splits.assert_no_leakage(splits.take(records, train_indices),
                                     splits.take(records, test_indices))
            if {labels[i] for i in train_indices} != {0, 1}:
                result["candidate"]["status"] = "insufficient_training_class_support"
                result["feasibility"]["connected_groups"] = group_count
                return result
    except splits.SplitError:
        result["candidate"]["status"] = "insufficient_group_support"
        return result

    positive_groups = len({groups[i] for i, label in enumerate(labels) if label == 1})
    negative_groups = len({groups[i] for i, label in enumerate(labels) if label == 0})
    result["feasibility"].update({
        "connected_groups": group_count,
        "conflict_groups": positive_groups,
        "clean_groups": negative_groups,
    })
    if positive_groups < 2 or negative_groups < 2:
        result["candidate"]["status"] = "insufficient_class_group_support"
        return result

    scores = score_oof(rows, folds)
    constant = [metrics.prevalence(labels)] * len(labels)
    candidate_ci = cluster_bootstrap(
        labels, scores, groups, metrics.average_precision,
        n_boot=BOOTSTRAPS, seed=BOOTSTRAP_SEED)
    delta = paired_difference(
        labels, scores, constant, groups, metrics.average_precision,
        n_boot=BOOTSTRAPS, seed=BOOTSTRAP_SEED)
    result["candidate"].update({
        "status": "completed",
        "average_precision": candidate_ci,
        "constant_baseline_average_precision": metrics.average_precision(labels, constant),
        "ap_difference_vs_constant": delta,
    })
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True,
                        help="absolute path to the private natural-cohort table")
    parser.add_argument("--split", type=Path, required=True,
                        help="absolute path to the frozen split manifest")
    parser.add_argument("--output", type=Path, required=True,
                        help="aggregate-only JSON output path outside the repository")
    args = parser.parse_args(argv)

    result = evaluate(args.table, args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
