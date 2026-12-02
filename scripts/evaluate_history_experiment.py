"""Evaluate anchored repository history as a fixed add-on to v0.2.

The evaluator joins a history collector checkpoint to the 652-row product
cohort and keeps only complete cases: a matching pair fingerprint, a valid
first-parent anchor, and every fixed numeric history feature. Both models see
the same rows and the same canonical repository-grouped folds.

The comparison is deliberately small and fixed:

- no-history: v0.2-style title, language, tree-size, agent-pair features and
  the same class-balanced logistic plus 800-tree ExtraTrees ensemble.
- plus-history: the same model with eight numeric pre-cut history features
  appended. Raw path lists, changed paths, labels, titles and repository names
  are never history features.

The output is aggregate only. It contains no pair IDs, repository names, task
text, paths, or per-pair scores.

    .venv/bin/python scripts/evaluate_history_experiment.py \
        --history /tmp/opencode/history-pilot-25.out.json \
        --out /tmp/opencode/history-experiment-smoke.json
"""

import argparse
import hashlib
import json
import math
import os
import sys
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_natural_cohort import verify_table
from collisionguard.features import pair_features
from collisionguard.model import EnsembleClassifier, raw_scores
from evaltools import splits
from evaltools.bootstrap import cluster_bootstrap, paired_difference
from evaltools.metrics import average_precision
from run_natural_predictions import _canonical_fold_map
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sol_history_pilot import (
    COLLECTOR_SCHEMA, CUT_BASIS, _iso, _timestamp, pair_key)

PRIVATE = ROOT / "data/private/research/natural-cohort-2026-11"
TABLE = PRIVATE / "table.json"
PRODUCT = ROOT / "data/natural-cohort-2026-11/file-predictor.json"

PROTOCOL_VERSION = "history-experiment-1"
N_FOLDS = 5
N_TREES = 800
BOOTSTRAPS = 1000
BOOTSTRAP_SEED = 20261129
OPERATING_POINTS = (0.10, 0.20)
HISTORY_FEATURE_SPECS = (
    ("hist_log_commits_total", "commits_total_before", "log1p"),
    ("hist_log_commits_90d", "commits_90d", "log1p"),
    ("hist_log_authors_90d", "authors_90d", "log1p"),
    ("hist_author_entropy_90d", "author_entropy_90d", "identity"),
    ("hist_log_paths_90d", "paths_90d", "log1p"),
    ("hist_top_path_share_90d", "top_path_share_90d", "identity"),
    ("hist_log_merge_commits_90d", "merge_commits_90d", "log1p"),
    ("hist_log_repo_age_days", "repo_age_days", "log1p"),
)
REJECTION_KEYS = (
    "missing_instance_id",
    "schema_mismatch",
    "not_in_table",
    "not_in_product",
    "fingerprint_mismatch",
    "join_mismatch",
    "cut_mismatch",
    "collection_error",
    "no_anchor",
    "invalid_history_features",
)


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _number(record, key):
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} is not numeric")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{key} is not finite")
    return value


def history_features(record):
    """Return the fixed numeric history features for one collector record.

    The function reads only scalar counts and rates. It never reads top_paths,
    repository names, labels, task text, or changed files.
    """
    features = {}
    for name, key, transform in HISTORY_FEATURE_SPECS:
        value = _number(record, key)
        if value < 0:
            raise ValueError(f"{key} is negative")
        if name == "hist_top_path_share_90d" and value > 1:
            raise ValueError(f"{key} is above one")
        if transform == "log1p":
            value = math.log1p(value)
        features[name] = value
    return features


def load_table(path=TABLE):
    table = _load_json(path)
    if not isinstance(table.get("pairs"), list) or not table.get("table_sha256"):
        raise ValueError("private table has an invalid structure")
    verify_table(table)
    return table


def load_product(path=PRODUCT, table=None):
    product = _load_json(path)
    if table is not None and product.get("table_sha256") != table["table_sha256"]:
        raise ValueError("product rows belong to a different private table")
    rows = product.get("per_pair")
    if not isinstance(rows, list):
        raise ValueError("product file has no per_pair list")
    by_id = {}
    for row in rows:
        instance_id = row.get("instance_id")
        if not instance_id:
            raise ValueError("product row has no instance_id")
        if instance_id in by_id:
            raise ValueError("product file has duplicate instance IDs")
        by_id[instance_id] = row
    return by_id


def _expected_cut(pair):
    return _iso(min(_timestamp(pair["created_a"]), _timestamp(pair["created_b"])))


def validate_history(records, table, product):
    """Join records by ID and fingerprint, rejecting bad or duplicate rows.

    A record is used only when its instance ID is unique, the collector schema
    and cut basis are current, the pair fingerprint recomputes from the private
    table, the product row agrees on repository, label and tree size, the cut
    matches the earlier PR creation time, the clone succeeded, the anchor is
    present, and all numeric features are valid.
    """
    counts = Counter()
    id_counts = Counter(record.get("instance_id") for record in records
                        if record.get("instance_id"))
    duplicate_ids = {key for key, count in id_counts.items() if count > 1}
    counts["duplicate_pair_ids"] = len(duplicate_ids)

    pairs = {pair["instance_id"]: pair for pair in table["pairs"]}
    usable = []
    for record in records:
        instance_id = record.get("instance_id")
        if not instance_id:
            counts["missing_instance_id"] += 1
            continue
        if instance_id in duplicate_ids:
            counts["duplicate_records_rejected"] += 1
            continue
        if (record.get("collector_schema") != COLLECTOR_SCHEMA
                or record.get("cut_basis") != CUT_BASIS):
            counts["schema_mismatch"] += 1
            continue
        pair = pairs.get(instance_id)
        if pair is None:
            counts["not_in_table"] += 1
            continue
        product_row = product.get(instance_id)
        if product_row is None:
            counts["not_in_product"] += 1
            continue
        if (product_row.get("repo") != pair["repo"]
                or product_row.get("label") != pair["label"]):
            raise ValueError("product row disagrees with the private table")
        expected_key = pair_key({**pair, "tree_files": record.get("tree_files")})
        if record.get("pair_key") != expected_key:
            counts["fingerprint_mismatch"] += 1
            continue
        if (record.get("repo") != pair["repo"]
                or record.get("label") != pair["label"]
                or record.get("language") != pair.get("language")
                or record.get("tree_files") != product_row.get("tree_files")):
            counts["join_mismatch"] += 1
            continue
        if record.get("cut") != _expected_cut(pair):
            counts["cut_mismatch"] += 1
            continue
        if record.get("error") or not record.get("clone_ok"):
            counts["collection_error"] += 1
            continue
        anchor = record.get("anchor")
        commit = anchor.get("commit") if isinstance(anchor, dict) else None
        if (not record.get("history_available")
                or not isinstance(commit, str) or len(commit) < 7):
            counts["no_anchor"] += 1
            continue
        try:
            features = history_features(record)
        except ValueError:
            counts["invalid_history_features"] += 1
            continue
        usable.append({
            "instance_id": instance_id,
            "repo": pair["repo"],
            "label": int(pair["label"] == "conflict"),
            "pair": pair,
            "product": product_row,
            "history": features,
            "record": record,
        })

    usable.sort(key=lambda row: row["instance_id"])
    rejected = {key: counts[key] for key in REJECTION_KEYS if counts[key]}
    accounted = (len(usable) + counts["duplicate_records_rejected"]
                 + sum(rejected.values()))
    if accounted != len(records):
        raise ValueError("history attrition does not account for every record")
    if len(usable) == 0:
        raise ValueError("no complete-case history rows")

    labels = [row["label"] for row in usable]
    attrition = {
        "table_pairs": len(table["pairs"]),
        "product_pairs": len(product),
        "history_records": len(records),
        "duplicate_pair_ids": counts["duplicate_pair_ids"],
        "duplicate_records_rejected": counts["duplicate_records_rejected"],
        "rejected": rejected,
        "usable_pairs": len(usable),
        "usable_conflicts": sum(labels),
        "usable_repositories": len({row["repo"] for row in usable}),
        "usable_prevalence": sum(labels) / len(labels),
        "product_without_usable_history": len(product) - len(usable),
        "coverage_of_product": len(usable) / len(product) if product else 0.0,
    }
    return usable, attrition


def _split_records(rows):
    return [{
        "instance_id": row["instance_id"],
        "repo": row["repo"],
        "label": row["label"],
        "task_a": row["instance_id"] + "-a",
        "task_b": row["instance_id"] + "-b",
        "family": None,
    } for row in rows]


def _make_folds(rows, table):
    fold_map = _canonical_fold_map(table)
    missing = [row["instance_id"] for row in rows
               if row["instance_id"] not in fold_map]
    if missing:
        raise ValueError("complete-case rows lack a canonical fold")
    records = _split_records(rows)
    folds = []
    details = []
    for fold in range(N_FOLDS):
        test = [index for index, row in enumerate(rows)
                if fold_map[row["instance_id"]] == fold]
        train = [index for index, row in enumerate(rows)
                 if fold_map[row["instance_id"]] != fold]
        if not test:
            continue
        if not train:
            raise ValueError(f"fold {fold} has no training rows")
        train_records = splits.take(records, train)
        test_records = splits.take(records, test)
        splits.assert_no_leakage(train_records, test_records)
        if len({record["label"] for record in train_records}) < 2:
            raise ValueError(f"fold {fold} training rows lack both classes")
        folds.append((train, test))
        details.append({
            "fold": fold,
            "training_pairs": len(train),
            "test_pairs": len(test),
            "training_repositories": len({records[i]["repo"] for i in train}),
            "test_repositories": len({records[i]["repo"] for i in test}),
            "training_conflicts": sum(records[i]["label"] for i in train),
            "test_conflicts": sum(records[i]["label"] for i in test),
            "repositories_disjoint": not (
                {records[i]["repo"] for i in train}
                & {records[i]["repo"] for i in test}),
        })
    if len(folds) < 2:
        raise ValueError("fewer than two non-empty canonical folds")
    return folds, details


def _base_features(row):
    pair = row["pair"]
    product = row["product"]
    return pair_features(
        pair["title_a"], pair["title_b"],
        language=pair.get("language"),
        tree_files=product.get("tree_files") or 0,
        same_agent=pair.get("stratum") == "same",
        agent_a=pair.get("agent_a"),
        agent_b=pair.get("agent_b"),
    )


def _plus_features(row):
    features = _base_features(row)
    features.update(row["history"])
    return features


def _fit_model(features, labels):
    vectorizer = DictVectorizer(sparse=False)
    matrix = vectorizer.fit_transform(features)
    logistic = LogisticRegression(
        class_weight="balanced", max_iter=5000, C=0.5)
    logistic.fit(matrix, labels)
    forest = ExtraTreesClassifier(
        n_estimators=N_TREES,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=0,
        n_jobs=1,
    )
    forest.fit(matrix, labels)
    return EnsembleClassifier(logistic, forest), vectorizer


def _out_of_fold(rows, folds, feature_fn):
    scores = [None] * len(rows)
    for train, test in folds:
        model, vectorizer = _fit_model(
            [feature_fn(rows[index]) for index in train],
            [rows[index]["label"] for index in train])
        batch = raw_scores(
            model, vectorizer, [feature_fn(rows[index]) for index in test])
        for index, value in zip(test, batch):
            scores[index] = float(value)
    if any(value is None or not math.isfinite(value) for value in scores):
        raise ValueError("out-of-fold scoring left a row without a score")
    return scores


def _top_tail(labels, scores, fraction):
    """Tie-aware precision and recall at a fixed top-fraction budget."""
    count = max(1, math.ceil(len(labels) * fraction))
    order = sorted(range(len(labels)), key=lambda index: -scores[index])
    positives = sum(labels)
    expected = 0.0
    remaining = count
    position = 0
    threshold = scores[order[0]]
    while remaining and position < len(order):
        threshold = scores[order[position]]
        end = position + 1
        while end < len(order) and scores[order[end]] == threshold:
            end += 1
        group = order[position:end]
        take = min(remaining, len(group))
        expected += take * sum(labels[index] for index in group) / len(group)
        remaining -= take
        position = end
    return {
        "pairs": count,
        "score_threshold": threshold,
        "precision": expected / count,
        "recall": expected / positives if positives else None,
        "tie_adjusted": True,
    }


def _metric_block(labels, scores, repos, n_boot, seed):
    return {
        "average_precision": average_precision(labels, scores),
        "average_precision_interval": cluster_bootstrap(
            labels, scores, repos, average_precision, n_boot, seed),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "operating_points": {
            f"top_{int(fraction * 100)}_percent":
                _top_tail(labels, scores, fraction)
            for fraction in OPERATING_POINTS
        },
    }


def evaluate(rows, table, n_boot=BOOTSTRAPS, seed=BOOTSTRAP_SEED):
    """Compare the two fixed models on identical complete-case rows."""
    labels = [row["label"] for row in rows]
    if len(set(labels)) < 2:
        raise ValueError("complete cases lack both outcome classes")
    repos = [row["repo"] for row in rows]
    folds, fold_details = _make_folds(rows, table)
    no_history = _out_of_fold(rows, folds, _base_features)
    plus_history = _out_of_fold(rows, folds, _plus_features)
    paired = paired_difference(
        labels, plus_history, no_history, repos, average_precision,
        n_boot, seed)
    paired["direction"] = "plus_history minus no_history"
    paired["share_plus_better"] = paired.pop("share_a_better")
    return {
        "cohort": {
            "pairs": len(rows),
            "conflicts": sum(labels),
            "repositories": len(set(repos)),
            "prevalence": sum(labels) / len(labels),
            "folds_used": len(folds),
        },
        "models": {
            "v02_no_history": _metric_block(labels, no_history, repos,
                                            n_boot, seed),
            "v02_plus_history": _metric_block(labels, plus_history, repos,
                                              n_boot, seed),
        },
        "paired_ap_change": paired,
        "folds": fold_details,
    }, folds


def _atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def build_summary(rows, table, attrition, result, history_path, product_path,
                  n_boot, seed):
    return {
        "protocol_version": PROTOCOL_VERSION,
        "generated_at": now_iso(),
        "script_sha256": _sha256(Path(__file__)),
        "inputs": {
            "table_sha256": table["table_sha256"],
            "history_file": Path(history_path).name,
            "product_file": Path(product_path).name,
            "history_records": attrition["history_records"],
        },
        "protocol": {
            "collector_schema": COLLECTOR_SCHEMA,
            "cut_basis": CUT_BASIS,
            "complete_case": ("unique pair ID, current collector schema, "
                              "matching pair fingerprint and product row, "
                              "valid cut, successful clone, first-parent "
                              "anchor, and all fixed history features"),
            "history_features": [
                {"name": name, "source": key,
                 "transform": "log1p" if transform == "log1p" else "identity"}
                for name, key, transform in HISTORY_FEATURE_SPECS
            ],
            "forbidden_inputs": [
                "labels as features", "raw path lists", "changed paths",
                "task titles or bodies as history features",
                "repository names as features",
            ],
            "models": {
                "v02_no_history": (f"v0.2-style title, language, tree size and "
                                   f"agent-pair features with the class-balanced "
                                   f"logistic plus {N_TREES}-tree ExtraTrees "
                                   f"ensemble"),
                "v02_plus_history": ("the same features and estimators with "
                                     "the eight fixed history features appended"),
            },
            "folds": {
                "scheme": "canonical repository-grouped 5-fold",
                "count": N_FOLDS,
                "seed": 0,
                "same_rows_and_folds_for_both_models": True,
            },
            "operating_points": list(OPERATING_POINTS),
            "bootstrap": {
                "unit": "repository",
                "resamples": n_boot,
                "seed": seed,
                "paired": True,
            },
        },
        "attrition": attrition,
        "cohort": result["cohort"],
        "models": result["models"],
        "paired_ap_change": result["paired_ap_change"],
        "folds": result["folds"],
        "limits": [
            "The cut is the earlier PR creation time, a retrospective proxy "
            "for dispatch, not the task-ready timestamp.",
            "History is read from the current default branch. Force pushes, "
            "deleted branches, rewritten commits, or a changed default branch "
            "can alter or remove pre-cut history.",
            "The first-parent anchor excludes branches merged after the cut, "
            "which is the intended correction. It cannot recover history that "
            "is no longer reachable from the current clone.",
            "A blobless, single-branch clone at run time is not an archived "
            "snapshot of the repository at the cut.",
            "The local 25-pair pilot is a pipeline smoke, not evidence that "
            "history improves ranking.",
            "The paired interval resamples repositories and assumes the "
            "complete-case rows represent the comparison population.",
        ],
    }


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--product", type=Path, default=PRODUCT)
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAPS)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    table = load_table(args.table)
    product = load_product(args.product, table)
    history = _load_json(args.history)
    records = history.get("records")
    if not isinstance(records, list):
        raise SystemExit("history file has no records list")
    rows, attrition = validate_history(records, table, product)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result, _folds = evaluate(rows, table, args.bootstrap, args.seed)
    summary = build_summary(rows, table, attrition, result, args.history,
                            args.product, args.bootstrap, args.seed)
    _atomic_json(args.out, summary)

    no_history = summary["models"]["v02_no_history"]
    plus_history = summary["models"]["v02_plus_history"]
    paired = summary["paired_ap_change"]
    print(f"complete cases {attrition['usable_pairs']} of "
          f"{attrition['product_pairs']} product rows "
          f"({attrition['usable_conflicts']} conflicts, "
          f"{attrition['usable_repositories']} repositories)")
    print(f"no history: AP {no_history['average_precision']:.3f} "
          f"AUC {no_history['roc_auc']:.3f}")
    print(f"plus history: AP {plus_history['average_precision']:.3f} "
          f"AUC {plus_history['roc_auc']:.3f}")
    print(f"paired AP change {paired['point']:+.3f} "
          f"[{paired['low']:+.3f}, {paired['high']:+.3f}] "
          f"over {paired['n_clusters']} repositories")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
