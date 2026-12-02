#!/usr/bin/env python3
"""Run a frozen task-text interaction experiment for CollisionGuard.

The experiment keeps task text and pair-level predictions in memory. It writes
aggregate metrics only. Freeze the protocol before scoring:

    .venv/bin/python scripts/experiment_task_interactions.py --freeze
    timeout -k 5s 180s prlimit --as=1536M -- .venv/bin/python \\
        scripts/experiment_task_interactions.py --run

The historical PR-title scope is retrospective. The linked-issue scopes are
closer to dispatch time, but the source does not preserve issue-body revisions.
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import sklearn
from scipy.sparse import hstack
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer

from collisionguard.features import pair_features
from collisionguard.model import EnsembleClassifier
from evaltools import splits
from evaltools.bootstrap import cluster_bootstrap, paired_difference

TABLE = ROOT / "data/private/research/natural-cohort-2026-11/table.json"
OUTPUT = ROOT / "data/natural-cohort-2026-11/task-interaction-experiment.json"
PROTOCOL_VERSION = "task-interactions-action-target-v1"
OUTER_FOLDS = 5
OUTER_SEED = 0
INNER_FOLDS = 3
INNER_SEED = 17
BOOTSTRAPS = 2000
BOOTSTRAP_SEED = 20261130
TOP_FRACTION = 0.20
C_GRID = (0.03, 0.1, 0.3, 1.0)
MAX_TEXT_FEATURES = 12000

WORD_RE = re.compile(r"[A-Za-z0-9]+")
IDENTIFIER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    r"[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+|"
    r"[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]*)+|"
    r"[a-z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*|"
    r"[A-Za-z_$][A-Za-z0-9_$]*(?:(?:::|\.)[A-Za-z_$][A-Za-z0-9_$]*)+"
    r")(?![A-Za-z0-9_])"
)
PATH_EXTENSION_RE = re.compile(
    r"\.(?:py|pyi|js|jsx|ts|tsx|java|kt|go|rs|c|h|cc|cpp|cs|rb|php|"
    r"swift|sh|sql|html|css|json|ya?ml|toml|md|txt|xml)$",
    re.IGNORECASE,
)
ACTION_FORMS = {
    "add": ("add", "adds", "added", "adding"),
    "remove": ("remove", "removes", "removed", "removing"),
    "change": ("change", "changes", "changed", "changing"),
    "update": ("update", "updates", "updated", "updating"),
    "fix": ("fix", "fixes", "fixed", "fixing"),
    "support": ("support", "supports", "supported", "supporting"),
    "implement": ("implement", "implements", "implemented", "implementing"),
    "prevent": ("prevent", "prevents", "prevented", "preventing"),
    "handle": ("handle", "handles", "handled", "handling"),
    "enable": ("enable", "enables", "enabled", "enabling"),
    "disable": ("disable", "disables", "disabled", "disabling"),
    "migrate": ("migrate", "migrates", "migrated", "migrating"),
    "refactor": ("refactor", "refactors", "refactored", "refactoring"),
    "rename": ("rename", "renames", "renamed", "renaming"),
    "move": ("move", "moves", "moved", "moving"),
    "validate": ("validate", "validates", "validated", "validating"),
    "parse": ("parse", "parses", "parsed", "parsing"),
    "render": ("render", "renders", "rendered", "rendering"),
    "cache": ("cache", "caches", "cached", "caching"),
    "load": ("load", "loads", "loaded", "loading"),
    "save": ("save", "saves", "saved", "saving"),
    "serialize": ("serialize", "serializes", "serialized", "serializing"),
    "create": ("create", "creates", "created", "creating"),
    "delete": ("delete", "deletes", "deleted", "deleting"),
    "allow": ("allow", "allows", "allowed", "allowing"),
    "deny": ("deny", "denies", "denied", "denying"),
    "retry": ("retry", "retries", "retried", "retrying"),
    "split": ("split", "splits", "split", "splitting"),
    "merge": ("merge", "merges", "merged", "merging"),
    "test": ("test", "tests", "tested", "testing"),
    "build": ("build", "builds", "built", "building"),
}
ACTION_LOOKUP = {
    form: stem for stem, forms in ACTION_FORMS.items() for form in forms
}
ACTION_WORDS = set(ACTION_LOOKUP)
SENTENCE_RE = re.compile(r"[.!?\n]+")


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def protocol_hash(protocol):
    encoded = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def issue_text(pair, side):
    title = (pair.get(f"issue_title_{side}") or "").strip()
    body = (pair.get(f"issue_body_{side}") or "").strip()
    return (title + "\n\n" + body).strip()


def text_pair_distinct(first, second):
    return bool(first and second and first.strip().casefold() != second.strip().casefold())


def both_issues_before_first_pr(pair):
    values = (pair.get("issue_created_a"), pair.get("issue_created_b"),
              pair.get("created_a"), pair.get("created_b"))
    if any(not value for value in values):
        return False
    try:
        issue_a, issue_b, pr_a, pr_b = [datetime.fromisoformat(
            value.replace("Z", "+00:00")) for value in values]
        first_pr = min(pr_a, pr_b)
        return issue_a < first_pr and issue_b < first_pr
    except (TypeError, ValueError):
        return False


def _row(pair, include_label=True):
    row = {
        "instance_id": pair["instance_id"],
        "repo": pair["repo"],
        "pr_title_a": (pair.get("title_a") or "").strip(),
        "pr_title_b": (pair.get("title_b") or "").strip(),
        "issue_text_a": issue_text(pair, "a"),
        "issue_text_b": issue_text(pair, "b"),
        "issue_title_a": (pair.get("issue_title_a") or "").strip(),
        "issue_title_b": (pair.get("issue_title_b") or "").strip(),
        "issue_source_a": pair.get("issue_source_a"),
        "issue_source_b": pair.get("issue_source_b"),
        "issue_number_a": pair.get("issue_number_a"),
        "issue_number_b": pair.get("issue_number_b"),
        "early_issue": both_issues_before_first_pr(pair),
        "language": pair.get("language"),
        "stratum": pair.get("stratum"),
        "agent_a": pair.get("agent_a"),
        "agent_b": pair.get("agent_b"),
    }
    if include_label:
        row["label"] = int(pair["label"] == "conflict")
    return row


def _cohorts(table, include_labels=True):
    historical, issue_main, excluded = [], [], defaultdict(int)
    for pair in table["pairs"]:
        row = _row(pair, include_label=include_labels)
        title_ok = text_pair_distinct(row["pr_title_a"], row["pr_title_b"])
        if title_ok:
            historical.append(row)
        else:
            excluded["missing_or_identical_pr_titles"] += 1

        issue_links_ok = (
            row["issue_source_a"] == "body"
            and row["issue_source_b"] == "body"
            and row["issue_number_a"]
            and row["issue_number_b"]
            and row["issue_number_a"] != row["issue_number_b"]
        )
        if not issue_links_ok:
            excluded["issue_missing_body_link_or_distinct_id"] += 1
            continue
        if not title_ok:
            excluded["issue_pair_missing_usable_pr_titles"] += 1
            continue
        if not text_pair_distinct(row["issue_text_a"], row["issue_text_b"]):
            excluded["missing_or_identical_linked_issue_text"] += 1
            continue
        issue_main.append(row)

    return {
        "as_historical_pr_title": historical,
        "linked_issue_task_text": issue_main,
        "strict_timestamp_sensitivity": [row for row in issue_main if row["early_issue"]],
    }, dict(excluded)


def _split_records(rows, variant):
    return [{
        "instance_id": row["instance_id"],
        "repo": row["repo"],
        "label": row["label"],
        "task_a": row[variant + "_a"],
        "task_b": row[variant + "_b"],
        "family": None,
    } for row in rows]


def _variant_for_scope(scope):
    return "pr_title" if scope == "as_historical_pr_title" else "issue_text"


def _eligible_rows(table, scope):
    cohorts, _ = _cohorts(table)
    return cohorts[scope]


def _build_protocol(table, table_path):
    cohorts, exclusions = _cohorts(table, include_labels=False)
    protocol = {
        "version": PROTOCOL_VERSION,
        "frozen_at": now_iso(),
        "source": {
            "table_file_sha256": sha256_file(table_path),
            "table_declared_sha256": table.get("table_sha256"),
            "pairs_in_source": len(table.get("pairs", [])),
        },
        "cohort_rules": {
            "as_historical_pr_title": "all pairs with distinct nonempty PR titles; retrospective only",
            "linked_issue_task_text": "both linked issues come from PR bodies; issue IDs differ; joined issue title/body text is nonempty and distinct; both PR titles are usable for the v0.2 training control",
            "strict_timestamp_sensitivity": "linked_issue_task_text rows where both issue created_at timestamps precede the earlier PR created_at timestamp",
            "same_test_rows_for_v02_candidate_and_fixed_blend": True,
            "eligible_rows": {name: len(rows) for name, rows in cohorts.items()},
            "eligibility_exclusions": exclusions,
        },
        "evaluation": {
            "outer_folds": OUTER_FOLDS,
            "outer_grouping": "repository and exact task text; group split seed 0",
            "inner_folds": INNER_FOLDS,
            "inner_grouping": "repository and exact candidate task text; seed 17; training folds only",
            "candidate_hyperparameter_selection": "mean inner-fold average precision over fixed C grid; ties choose smaller C",
            "c_grid": list(C_GRID),
            "decision_rule": "The fixed equal ensemble can advance only to a fresh locked holdout if its paired AP-difference 95% repository interval has lower bound above zero in both linked-issue scopes and its point difference in conflicts caught at the top-20% budget is nonnegative in both; reused rows cannot justify replacing v0.2.",
            "no_locked_holdout": True,
            "prior_row_overlap": [
                "data/natural-cohort-2026-11/results-title.json",
                "data/natural-cohort-2026-11/results-issue_title_body.json",
                "data/natural-cohort-2026-11/prestart-experiment.json",
                "data/natural-cohort-2026-11/issue-followup-experiment.json",
                "data/natural-cohort-2026-11/locality-experiment.json",
                "data/natural-cohort-2026-11/file-predictor-strict-issue.json",
            ],
            "overlap_note": "These source rows were used in earlier cohort/model experiments. The new model definition is frozen before this run, but grouped CV is exploratory reanalysis, not an untouched holdout.",
        },
        "candidate_set": {
            "v02": "CollisionGuard v0.2 equal average of class-balanced logistic regression (C=0.5, max_iter=5000) and 800-tree ExtraTrees (min_samples_leaf=2, max_features=sqrt, random_state=0); one worker; same pair_features function; tree-size feature pinned to zero because repository cache has no verified as-of timestamp",
            "action_target_sparse_logistic": "training-fold TF-IDF word unigrams/bigrams over ordinary words, code-like identifiers, and fixed action:identifier anchor tokens; symmetric pair matrix is left+right, elementwise product, and absolute difference; class-balanced logistic regression; C chosen only in grouped inner folds",
            "fixed_equal_ensemble": "unweighted mean of the v0.2 and action_target_sparse_logistic probabilities; fixed before scoring, with no learned blend or outer-fold tuning",
            "identifier_rule": "fixed camelCase, PascalCase, snake_case, and qualified-symbol regex; path-like separators and common source-file extensions excluded",
            "action_lexicon": sorted(ACTION_WORDS),
            "max_text_features": MAX_TEXT_FEATURES,
            "vectorizer_min_df": 2,
            "feature_timing": "test features use PR titles in the historical scope and linked issue text in issue scopes; no changed paths, repository tree contents, PR outcome text, or PR bodies are inputs",
            "issue_training_rows": "for linked-issue scopes, training rows are limited to pairs whose two issue records predate the earlier PR; v0.2 and the sparse candidate use the same training rows",
        },
        "metrics": {
            "primary": "average precision with paired 95% repository-bootstrap difference vs v0.2",
            "flag_budget": TOP_FRACTION,
            "flag_metric": "tie-aware expected conflicts caught in the top 20% of rows, with paired repository-bootstrap difference vs v0.2",
            "additional": ["ROC AUC", "v0.2 logistic/forest disagreement", "coverage", "fit, tuning and score latency"],
            "repository_bootstrap": {"resamples": BOOTSTRAPS, "seed": BOOTSTRAP_SEED},
        },
        "known_limits": [
            "PR titles are post-start text and the historical scope cannot support a pre-start claim.",
            "Issue creation timestamps do not prove that fetched issue bodies were unchanged before coding.",
            "This cohort and its outcomes overlap earlier experiments; no untouched holdout exists in this run.",
            "The equal v0.2 architecture omits current repository-tree size because the cache lacks a verified forecast-time snapshot.",
        ],
        "reproducibility": {
            "script_sha256": sha256_file(Path(__file__)),
            "freeze_command": ".venv/bin/python scripts/experiment_task_interactions.py --freeze",
            "run_command": "env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 /usr/bin/timeout -k 5s 180s bash -c 'ulimit -v 1572864; ulimit -c 0; exec .venv/bin/python scripts/experiment_task_interactions.py --run'",
            "output": "aggregate metrics only; no task text, repository names, pair IDs, or per-pair predictions",
        },
    }
    return protocol


def _tokenize_with_anchors(text):
    terms = ["w:" + word.casefold() for word in WORD_RE.findall(text)]
    for sentence in SENTENCE_RE.split(text):
        sentence_lower = sentence.casefold()
        actions = sorted({ACTION_LOOKUP[word] for word in WORD_RE.findall(sentence_lower)
                          if word in ACTION_WORDS})
        anchors = []
        for match in IDENTIFIER_RE.finditer(sentence):
            start, end = match.span()
            raw = match.group(0)
            if (start > 0 and sentence[start - 1] in "/\\") or (
                    end < len(sentence) and sentence[end] in "/\\"):
                continue
            normalized = raw.casefold()
            if PATH_EXTENSION_RE.search(normalized):
                continue
            anchors.append(normalized)
            terms.append("id:" + normalized)
        for action in actions:
            for anchor in sorted(set(anchors)):
                terms.append(f"act:{action}:{anchor}")
    return terms


def _pair_text_features(vectorizer, rows, variant):
    left = vectorizer.transform([row[variant + "_a"] for row in rows])
    right = vectorizer.transform([row[variant + "_b"] for row in rows])
    return hstack((left + right, left.multiply(right), abs(left - right)), format="csr")


def _fit_sparse(rows, variant, c_value):
    vectorizer = _fit_text_vectorizer(rows, variant)
    matrix = _pair_text_features(vectorizer, rows, variant)
    estimator = _fit_sparse_estimator(matrix, [row["label"] for row in rows], c_value)
    return vectorizer, estimator


def _fit_text_vectorizer(rows, variant):
    documents = [row[variant + "_a"] for row in rows] + [
        row[variant + "_b"] for row in rows]
    vectorizer = TfidfVectorizer(
        tokenizer=_tokenize_with_anchors,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        min_df=2,
        max_features=MAX_TEXT_FEATURES,
        sublinear_tf=True,
    )
    vectorizer.fit(documents)
    return vectorizer


def _fit_sparse_estimator(matrix, labels, c_value):
    if len(set(labels)) < 2:
        raise ValueError("sparse candidate training fold lacks both labels")
    estimator = LogisticRegression(
        C=c_value,
        class_weight="balanced",
        max_iter=1500,
        solver="lbfgs",
    )
    estimator.fit(matrix, labels)
    return estimator


def _fit_v02(rows):
    features = [pair_features(
        row["pr_title_a"], row["pr_title_b"],
        language=row.get("language"),
        tree_files=0,
        same_agent=row.get("stratum") == "same",
        agent_a=row.get("agent_a"),
        agent_b=row.get("agent_b"),
    ) for row in rows]
    labels = [row["label"] for row in rows]
    if len(set(labels)) < 2:
        raise ValueError("v0.2 training fold lacks both labels")
    vectorizer = DictVectorizer(sparse=False)
    matrix = vectorizer.fit_transform(features)
    logistic = LogisticRegression(
        class_weight="balanced", max_iter=5000, C=0.5)
    logistic.fit(matrix, labels)
    forest = ExtraTreesClassifier(
        n_estimators=800,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=0,
        n_jobs=1,
    )
    forest.fit(matrix, labels)
    return EnsembleClassifier(logistic, forest), vectorizer


def _v02_score(model, vectorizer, train_rows, test_rows, scope_variant):
    features = [pair_features(
        row[scope_variant + "_a"], row[scope_variant + "_b"],
        language=row.get("language"),
        tree_files=0,
        same_agent=row.get("stratum") == "same",
        agent_a=row.get("agent_a"),
        agent_b=row.get("agent_b"),
    ) for row in test_rows]
    matrix = vectorizer.transform(features)
    linear = model.logistic.predict_proba(matrix)[:, 1]
    forest = model.trees.predict_proba(matrix)[:, 1]
    return ((linear + forest) / 2.0).tolist(), np.abs(linear - forest).tolist()


def _make_folds(rows, variant, n_splits, seed):
    records = _split_records(rows, variant)
    fold_map = {}
    fold_details = []
    for fold, (train, test) in enumerate(splits.group_kfold(records, n_splits, seed)):
        train_records, test_records = splits.take(records, train), splits.take(records, test)
        splits.assert_no_leakage(train_records, test_records)
        for index in test:
            fold_map[index] = fold
        fold_details.append((train, test))
    if len(fold_map) != len(rows):
        raise ValueError("grouped folds did not cover every row")
    return records, fold_details


def _inner_tune(rows, variant, outer_fold):
    records = _split_records(rows, variant)
    folds = splits.group_kfold(records, INNER_FOLDS, INNER_SEED + outer_fold)
    fold_scores = {str(c_value): [] for c_value in C_GRID}
    for inner_train_idx, inner_valid_idx in folds:
        inner_train = [rows[index] for index in inner_train_idx]
        inner_valid = [rows[index] for index in inner_valid_idx]
        splits.assert_no_leakage(
            splits.take(records, inner_train_idx),
            splits.take(records, inner_valid_idx),
        )
        vectorizer = _fit_text_vectorizer(inner_train, variant)
        train_matrix = _pair_text_features(vectorizer, inner_train, variant)
        valid_matrix = _pair_text_features(vectorizer, inner_valid, variant)
        train_labels = [row["label"] for row in inner_train]
        valid_labels = [row["label"] for row in inner_valid]
        for c_value in C_GRID:
            estimator = _fit_sparse_estimator(train_matrix, train_labels, c_value)
            scores = estimator.predict_proba(valid_matrix)[:, 1]
            # Grouped folds are not stratified. A validation fold with no
            # conflicts carries zero AP rather than emitting a warning.
            fold_ap = (float(average_precision_score(valid_labels, scores))
                       if sum(valid_labels) else 0.0)
            fold_scores[str(c_value)].append(fold_ap)
    results = {key: float(sum(values) / len(values))
               for key, values in fold_scores.items()}
    best_c = max(C_GRID, key=lambda value: (results[str(value)], -value))
    return best_c, results


def _tie_aware_top(labels, scores, fraction=TOP_FRACTION):
    count = max(1, math.ceil(len(labels) * fraction))
    order = sorted(range(len(labels)), key=lambda index: -scores[index])
    caught = 0.0
    remaining = count
    position = 0
    while remaining and position < len(order):
        score = scores[order[position]]
        end = position + 1
        while end < len(order) and scores[order[end]] == score:
            end += 1
        group = order[position:end]
        take = min(remaining, len(group))
        caught += take * sum(labels[index] for index in group) / len(group)
        remaining -= take
        position = end
    return {"pairs_flagged": count, "conflicts_caught": caught,
            "precision": caught / count,
            "recall": caught / sum(labels) if sum(labels) else None}


def _safe_ap(labels, scores):
    if not labels or len(set(labels)) < 2:
        return float("nan")
    return float(average_precision_score(labels, scores))


def _safe_auc(labels, scores):
    if not labels or len(set(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def _metric_bundle(rows, scores_by_model, component_disagreement):
    labels = [row["label"] for row in rows]
    repos = [row["repo"] for row in rows]
    models = {}
    for name, scores in scores_by_model.items():
        ap_ci = cluster_bootstrap(labels, scores, repos, _safe_ap,
                                  BOOTSTRAPS, BOOTSTRAP_SEED)
        top = _tie_aware_top(labels, scores)
        caught_ci = cluster_bootstrap(labels, scores, repos,
                                      lambda y, s: _tie_aware_top(y, s)["conflicts_caught"],
                                      BOOTSTRAPS, BOOTSTRAP_SEED)
        models[name] = {
            "average_precision": _safe_ap(labels, scores),
            "average_precision_95pct_repository_interval": {
                "low": ap_ci["low"], "high": ap_ci["high"],
                "valid_resamples": ap_ci["n_valid"],
            },
            "roc_auc": _safe_auc(labels, scores),
            "top_20_percent": top,
            "conflicts_caught_95pct_repository_interval": {
                "low": caught_ci["low"], "high": caught_ci["high"],
                "valid_resamples": caught_ci["n_valid"],
            },
        }
        if name != "v02":
            models[name]["paired_difference_vs_v02"] = {
                "average_precision": paired_difference(
                    labels, scores, scores_by_model["v02"], repos, _safe_ap,
                    BOOTSTRAPS, BOOTSTRAP_SEED),
                "conflicts_caught_at_top_20_percent": paired_difference(
                    labels, scores, scores_by_model["v02"], repos,
                    lambda y, s: _tie_aware_top(y, s)["conflicts_caught"],
                    BOOTSTRAPS, BOOTSTRAP_SEED),
            }
    disagreements = sorted(component_disagreement)
    models["v02"]["component_disagreement_abs"] = {
        "mean": float(sum(disagreements) / len(disagreements)) if disagreements else 0.0,
        "median": float(np.median(disagreements)) if disagreements else 0.0,
        "p90": float(np.percentile(disagreements, 90)) if disagreements else 0.0,
        "share_at_least_0_25": (sum(value >= 0.25 for value in disagreements) /
                                 len(disagreements)) if disagreements else 0.0,
    }
    return models


def _evaluate_scope(name, test_rows, training_rows, scope_variant):
    if len(test_rows) < OUTER_FOLDS:
        raise ValueError(f"{name} has fewer rows than outer folds")
    if len({row["label"] for row in test_rows}) < 2:
        raise ValueError(f"{name} does not contain both outcome classes")
    records, fold_pairs = _make_folds(test_rows, scope_variant, OUTER_FOLDS, OUTER_SEED)
    predictions = {name: [None] * len(test_rows) for name in
                   ("v02", "action_target_sparse_logistic", "fixed_equal_ensemble")}
    disagreement = [None] * len(test_rows)
    fold_metrics = []
    times = defaultdict(float)
    selected_c = []

    for fold, (_, test_indices) in enumerate(fold_pairs):
        fold_started = time.perf_counter()
        print(f"{name}: outer_fold={fold + 1}/{OUTER_FOLDS} started", flush=True)
        test_rows_fold = [test_rows[index] for index in test_indices]
        eval_repos = {row["repo"] for row in test_rows_fold}
        train_rows = [row for row in training_rows if row["repo"] not in eval_repos]
        if not train_rows:
            raise ValueError(f"{name} fold {fold} has no training rows")
        train_records = _split_records(train_rows, scope_variant)
        test_records = _split_records(test_rows_fold, scope_variant)
        splits.assert_no_leakage(train_records, test_records)
        if len({row["label"] for row in train_rows}) < 2:
            raise ValueError(f"{name} fold {fold} training lacks both labels")

        start = time.perf_counter()
        model, baseline_vectorizer = _fit_v02(train_rows)
        times["v02_fit_seconds"] += time.perf_counter() - start
        start = time.perf_counter()
        baseline_scores, disagreements = _v02_score(
            model, baseline_vectorizer, train_rows, test_rows_fold, scope_variant)
        times["v02_score_seconds"] += time.perf_counter() - start

        start = time.perf_counter()
        chosen_c, inner_scores = _inner_tune(train_rows, scope_variant, fold)
        times["candidate_tune_seconds"] += time.perf_counter() - start
        start = time.perf_counter()
        candidate_vectorizer, candidate_model = _fit_sparse(
            train_rows, scope_variant, chosen_c)
        times["candidate_fit_seconds"] += time.perf_counter() - start
        start = time.perf_counter()
        candidate_matrix = _pair_text_features(candidate_vectorizer, test_rows_fold,
                                               scope_variant)
        candidate_scores = candidate_model.predict_proba(candidate_matrix)[:, 1].tolist()
        times["candidate_score_seconds"] += time.perf_counter() - start

        for index, v02_score, candidate_score, component_gap in zip(
                test_indices, baseline_scores, candidate_scores, disagreements):
            predictions["v02"][index] = float(v02_score)
            predictions["action_target_sparse_logistic"][index] = float(candidate_score)
            predictions["fixed_equal_ensemble"][index] = float(
                (v02_score + candidate_score) / 2.0)
            disagreement[index] = float(component_gap)
        selected_c.append(chosen_c)
        fold_metrics.append({
            "fold": fold,
            "test_pairs": len(test_rows_fold),
            "test_conflicts": sum(row["label"] for row in test_rows_fold),
            "test_repositories": len(eval_repos),
            "training_pairs": len(train_rows),
            "training_conflicts": sum(row["label"] for row in train_rows),
            "training_repositories": len({row["repo"] for row in train_rows}),
            "evaluation_repositories_excluded": not bool(
                {row["repo"] for row in train_rows} & eval_repos),
            "selected_c": chosen_c,
            "inner_mean_ap_by_c": inner_scores,
        })
        print(f"{name}: outer_fold={fold + 1}/{OUTER_FOLDS} "
              f"completed_in={time.perf_counter() - fold_started:.1f}s", flush=True)

    if any(value is None for scores in predictions.values() for value in scores):
        raise ValueError(f"{name} did not receive a score for every test row")
    if any(value is None for value in disagreement):
        raise ValueError(f"{name} has missing v0.2 component disagreement values")
    models = _metric_bundle(test_rows, predictions, disagreement)
    return {
        "cohort": {
            "pairs": len(test_rows),
            "conflicts": sum(row["label"] for row in test_rows),
            "repositories": len({row["repo"] for row in test_rows}),
            "prevalence": sum(row["label"] for row in test_rows) / len(test_rows),
            "scored_pairs": len(test_rows),
            "prediction_coverage": 1.0,
        },
        "models": models,
        "folds": fold_metrics,
        "selected_c_counts": {str(c): selected_c.count(c) for c in C_GRID},
        "compute_seconds": {
            **{key: float(value) for key, value in times.items()},
            "total_fit_and_tuning_seconds": float(
                times["v02_fit_seconds"] + times["candidate_tune_seconds"] +
                times["candidate_fit_seconds"]),
            "per_pair_score_ms": {
                "v02": 1000 * times["v02_score_seconds"] / len(test_rows),
                "action_target_sparse_logistic":
                    1000 * times["candidate_score_seconds"] / len(test_rows),
            },
        },
    }


def _load_table(path):
    if not path.is_file():
        raise FileNotFoundError(f"missing private natural cohort table: {path}")
    table = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(table.get("pairs"), list) or not table.get("table_sha256"):
        raise ValueError("natural cohort table has an invalid structure")
    return table


def _write_json_atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     prefix=".task-interaction-", delete=False) as handle:
        temp_path = Path(handle.name)
        handle.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp_path, path)


def freeze(table_path=TABLE, out_path=OUTPUT):
    table = _load_table(table_path)
    protocol = _build_protocol(table, table_path)
    artifact = {
        "protocol": protocol,
        "protocol_sha256": protocol_hash(protocol),
        "state": "frozen_no_scores_computed",
    }
    _write_json_atomic(out_path, artifact)
    print(f"protocol frozen; eligible rows={protocol['cohort_rules']['eligible_rows']}")
    print(f"protocol_sha256={artifact['protocol_sha256']}")
    print(f"aggregate_output={out_path}")


def run(table_path=TABLE, out_path=OUTPUT):
    frozen = json.loads(out_path.read_text(encoding="utf-8"))
    protocol = frozen.get("protocol")
    if not protocol or protocol.get("version") != PROTOCOL_VERSION:
        raise ValueError("freeze this protocol before running")
    if frozen.get("protocol_sha256") != protocol_hash(protocol):
        raise ValueError("frozen protocol digest does not match")
    if protocol["source"]["table_file_sha256"] != sha256_file(table_path):
        raise ValueError("source table changed after protocol freeze")
    if protocol["reproducibility"]["script_sha256"] != sha256_file(Path(__file__)):
        raise ValueError("experiment script changed after protocol freeze")

    table = _load_table(table_path)
    cohorts, exclusions = _cohorts(table)
    sizes = {name: len(rows) for name, rows in cohorts.items()}
    if sizes != protocol["cohort_rules"]["eligible_rows"]:
        raise ValueError("eligible cohort sizes changed after protocol freeze")
    strict_issues = cohorts["strict_timestamp_sensitivity"]
    # Issue models train only on pre-PR issue records, including for the main
    # linked-issue scope. This keeps training text within the timing gate.
    early_issues = [row for row in cohorts["linked_issue_task_text"] if row["early_issue"]]
    started = time.perf_counter()
    scope_specs = (
        ("as_historical_pr_title", cohorts["as_historical_pr_title"],
         cohorts["as_historical_pr_title"], "pr_title"),
        ("linked_issue_task_text", cohorts["linked_issue_task_text"],
         early_issues, "issue_text"),
        ("strict_timestamp_sensitivity", strict_issues,
         strict_issues, "issue_text"),
    )
    evaluated_scopes = {}
    for scope_name, test_rows, training_rows, scope_variant in scope_specs:
        print(f"starting_scope={scope_name}", flush=True)
        evaluated_scopes[scope_name] = _evaluate_scope(
            scope_name, test_rows, training_rows, scope_variant)
        print(f"completed_scope={scope_name}", flush=True)
    result = {
        "protocol": protocol,
        "protocol_sha256": frozen["protocol_sha256"],
        "generated_at": now_iso(),
        "run_state": "complete",
        "runtime_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "cohort_exclusions": exclusions,
        "cohorts": evaluated_scopes,
        "run_limits": {
            "private_input_used": True,
            "aggregate_output_only": True,
            "per_pair_predictions_written": False,
            "task_text_written": False,
            "repository_and_pair_identifiers_written": False,
            "changed_files_or_pr_bodies_used": False,
            "current_repository_tree_used": False,
            "fresh_holdout": False,
            "rows_overlap_prior_experiments": True,
            "issue_training_rows_verified_pre_pr": True,
            "issue_test_body_revision_verified": False,
            "wall_seconds": None,
        },
    }
    result["run_limits"]["wall_seconds"] = float(time.perf_counter() - started)
    ensemble_passes_screen = all(
        evaluated_scopes[scope]["models"]["fixed_equal_ensemble"]
        ["paired_difference_vs_v02"]["average_precision"]["low"] > 0
        and evaluated_scopes[scope]["models"]["fixed_equal_ensemble"]
        ["paired_difference_vs_v02"]["conflicts_caught_at_top_20_percent"]["point"] >= 0
        for scope in ("linked_issue_task_text", "strict_timestamp_sensitivity")
    )
    result["decision_log_row"] = {
        "date": datetime.now(timezone.utc).date().isoformat(),
        "what": "Evaluate a frozen action/identifier interaction model and fixed 50/50 v0.2 blend on the existing natural cohort.",
        "why": "Prior controls tested generic issue-text similarity and path overlap; this candidate encodes shared code identifiers with task actions.",
        "evidence": "See the paired repository-bootstrap AP and top-20% conflict-catch differences in each cohort; these rows overlap prior experiments.",
        "result": "screen_passed" if ensemble_passes_screen else "screen_not_passed",
        "decision": ("Advance the fixed ensemble only to a fresh locked holdout; this overlapping reanalysis does not replace v0.2."
                     if ensemble_passes_screen else
                     "Retain v0.2; the fixed ensemble did not clear the frozen pre-start screen."),
    }
    _write_json_atomic(out_path, result)
    print(f"run_seconds={result['run_limits']['wall_seconds']:.2f}")
    for scope_name, scope in result["cohorts"].items():
        cohort = scope["cohort"]
        print(f"{scope_name}: n={cohort['pairs']} conflicts={cohort['conflicts']} "
              f"repos={cohort['repositories']} prevalence={cohort['prevalence']:.3f}")
        for model_name, metric in scope["models"].items():
            ap_ci = metric["average_precision_95pct_repository_interval"]
            top = metric["top_20_percent"]
            delta = metric.get("paired_difference_vs_v02", {}).get("average_precision")
            delta_point = "control" if not delta else f"{delta['point']:+.3f}"
            print(f"  {model_name}: AP={metric['average_precision']:.3f} "
                  f"[{ap_ci['low']:.3f}, {ap_ci['high']:.3f}] "
                  f"caught@20%={top['conflicts_caught']:.2f}/"
                  f"{top['pairs_flagged']} delta_AP={delta_point}")
    print(f"aggregate_output={out_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--run", action="store_true")
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    if args.freeze:
        freeze(args.table, args.out)
    else:
        run(args.table, args.out)


if __name__ == "__main__":
    main()
