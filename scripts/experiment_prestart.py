#!/usr/bin/env python3
"""Run a frozen, repository-grouped pre-start ranking experiment.

The private cohort supplies linked issue text and outcomes. This script writes
only compact aggregate metrics to the public cohort directory. It never writes
task text, issue identifiers, repository names, or per-pair predictions.

Protocol fixed before the new run:
- Main cohort: both linked issue records came from the PR body, both issue IDs
  are present and distinct, both task texts are nonempty and distinct.
- Sensitivity: both issue creation times precede the earlier of the two PR
  creation times. This verifies issue existence, not that the fetched body was
  unchanged since creation.
- Five repository-grouped folds with seed 0. Feature vocabularies and models
  fit on training folds only. All candidate definitions are fixed; no model
  selection or tuning uses these evaluation folds.
- Candidates: a constant no-skill reference, training-fold prevalence as a
  diagnostic, pre-start metadata logistic model,
  unsupervised issue-text cosine, symmetric sparse issue-text logistic model,
  PR-title-to-issue-text transfer with every evaluation repository excluded
  from PR-title training, and a low-dimensional issue-text/metadata interaction
  model.
- Primary metrics: average precision and its repository-bootstrap interval,
  ROC AUC, precision and recall in the top 10% and 20%, and paired AP change
  against the constant no-skill reference. 2,000 repository bootstrap samples.

Run from the repository root with its locked environment:
    .venv/bin/python scripts/experiment_prestart.py
"""

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaltools import splits
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack

PRIVATE_TABLE = ROOT / "data/private/research/natural-cohort-2026-11/table.json"
PUBLIC_DIR = ROOT / "data/natural-cohort-2026-11"
PUBLIC_OUT = PUBLIC_DIR / "prestart-experiment.json"
N_SPLITS = 5
SEED = 0
N_BOOT = 2000
BOOT_SEED = 20261129
PROTOCOL_VERSION = "prestart-issue-text-experiment-1"
MODEL_NAMES = (
    "no_skill_constant",
    "fold_prevalence",
    "metadata_logistic",
    "issue_tfidf_cosine",
    "issue_symmetric_sparse_logistic",
    "pr_title_to_issue_transfer",
    "issue_text_metadata_interaction",
)


def _load_private_table(path):
    table = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(table.get("pairs"), list) or not table.get("table_sha256"):
        raise ValueError("private table has an invalid structure")
    return table


def _issue_text(pair, side):
    title = pair.get(f"issue_title_{side}") or ""
    body = pair.get(f"issue_body_{side}") or ""
    return (title + "\n\n" + body).strip()


def _eligible_pairs(table):
    rows = []
    for pair in table["pairs"]:
        if pair.get("issue_source_a") != "body" or pair.get("issue_source_b") != "body":
            continue
        issue_a, issue_b = pair.get("issue_number_a"), pair.get("issue_number_b")
        if not issue_a or not issue_b or issue_a == issue_b:
            continue
        task_a, task_b = _issue_text(pair, "a"), _issue_text(pair, "b")
        if not task_a or not task_b or task_a.casefold() == task_b.casefold():
            continue
        row = {
            "instance_id": pair["instance_id"],
            "repo": pair["repo"],
            "label": int(pair["label"] == "conflict"),
            "task_a": task_a,
            "task_b": task_b,
            "title_a": pair.get("title_a") or "",
            "title_b": pair.get("title_b") or "",
            "agent_a": pair.get("agent_a") or "unknown",
            "agent_b": pair.get("agent_b") or "unknown",
            "language": pair.get("language") or "unknown",
            "stratum": pair.get("stratum") or "unknown",
            "early_issue": _both_before_first_pr(pair),
        }
        rows.append(row)
    return rows


def _both_before_first_pr(pair):
    values = [pair.get(key) for key in
              ("issue_created_a", "issue_created_b", "created_a", "created_b")]
    if any(not value for value in values):
        return False
    return values[0] < min(values[2], values[3]) and values[1] < min(values[2], values[3])


def _folds(rows):
    records = [{
        "instance_id": row["instance_id"],
        "repo": row["repo"],
        "label": row["label"],
        "task_a": row["task_a"],
        "task_b": row["task_b"],
        "family": None,
    } for row in rows]
    fold_map = {}
    for fold, (train, test) in enumerate(splits.group_kfold(records, N_SPLITS, SEED)):
        train_records = splits.take(records, train)
        test_records = splits.take(records, test)
        splits.assert_no_leakage(train_records, test_records)
        for index in test:
            fold_map[index] = fold
    if len(fold_map) != len(rows):
        raise ValueError("fold map did not cover the full cohort")
    return records, fold_map


def _metadata(row):
    agent_a, agent_b = sorted((row["agent_a"], row["agent_b"]))
    return {
        "language": row["language"],
        "stratum": row["stratum"],
        "agent_pair": agent_a + "|" + agent_b,
        "same_agent": str(agent_a == agent_b),
    }


def _fit_logistic(features, labels, *, class_weight=None):
    model = LogisticRegression(C=0.2, max_iter=1000,
                               class_weight=class_weight, random_state=SEED)
    model.fit(features, labels)
    return model


def _symmetric_pair_features(vectorizer, rows, use_issue_text=True):
    if use_issue_text:
        left_text = [row["task_a"] for row in rows]
        right_text = [row["task_b"] for row in rows]
    else:
        left_text = [row["title_a"] for row in rows]
        right_text = [row["title_b"] for row in rows]
    left = vectorizer.transform(left_text)
    right = vectorizer.transform(right_text)
    return hstack((left + right, left.multiply(right), abs(left - right)), format="csr")


def _text_scalars(rows, word=None, char=None):
    docs = [text for row in rows for text in (row["task_a"], row["task_b"])]
    if word is None:
        word = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True,
                               strip_accents="unicode", lowercase=True, max_features=20000)
        word.fit(docs)
    if char is None:
        char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1,
                               sublinear_tf=True, lowercase=True, max_features=20000)
        char.fit(docs)
    out = []
    token_pattern = re.compile(r"[a-z0-9_]+")
    for row in rows:
        a, b = row["task_a"], row["task_b"]
        ta, tb = set(token_pattern.findall(a.lower())), set(token_pattern.findall(b.lower()))
        union = ta | tb
        jac = len(ta & tb) / len(union) if union else 0.0
        denom = min(len(ta), len(tb))
        containment = len(ta & tb) / denom if denom else 0.0
        lv, rv = word.transform([a, b])
        lc, rc = char.transform([a, b])
        word_cos = float(cosine_similarity(lv, rv)[0, 0])
        char_cos = float(cosine_similarity(lc, rc)[0, 0])
        length_ratio = min(len(a), len(b)) / max(1, max(len(a), len(b)))
        out.append([word_cos, char_cos, jac, containment, length_ratio,
                    math.log1p(len(a) + len(b))])
    return out


def _model_scores(rows, fold_map):
    scores = {name: [None] * len(rows) for name in MODEL_NAMES}
    fold_details = []
    for fold in range(N_SPLITS):
        train = [i for i in range(len(rows)) if fold_map[i] != fold]
        test = [i for i in range(len(rows)) if fold_map[i] == fold]
        if not test:
            continue
        train_rows, test_rows = [rows[i] for i in train], [rows[i] for i in test]
        y_train = [row["label"] for row in train_rows]
        if len(set(y_train)) < 2:
            raise ValueError(f"fold {fold} training data lacks both classes")

        prior = sum(y_train) / len(y_train)
        for index in test:
            scores["no_skill_constant"][index] = 0.5
            scores["fold_prevalence"][index] = prior

        dv = DictVectorizer(sparse=True)
        x_meta_train = dv.fit_transform([_metadata(row) for row in train_rows])
        x_meta_test = dv.transform([_metadata(row) for row in test_rows])
        meta_model = _fit_logistic(x_meta_train, y_train, class_weight="balanced")
        for index, value in zip(test, meta_model.predict_proba(x_meta_test)[:, 1]):
            scores["metadata_logistic"][index] = float(value)

        issue_docs = [text for row in train_rows for text in (row["task_a"], row["task_b"])]
        word = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True,
                               strip_accents="unicode", lowercase=True, max_features=20000)
        word.fit(issue_docs)
        issue_left = word.transform([row["task_a"] for row in test_rows])
        issue_right = word.transform([row["task_b"] for row in test_rows])
        cosine = cosine_similarity(issue_left, issue_right, dense_output=True).diagonal()
        for index, value in zip(test, cosine):
            scores["issue_tfidf_cosine"][index] = float(value)

        issue_x_train = _symmetric_pair_features(word, train_rows, use_issue_text=True)
        issue_x_test = hstack((issue_left + issue_right, issue_left.multiply(issue_right),
                               abs(issue_left - issue_right)), format="csr")
        issue_model = _fit_logistic(issue_x_train, y_train, class_weight="balanced")
        for index, value in zip(test, issue_model.predict_proba(issue_x_test)[:, 1]):
            scores["issue_symmetric_sparse_logistic"][index] = float(value)

        # Domain transfer uses training repositories' PR titles for fitting,
        # then scores the held-out repositories from their pre-start issue text.
        pr_docs = [text for row in train_rows for text in (row["title_a"], row["title_b"])]
        transfer_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=1, sublinear_tf=True, lowercase=True,
            strip_accents="unicode", max_features=20000)
        transfer_vectorizer.fit(pr_docs)
        pr_x_train = _symmetric_pair_features(transfer_vectorizer, train_rows,
                                              use_issue_text=False)
        issue_x_transfer = _symmetric_pair_features(transfer_vectorizer, test_rows,
                                                    use_issue_text=True)
        transfer_model = _fit_logistic(pr_x_train, y_train, class_weight="balanced")
        for index, value in zip(test, transfer_model.predict_proba(issue_x_transfer)[:, 1]):
            scores["pr_title_to_issue_transfer"][index] = float(value)

        # Low-dimensional fixed interactions keep this candidate distinct
        # from the high-dimensional sparse pair model.
        scalar_word = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True,
                                      strip_accents="unicode", lowercase=True,
                                      max_features=20000).fit(issue_docs)
        scalar_char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1,
                                      sublinear_tf=True, lowercase=True,
                                      max_features=20000).fit(issue_docs)
        scalars_train = _text_scalars(train_rows, scalar_word, scalar_char)
        scalars_test = _text_scalars(test_rows, scalar_word, scalar_char)
        meta_train = [_metadata(row) for row in train_rows]
        meta_test = [_metadata(row) for row in test_rows]
        interaction_names = ("word_cos", "char_cos", "jaccard", "containment",
                             "length_ratio", "log_length")
        for metadata, values in zip(meta_train, scalars_train):
            for name, value in zip(interaction_names, values):
                metadata["text_" + name] = float(value)
            same = float(metadata["same_agent"] == "True")
            cross = float(metadata["stratum"] == "cross")
            metadata["word_cos_x_same"] = values[0] * same
            metadata["word_cos_x_cross"] = values[0] * cross
            metadata["jaccard_x_same"] = values[2] * same
            metadata["jaccard_x_cross"] = values[2] * cross
        for metadata, values in zip(meta_test, scalars_test):
            for name, value in zip(interaction_names, values):
                metadata["text_" + name] = float(value)
            same = float(metadata["same_agent"] == "True")
            cross = float(metadata["stratum"] == "cross")
            metadata["word_cos_x_same"] = values[0] * same
            metadata["word_cos_x_cross"] = values[0] * cross
            metadata["jaccard_x_same"] = values[2] * same
            metadata["jaccard_x_cross"] = values[2] * cross
        interaction_dv = DictVectorizer(sparse=True)
        ix_train = interaction_dv.fit_transform(meta_train)
        ix_test = interaction_dv.transform(meta_test)
        interaction_model = _fit_logistic(ix_train, y_train, class_weight="balanced")
        for index, value in zip(test, interaction_model.predict_proba(ix_test)[:, 1]):
            scores["issue_text_metadata_interaction"][index] = float(value)

        fold_details.append({
            "fold": fold,
            "train_pairs": len(train),
            "test_pairs": len(test),
            "train_repositories": len({rows[i]["repo"] for i in train}),
            "test_repositories": len({rows[i]["repo"] for i in test}),
            "training_conflicts": sum(y_train),
            "test_conflicts": sum(rows[i]["label"] for i in test),
            "pr_title_transfer_evaluator_repos_excluded":
                not ({rows[i]["repo"] for i in train} & {rows[i]["repo"] for i in test}),
        })
    for name, values in scores.items():
        if any(value is None for value in values):
            raise ValueError(f"candidate {name} did not score every row")
    return scores, fold_details


def _top_tail(labels, scores, fraction):
    count = max(1, math.ceil(len(labels) * fraction))
    order = sorted(range(len(labels)), key=lambda i: -scores[i])
    positives = sum(labels)
    expected_positives = 0.0
    remaining = count
    position = 0
    while remaining > 0 and position < len(order):
        boundary_score = scores[order[position]]
        end = position + 1
        while end < len(order) and scores[order[end]] == boundary_score:
            end += 1
        group = order[position:end]
        take = min(remaining, len(group))
        expected_positives += take * sum(labels[i] for i in group) / len(group)
        remaining -= take
        position = end
    return {"pairs": count,
            "precision": expected_positives / count,
            "recall": expected_positives / positives if positives else None}


def _metric(labels, scores):
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "top_10_percent": _top_tail(labels, scores, 0.10),
        "top_20_percent": _top_tail(labels, scores, 0.20),
    }


def _bootstrap(rows, scores_by_model, n_boot=N_BOOT, seed=BOOT_SEED):
    labels = [row["label"] for row in rows]
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["repo"]].append(index)
    repositories = sorted(groups)
    rng = random.Random(seed)
    ap_samples = {name: [] for name in MODEL_NAMES}
    deltas = {name: [] for name in MODEL_NAMES if name != "no_skill_constant"}
    for _ in range(n_boot):
        indices = []
        for _ in repositories:
            indices.extend(groups[rng.choice(repositories)])
        sampled_labels = [labels[i] for i in indices]
        if len(set(sampled_labels)) < 2:
            continue
        aps = {}
        for name in MODEL_NAMES:
            sampled_scores = [scores_by_model[name][i] for i in indices]
            aps[name] = float(average_precision_score(sampled_labels, sampled_scores))
            ap_samples[name].append(aps[name])
        for name in deltas:
            deltas[name].append(aps[name] - aps["no_skill_constant"])
    if not ap_samples["fold_prevalence"]:
        raise ValueError("repository bootstrap produced no valid samples")

    def interval(values):
        ordered = sorted(values)
        return [ordered[math.floor(0.025 * (len(ordered) - 1))],
                ordered[math.ceil(0.975 * (len(ordered) - 1))]]

    return ({name: {"low": interval(values)[0], "high": interval(values)[1],
                    "valid_resamples": len(values)}
             for name, values in ap_samples.items()},
            {name: {"point": float(average_precision_score(
                         labels, scores_by_model[name]) -
                         average_precision_score(labels, scores_by_model["no_skill_constant"])),
                    "low": interval(values)[0], "high": interval(values)[1],
                    "valid_resamples": len(values)}
             for name, values in deltas.items()})


def _evaluate(rows, fold_map, scope):
    if len(rows) < N_SPLITS:
        raise ValueError(f"{scope} has too few pairs for grouped CV")
    scores, fold_details = _model_scores(rows, fold_map)
    labels = [row["label"] for row in rows]
    if len(set(labels)) < 2:
        raise ValueError(f"{scope} lacks both outcome classes")
    intervals, paired = _bootstrap(rows, scores)
    models = {}
    for name in MODEL_NAMES:
        result = _metric(labels, scores[name])
        result["average_precision_interval"] = intervals[name]
        if name != "no_skill_constant":
            result["paired_ap_difference_vs_no_skill"] = paired[name]
        models[name] = result
    return {
        "pairs": len(rows),
        "conflicts": sum(labels),
        "prevalence": sum(labels) / len(labels),
        "repositories": len({row["repo"] for row in rows}),
        "models": models,
        "folds": fold_details,
        "bootstrap": {"unit": "repository", "requested_resamples": N_BOOT,
                      "seed": BOOT_SEED},
    }


def _fold_subset_map(rows, fold_map, subset_indices):
    return {new_index: fold_map[original_index]
            for new_index, original_index in enumerate(subset_indices)}


def run(table_path=PRIVATE_TABLE, out_path=PUBLIC_OUT):
    table = _load_private_table(table_path)
    rows = _eligible_pairs(table)
    if not rows:
        raise ValueError("no eligible linked issue pairs")
    records, fold_map = _folds(rows)

    # The strict subset reuses the original fold assignment. It cannot move a
    # repository after eligibility is known.
    strict_indices = [i for i, row in enumerate(rows) if row["early_issue"]]
    strict_rows = [rows[i] for i in strict_indices]
    strict_fold_map = _fold_subset_map(rows, fold_map, strict_indices)

    artifact = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol": {
            "folds": N_SPLITS,
            "fold_seed": SEED,
            "grouping": "repository, issue task text also checked by leakage audit",
            "main_eligibility": "both linked issue sources are PR body; distinct issue IDs; distinct nonempty issue title/body text",
            "strict_sensitivity": "both issue creation timestamps precede the earlier PR creation timestamp",
            "feature_timing": "issue text and agent pairing metadata; PR titles only train transfer models on non-evaluation repositories",
            "candidate_selection": "fixed before run; no tuning or selection on evaluation folds",
            "bootstrap": {"unit": "repository", "resamples": N_BOOT, "seed": BOOT_SEED},
            "top_tail_budgets": [0.10, 0.20],
            "known_limit": "issue creation time does not prove fetched issue body was unchanged before coding",
        },
        "protocol_correction": {
            "after_initial_complete_run": True,
            "change": "added a constant no-skill score and tie-aware top-tail calculation; retained fold prevalence as a diagnostic",
            "reason": "fold-specific prevalence scores change across folds and distort pooled out-of-fold ranking metrics",
            "selection_or_tuning": False,
        },
        "table_sha256": table["table_sha256"],
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "retrospective_issue_text_validation": _evaluate(rows, fold_map, "main cohort"),
        "dispatch_time_metadata_sensitivity": _evaluate(strict_rows, strict_fold_map,
                                                          "strict cohort"),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    return artifact


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=PRIVATE_TABLE)
    parser.add_argument("--out", type=Path, default=PUBLIC_OUT)
    args = parser.parse_args(argv)
    artifact = run(args.table, args.out)
    for scope_key in ("retrospective_issue_text_validation",
                      "dispatch_time_metadata_sensitivity"):
        scope = artifact[scope_key]
        print(f"{scope_key}: n={scope['pairs']} conflicts={scope['conflicts']} "
              f"repos={scope['repositories']} prevalence={scope['prevalence']:.3f}")
        for name, result in scope["models"].items():
            ci = result["average_precision_interval"]
            print(f"  {name}: AP={result['average_precision']:.3f} "
                  f"[{ci['low']:.3f}, {ci['high']:.3f}] "
                  f"AUC={result['roc_auc']:.3f} "
                  f"P@10%={result['top_10_percent']['precision']:.3f} "
                  f"R@10%={result['top_10_percent']['recall']:.3f}")
    print(f"aggregate_output={args.out}")


if __name__ == "__main__":
    main()
