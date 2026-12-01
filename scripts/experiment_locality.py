"""Frozen locality experiment: repository-aware path retrieval and overlap.

The existing path-only predictor ranks files by character n-gram TF-IDF over
the task text and the repository tree, then scores a pair by exact Jaccard of
the two top-five file sets. This experiment keeps that method as a control and
tests one genuinely different, deterministic design.

The new design ranks paths by IDF-weighted word segments and exact identifier
anchors. A segment token that equals a task word is a normal match. A whole
directory or file stem that equals a task word is an anchor and gets an extra
unit of IDF weight. Pair scores use confidence-weighted Jaccard: each top-five
path counts with its retrieval score divided by that task's best score. The
second variant adds a shallow-directory fallback when no exact path is shared.
The fallback uses up to two leading directory components and halves the
directory overlap so that a shallow match never outranks an exact file match.

Everything is frozen before outcomes are examined:

- top five files for every method
- IDF ``log((N + 1) / (df + 1)) + 1``
- anchor weight 1.0 extra IDF unit
- fallback factor 0.5
- 1000 repository-clustered bootstrap draws, seed 0
- two new variants only, reported in full

The protocol uses the same 165 scored rows as
``file-predictor-strict-issue.json``: pairs where both PRs close a linked issue
whose creation timestamp precedes that PR. Task text is the linked issue title
and body for both sides. Changed paths are used only for evaluation, never as
features. The script also reports a stricter sensitivity subset where both
issue timestamps precede the first of the two PR creation timestamps, and an
actual-path Jaccard oracle as a reference ceiling.

Public output is aggregate only. It contains no paths, titles, bodies, raw
rows, repository names or instance IDs.

    python3 scripts/experiment_locality.py --self-check
    python3 scripts/experiment_locality.py \
        --deadline 2026-11-29T15:00:00Z \
        --log /tmp/opencode/locality-experiment.log
"""

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_natural_cohort import verify_table
from evaltools.bootstrap import cluster_bootstrap, paired_difference
from evaltools.metrics import average_precision, pr_auc_trapezoid
from file_predictor import predict_files_tfidf
from sklearn.metrics import roc_auc_score

PRIVATE = ROOT / "data/private/research/natural-cohort-2026-11"
TABLE = PRIVATE / "table.json"
REPO_DATA = PRIVATE / "repo-data.jsonl"
BASELINE_ARTIFACT = (
    ROOT / "data/natural-cohort-2026-11/file-predictor-strict-issue.json"
)
OUT = ROOT / "data/natural-cohort-2026-11/locality-experiment.json"

PROTOCOL_VERSION = "locality-experiment-1"
TOP_K = 5
ANCHOR_WEIGHT = 1.0
FALLBACK_FACTOR = 0.5
BOOTSTRAP = 1000
SEED = 0
CONFLICT_LABEL = "conflict"

CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
RETRIEVAL_METHODS = ("tfidf_exact", "idf_weighted", "idf_weighted_dir")


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def split_identifier(value):
    """Split an identifier or phrase into lowercase word pieces."""
    pieces = []
    for chunk in re.findall(r"[A-Za-z0-9]+", str(value)):
        for piece in CAMEL.findall(chunk):
            piece = piece.lower()
            if piece:
                pieces.append(piece)
    return pieces


def segment_stem(part):
    """Return the part before the last extension, keeping hidden names."""
    if part in ("", ".", ".."):
        return ""
    body = part[1:] if part.startswith(".") else part
    if "." in body:
        body = body.rsplit(".", 1)[0]
    return body


def path_terms(path):
    """Return word segments and exact whole-segment anchors for one path."""
    terms = set()
    anchors = set()
    for part in PurePosixPath(path).parts:
        stem = segment_stem(part)
        if not stem:
            continue
        for token in split_identifier(stem):
            if len(token) >= 2:
                terms.add(token)
        compact = re.sub(r"[^a-z0-9]+", "", stem.lower())
        if len(compact) >= 3 and not compact.isdigit():
            anchors.add(compact)
    return terms, anchors


def build_path_index(files):
    """Build word-segment documents and IDF weights for one repository tree."""
    documents = []
    frequency = Counter()
    for path in files:
        terms, anchors = path_terms(path)
        documents.append((path, terms, anchors))
        frequency.update(terms | anchors)
    total = len(files)
    idf = {
        token: math.log((total + 1) / (count + 1)) + 1.0
        for token, count in frequency.items()
    }
    return documents, idf


def task_terms(text):
    return {token for token in split_identifier(text) if len(token) >= 2}


def rank_locality(text, documents, idf, top_k=TOP_K):
    """Rank files by IDF-weighted segment matches plus exact anchors."""
    terms = task_terms(text)
    if not documents or not terms:
        ranked = [(path, 0.0) for path, _, _ in documents]
        ranked.sort(key=lambda item: item[0])
        return ranked[:top_k]

    scored = []
    for path, path_words, anchors in documents:
        base = sum(idf[token] for token in (terms & path_words))
        anchor = sum(idf[token] for token in (terms & anchors))
        scored.append((path, base + ANCHOR_WEIGHT * anchor))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:top_k]


def confidence(ranked):
    """Scale a top-five list so its best file has confidence one."""
    if not ranked:
        return []
    best = max(score for _, score in ranked)
    if best <= 0:
        return [(path, 0.0) for path, _ in ranked]
    return [(path, score / best) for path, score in ranked]


def weighted_jaccard(first, second):
    """Jaccard with confidence mass instead of set membership."""
    left = dict(first)
    right = dict(second)
    shared = set(left) & set(right)
    shared_mass = sum(min(left[path], right[path]) for path in shared)
    left_mass = sum(left.values())
    right_mass = sum(right.values())
    denominator = left_mass + right_mass - shared_mass
    return shared_mass / denominator if denominator > 0 else 0.0


def shallow_directory(path):
    """Return at most two leading directory components, or '.' at the root."""
    parent = PurePosixPath(path).parent
    parts = [part for part in parent.parts if part not in ("", ".")]
    if not parts:
        return "."
    return "/".join(parts[:2])


def directory_confidence(ranked):
    """Keep the strongest confidence per shallow directory."""
    best = {}
    for path, score in ranked:
        directory = shallow_directory(path)
        best[directory] = max(best.get(directory, 0.0), score)
    return best


def jaccard(first, second):
    first, second = set(first), set(second)
    union = first | second
    return len(first & second) / len(union) if union else 0.0


def recall(predicted, actual):
    actual = set(actual)
    return len(set(predicted) & actual) / len(actual) if actual else 0.0


def recall_available(predicted, actual, tree):
    available = set(actual) & set(tree)
    return len(set(predicted) & available) / len(available) if available else 0.0


def safe_auc(labels, scores):
    if len(set(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def issue_task(pair, side):
    title = pair.get("issue_title_" + side) or ""
    body = pair.get("issue_body_" + side) or ""
    return (title + "\n\n" + body).strip()


def both_issue_before_first_pr(pair):
    """Both linked issues predate the earlier of the two PR openings."""
    times = (
        pair.get("issue_created_a"),
        pair.get("issue_created_b"),
        pair.get("created_a"),
        pair.get("created_b"),
    )
    if any(value is None for value in times):
        return False
    first_pr = min(times[2], times[3])
    return times[0] < first_pr and times[1] < first_pr


def load_repo_rows(path, wanted):
    """Stream the private cache, keeping the last row per wanted pair."""
    rows = {}
    seen = 0
    duplicates = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            instance_id = row.get("instance_id")
            if instance_id not in wanted:
                continue
            seen += 1
            if instance_id in rows:
                duplicates += 1
            rows[instance_id] = row
    return rows, seen, duplicates


def method_record(score, predicted_a, predicted_b, scores_a, scores_b,
                  changed_a, changed_b, tree, conflict_paths):
    changed_set_a = set(changed_a)
    changed_set_b = set(changed_b)
    record = {
        "score": score,
        "recall_a": recall(predicted_a, changed_a),
        "recall_b": recall(predicted_b, changed_b),
        "recall_available_a": recall_available(predicted_a, changed_a, tree),
        "recall_available_b": recall_available(predicted_b, changed_b, tree),
        "silent_a": (len(set(predicted_a) & changed_set_a) == 0)
        if changed_set_a else None,
        "silent_b": (len(set(predicted_b) & changed_set_b) == 0)
        if changed_set_b else None,
        "zero_a": all(value <= 0 for value in scores_a) if scores_a else True,
        "zero_b": all(value <= 0 for value in scores_b) if scores_b else True,
        "conflict_path_recall": None,
        "conflict_intersection_recall": None,
    }
    conflict_set = set(conflict_paths)
    if conflict_set:
        union_hits = (set(predicted_a) | set(predicted_b)) & conflict_set
        shared_hits = (set(predicted_a) & set(predicted_b)) & conflict_set
        record["conflict_path_recall"] = len(union_hits) / len(conflict_set)
        record["conflict_intersection_recall"] = (
            len(shared_hits) / len(conflict_set)
        )
    return record


def pair_row(pair, data):
    files = list(data.get("tree_paths") or [])
    tree = set(files)
    task_a = issue_task(pair, "a")
    task_b = issue_task(pair, "b")
    if not task_a or not task_b:
        raise ValueError("selected row has empty issue task text")

    changed_a = [row["path"] for row in (data.get("files_a") or [])]
    changed_b = [row["path"] for row in (data.get("files_b") or [])]
    conflict_paths = [
        path for path in (pair.get("conflict_paths") or []) if path
    ]

    baseline_a = predict_files_tfidf(task_a, files, top_k=TOP_K)
    baseline_b = predict_files_tfidf(task_b, files, top_k=TOP_K)
    baseline_pred_a = [path for path, _ in baseline_a]
    baseline_pred_b = [path for path, _ in baseline_b]

    documents, idf = build_path_index(files)
    local_a = rank_locality(task_a, documents, idf)
    local_b = rank_locality(task_b, documents, idf)
    local_pred_a = [path for path, _ in local_a]
    local_pred_b = [path for path, _ in local_b]
    local_conf_a = confidence(local_a)
    local_conf_b = confidence(local_b)
    local_score = weighted_jaccard(local_conf_a, local_conf_b)
    directory_score = weighted_jaccard(
        directory_confidence(local_conf_a),
        directory_confidence(local_conf_b),
    )
    fallback_score = (
        local_score
        if local_score > 0
        else FALLBACK_FACTOR * directory_score
    )

    methods = {
        "tfidf_exact": method_record(
            jaccard(baseline_pred_a, baseline_pred_b),
            baseline_pred_a,
            baseline_pred_b,
            [score for _, score in baseline_a],
            [score for _, score in baseline_b],
            changed_a,
            changed_b,
            tree,
            conflict_paths,
        ),
        "idf_weighted": method_record(
            local_score,
            local_pred_a,
            local_pred_b,
            [score for _, score in local_a],
            [score for _, score in local_b],
            changed_a,
            changed_b,
            tree,
            conflict_paths,
        ),
        "idf_weighted_dir": method_record(
            fallback_score,
            local_pred_a,
            local_pred_b,
            [score for _, score in local_a],
            [score for _, score in local_b],
            changed_a,
            changed_b,
            tree,
            conflict_paths,
        ),
    }
    coverage_a = (
        len(set(changed_a) & tree) / len(changed_a) if changed_a else 0.0
    )
    coverage_b = (
        len(set(changed_b) & tree) / len(changed_b) if changed_b else 0.0
    )
    return {
        "instance_id": pair["instance_id"],
        "repo": pair["repo"],
        "label": pair["label"],
        "strict2": both_issue_before_first_pr(pair),
        "coverage_mean": (coverage_a + coverage_b) / 2,
        "methods": methods,
        "actual_path_oracle": {"score": jaccard(changed_a, changed_b)},
    }


def scores_for(rows, method):
    if method == "actual_path_oracle":
        return [row["actual_path_oracle"]["score"] for row in rows]
    return [row["methods"][method]["score"] for row in rows]


def method_metrics(rows, method):
    labels = [1 if row["label"] == CONFLICT_LABEL else 0 for row in rows]
    scores = scores_for(rows, method)
    clusters = [row["repo"] for row in rows]
    ap = average_precision(labels, scores)
    auc = safe_auc(labels, scores)
    return {
        "ap": ap,
        "auc": auc,
        "pr_auc": pr_auc_trapezoid(labels, scores),
        "ap_lift_over_prevalence": (
            ap - sum(labels) / len(labels) if labels else None
        ),
        "score_mean": mean(scores),
        "score_nonzero_rate": (
            sum(1 for score in scores if score > 0) / len(scores)
            if scores else None
        ),
        "ap_interval": cluster_bootstrap(
            labels, scores, clusters, average_precision, BOOTSTRAP, SEED
        ),
        "auc_interval": cluster_bootstrap(
            labels, scores, clusters, safe_auc, BOOTSTRAP, SEED
        ),
    }


def retrieval_metrics(rows, method):
    records = [row["methods"][method] for row in rows]
    out = method_metrics(rows, method)
    out.update({
        "footprint_recall_mean": mean(
            [value for record in records
             for value in (record["recall_a"], record["recall_b"])]
        ),
        "footprint_recall_available_mean": mean(
            [value for record in records
             for value in (record["recall_available_a"],
                           record["recall_available_b"])]
        ),
        "conflict_path_recall_mean": mean(
            [record["conflict_path_recall"] for record in records]
        ),
        "conflict_intersection_recall_mean": mean(
            [record["conflict_intersection_recall"] for record in records]
        ),
    })
    return out


def silent_metrics(rows, method):
    records = [row["methods"][method] for row in rows]
    tasks_with_footprint = 0
    tasks_silent = 0
    tasks_zero = 0
    pairs_with_footprint = 0
    pairs_any_silent = 0
    pairs_both_silent = 0
    pairs_zero = 0
    conflicts = 0
    conflict_zero_overlap = 0
    conflict_any_silent = 0
    conflict_both_silent = 0

    for row, record in zip(rows, records):
        has_a = record["silent_a"] is not None
        has_b = record["silent_b"] is not None
        if has_a:
            tasks_with_footprint += 1
            tasks_silent += int(record["silent_a"])
        if has_b:
            tasks_with_footprint += 1
            tasks_silent += int(record["silent_b"])
        tasks_zero += int(record["zero_a"]) + int(record["zero_b"])

        if has_a or has_b:
            pairs_with_footprint += 1
            any_silent = ((record["silent_a"] is True)
                          or (record["silent_b"] is True))
            both_silent = ((record["silent_a"] is True)
                           and (record["silent_b"] is True))
            pairs_any_silent += int(any_silent)
            pairs_both_silent += int(both_silent)
            if row["label"] == CONFLICT_LABEL:
                conflict_any_silent += int(any_silent)
                conflict_both_silent += int(both_silent)
        if record["zero_a"] and record["zero_b"]:
            pairs_zero += 1
        if row["label"] == CONFLICT_LABEL:
            conflicts += 1
            conflict_zero_overlap += int(record["score"] == 0)

    return {
        "tasks_with_changed_footprint": tasks_with_footprint,
        "tasks_without_relevant_hit": tasks_silent,
        "task_silent_rate": (
            tasks_silent / tasks_with_footprint
            if tasks_with_footprint else None
        ),
        "tasks_with_zero_score_list": tasks_zero,
        "task_zero_score_rate": (
            tasks_zero / (2 * len(rows)) if rows else None
        ),
        "pairs_with_footprint": pairs_with_footprint,
        "pairs_with_any_task_without_relevant_hit": pairs_any_silent,
        "pair_any_silent_rate": (
            pairs_any_silent / pairs_with_footprint
            if pairs_with_footprint else None
        ),
        "pairs_with_both_tasks_without_relevant_hit": pairs_both_silent,
        "pair_both_silent_rate": (
            pairs_both_silent / pairs_with_footprint
            if pairs_with_footprint else None
        ),
        "pairs_with_zero_score_lists": pairs_zero,
        "conflict_pairs": conflicts,
        "conflict_pairs_with_zero_overlap": conflict_zero_overlap,
        "conflict_pairs_with_any_task_without_relevant_hit": (
            conflict_any_silent
        ),
        "conflict_pairs_with_both_tasks_without_relevant_hit": (
            conflict_both_silent
        ),
    }


def summarize(rows):
    labels = [1 if row["label"] == CONFLICT_LABEL else 0 for row in rows]
    clusters = [row["repo"] for row in rows]
    out = {
        "pairs": len(rows),
        "conflicts": sum(labels),
        "prevalence": sum(labels) / len(labels) if labels else None,
        "repositories": len(set(clusters)),
        "methods": {},
        "paired_vs_tfidf_exact": {},
        "silent_failure": {},
    }
    out["mean_changed_path_coverage"] = mean(
        [row["coverage_mean"] for row in rows]
    )

    for method in RETRIEVAL_METHODS:
        out["methods"][method] = retrieval_metrics(rows, method)
        out["silent_failure"][method] = silent_metrics(rows, method)
    out["methods"]["actual_path_oracle"] = method_metrics(
        rows, "actual_path_oracle"
    )
    out["methods"]["actual_path_oracle"]["note"] = (
        "Jaccard of the two actual changed-path sets. Reference ceiling for "
        "path-overlap scoring, not a deployable method."
    )

    baseline_scores = scores_for(rows, "tfidf_exact")
    for method in ("idf_weighted", "idf_weighted_dir"):
        out["paired_vs_tfidf_exact"][method] = {
            "ap": paired_difference(
                labels, scores_for(rows, method), baseline_scores, clusters,
                average_precision, BOOTSTRAP, SEED,
            ),
            "auc": paired_difference(
                labels, scores_for(rows, method), baseline_scores, clusters,
                safe_auc, BOOTSTRAP, SEED,
            ),
        }
    out["paired_vs_tfidf_exact"]["idf_weighted_dir_vs_idf_weighted"] = {
        "ap": paired_difference(
            labels,
            scores_for(rows, "idf_weighted_dir"),
            scores_for(rows, "idf_weighted"),
            clusters,
            average_precision,
            BOOTSTRAP,
            SEED,
        ),
        "auc": paired_difference(
            labels,
            scores_for(rows, "idf_weighted_dir"),
            scores_for(rows, "idf_weighted"),
            clusters,
            safe_auc,
            BOOTSTRAP,
            SEED,
        ),
    }
    return out


def baseline_reproduction(computed, artifact):
    pairs = [
        ("ap", "predicted_overlap_ap"),
        ("auc", "predicted_overlap_auc"),
        ("footprint_recall_mean", "mean_recall_at_k"),
        ("footprint_recall_available_mean",
         "mean_recall_at_k_available_paths"),
        ("conflict_path_recall_mean", "mean_conflict_path_recall"),
        ("conflict_intersection_recall_mean",
         "mean_conflict_intersection_recall"),
    ]
    values = {}
    matches = True
    for computed_key, artifact_key in pairs:
        computed_value = computed[computed_key]
        artifact_value = artifact.get(artifact_key)
        difference = (
            abs(computed_value - artifact_value)
            if computed_value is not None and artifact_value is not None
            else None
        )
        if difference is None or difference > 1e-9:
            matches = False
        values[computed_key] = {
            "computed": computed_value,
            "artifact": artifact_value,
            "absolute_difference": difference,
        }
    return {
        "artifact": BASELINE_ARTIFACT.name,
        "fields": values,
        "matches": matches,
        "tolerance": 1e-9,
    }


def self_check():
    files = [
        "src/auth/user_service.py",
        "src/billing/invoice.py",
        "tests/test_auth.py",
    ]
    documents, idf = build_path_index(files)
    ranked = rank_locality("Fix authentication in auth service", documents, idf)
    assert ranked[0][0] == "src/auth/user_service.py"
    assert len(ranked) == 3
    assert confidence([("a", 2.0), ("b", 1.0)]) == [("a", 1.0), ("b", 0.5)]
    assert weighted_jaccard([("a", 1.0)], [("a", 0.5)]) == 0.5
    assert weighted_jaccard([("a", 1.0)], [("b", 1.0)]) == 0.0
    assert shallow_directory("src/auth/models/user.py") == "src/auth"
    assert shallow_directory("README.md") == "."
    terms, anchors = path_terms("src/auth/user_service.py")
    assert {"auth", "user", "service"} <= terms
    assert "userservice" in anchors
    baseline = predict_files_tfidf("Fix auth service", files, top_k=2)
    assert len(baseline) == 2
    assert baseline == predict_files_tfidf("Fix auth service", files, top_k=2)
    print("self-check ok")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--deadline", default=None)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)

    if args.self_check:
        self_check()
        return

    started = time.time()
    owner = os.environ.get("USER", "unknown")
    start_iso = now_iso()
    log_handle = None
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        log_handle = args.log.open("a", encoding="utf-8")

    def log(message):
        print(message, flush=True)
        if log_handle:
            log_handle.write(message + "\n")
            log_handle.flush()

    log("protocol=" + PROTOCOL_VERSION)
    log("owner=" + owner)
    log("pid=" + str(os.getpid()))
    log("start=" + start_iso)
    log("deadline=" + (args.deadline or "unset"))
    log("checkpoint=" + str(args.out))
    log("command=" + " ".join(sys.argv))

    artifact = json.loads(BASELINE_ARTIFACT.read_text(encoding="utf-8"))
    selected_ids = {row["instance_id"] for row in artifact["per_pair"]}
    table = json.loads(TABLE.read_text(encoding="utf-8"))
    verify_table(table)
    pairs = {pair["instance_id"]: pair for pair in table["pairs"]}
    missing_pairs = selected_ids - set(pairs)
    if missing_pairs:
        raise ValueError(
            f"{len(missing_pairs)} selected pairs are absent from the table"
        )
    log(f"selected_pairs={len(selected_ids)}")

    repo_rows, seen, duplicates = load_repo_rows(REPO_DATA, selected_ids)
    missing_rows = selected_ids - set(repo_rows)
    if missing_rows:
        raise ValueError(
            f"{len(missing_rows)} selected pairs are absent from repo-data"
        )
    log(
        "repo_rows_seen={} unique={} duplicate_rows_last_wins={}".format(
            seen, len(repo_rows), duplicates
        )
    )

    rows = []
    for index, instance_id in enumerate(sorted(selected_ids), 1):
        rows.append(pair_row(pairs[instance_id], repo_rows[instance_id]))
        if index % 25 == 0:
            log(f"progress={index}/{len(selected_ids)}")

    strict_rows = [row for row in rows if row["strict2"]]
    log(
        "scored={} conflicts={} strict_before_first_pr={} strict_conflicts={}"
        .format(
            len(rows),
            sum(1 for row in rows if row["label"] == CONFLICT_LABEL),
            len(strict_rows),
            sum(1 for row in strict_rows if row["label"] == CONFLICT_LABEL),
        )
    )

    summary = summarize(rows)
    sensitivity = summarize(strict_rows) if strict_rows else None
    reproduction = baseline_reproduction(
        summary["methods"]["tfidf_exact"], artifact
    )

    output = {
        "protocol_version": PROTOCOL_VERSION,
        "generated_at": now_iso(),
        "table_sha256": table.get("table_sha256"),
        "cohort": {
            "name": "strict-linked-issue-scored-rows",
            "source": BASELINE_ARTIFACT.name,
            "pairs": len(rows),
            "conflicts": summary["conflicts"],
            "repositories": summary["repositories"],
            "prevalence": summary["prevalence"],
            "task_text": "linked issue title and body",
            "changed_paths_used_as_features": False,
        },
        "frozen": {
            "top_k": TOP_K,
            "idf": "log((N + 1) / (df + 1)) + 1",
            "anchor_weight": ANCHOR_WEIGHT,
            "fallback_factor": FALLBACK_FACTOR,
            "fallback_directory_depth": 2,
            "confidence": "retrieval score divided by that task's best score",
            "overlap": "confidence-weighted Jaccard",
            "bootstrap_draws": BOOTSTRAP,
            "bootstrap_seed": SEED,
            "bootstrap_unit": "repository",
            "control": "tfidf_exact",
            "new_variants": ["idf_weighted", "idf_weighted_dir"],
        },
        "methods": summary["methods"],
        "paired_vs_tfidf_exact": summary["paired_vs_tfidf_exact"],
        "silent_failure": summary["silent_failure"],
        "mean_changed_path_coverage": summary["mean_changed_path_coverage"],
        "sensitivity_both_issues_before_first_pr": sensitivity,
        "baseline_reproduction": reproduction,
        "data_checks": {
            "selected_pairs": len(selected_ids),
            "repo_rows_seen": seen,
            "duplicate_rows_last_wins": duplicates,
            "scored_pairs": len(rows),
            "strict_sensitivity_pairs": len(strict_rows),
        },
        "limits": [
            "The 165 rows are the scored strict-issue subset of an existing "
            "artifact, so this is a reanalysis of a small, selected cohort, "
            "not a new sample.",
            "Only 24 rows are conflicts, so AP and AUC intervals are wide.",
            "Task text is the linked issue title and body. Issue bodies can "
            "name paths, which favors every lexical method equally.",
            "Repository trees come from the common base recorded in the "
            "private cache; later base drift is not modeled.",
            "Changed-path lists can be truncated at the source limit; the "
            "scored rows exclude flagged truncations but not all coverage loss.",
            "The two new variants were frozen before outcomes. No weights "
            "were tuned after seeing them, and both are reported.",
            "The actual-path oracle uses changed files and is not deployable.",
            "Silent failure counts a task when none of its top-five predicted "
            "paths is among its changed paths, excluding tasks with an empty "
            "changed set.",
            "This is a local, single-process experiment. It makes no claim "
            "about production accuracy or other cohorts.",
        ],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.out)

    log(
        "baseline_matches_artifact={} ap={:.4f} auc={:.4f} recall={:.4f}"
        .format(
            reproduction["matches"],
            summary["methods"]["tfidf_exact"]["ap"],
            summary["methods"]["tfidf_exact"]["auc"],
            summary["methods"]["tfidf_exact"]["footprint_recall_mean"],
        )
    )
    for method in ("idf_weighted", "idf_weighted_dir"):
        metrics = summary["methods"][method]
        log(
            "{} ap={:.4f} auc={:.4f} recall={:.4f} silent_tasks={}".format(
                method,
                metrics["ap"],
                metrics["auc"],
                metrics["footprint_recall_mean"],
                summary["silent_failure"][method][
                    "tasks_without_relevant_hit"
                ],
            )
        )
    log(
        "oracle ap={:.4f} auc={:.4f}".format(
            summary["methods"]["actual_path_oracle"]["ap"],
            summary["methods"]["actual_path_oracle"]["auc"],
        )
    )
    log(
        "finish={} elapsed_seconds={:.1f} wrote={}".format(
            now_iso(), time.time() - started, args.out
        )
    )
    if log_handle:
        log_handle.close()


if __name__ == "__main__":
    main()
