#!/usr/bin/env python3
"""Run the frozen semantic pre-start comparison with aggregate-only output."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import resource
import sys
import time
from pathlib import Path


for _name in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.collisionguard.semantic_prestart_embedding import (  # noqa: E402
    MAX_TOKENS,
    load_offline_encoder,
)


MODEL_TASK_A = (
    "Refactor request quota validation to reject duplicate requests "
    "before the handler runs."
)
MODEL_TASK_B = (
    "Update the rate limit middleware so repeated calls return a conflict "
    "response."
)
BOOTSTRAP_SEED = 20261201
MODEL_CANDIDATE = "dense_semantic_path_logistic"
MATCHED_CANDIDATE = "dense_path_logistic"
CANDIDATES = (
    "fold_prevalence",
    "lexical_tfidf_cosine",
    "path_overlap",
    "fixed_blend",
    MATCHED_CANDIDATE,
    MODEL_CANDIDATE,
)


class ExperimentError(RuntimeError):
    """Raised when the frozen cohort or candidate contract does not hold."""


def _load_prior_cli(baseline_code_root: Path | None):
    source_root = baseline_code_root or ROOT
    script_path = source_root / "scripts" / "prestart_learned_experiment.py"
    if not script_path.is_file():
        raise FileNotFoundError(
            "the safe prestart runner is missing; pass --baseline-code-root "
            "for the reviewed 139e50928 source"
        )
    spec = importlib.util.spec_from_file_location(
        "semantic_prestart_prior_cli", script_path
    )
    if spec is None or spec.loader is None:
        raise ExperimentError("cannot load the safe prestart runner")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.ROOT = ROOT
    baseline = sys.modules.get("collisionguard.prestart_learned")
    if baseline is None:
        raise ExperimentError("safe prestart module was not imported")
    return module, baseline


def _json_float(value):
    value = float(value)
    return value if math.isfinite(value) else None


def _roc_auc(baseline, labels, scores):
    if len(set(labels)) < 2:
        return float("nan")
    try:
        return float(baseline.roc_auc_score(labels, scores))
    except ValueError:
        return float("nan")


def _metric_summary(baseline, labels, scores):
    prevalence = sum(labels) / len(labels) if labels else 0.0
    ap = float(baseline.average_precision(labels, scores)) if labels else float("nan")
    auc = _roc_auc(baseline, labels, scores)
    return {
        "pairs": len(labels),
        "conflicts": sum(labels),
        "prevalence": prevalence,
        "average_precision": _json_float(ap),
        "ap_minus_prevalence": _json_float(ap - prevalence),
        "roc_auc": _json_float(auc),
        "flag_20_percent": baseline.expected_top_capture(labels, scores, 0.20),
    }


def _timing_summary(values):
    ordered = sorted(float(value) for value in values)

    def percentile(fraction):
        if not ordered:
            return None
        position = fraction * (len(ordered) - 1)
        low, high = math.floor(position), math.ceil(position)
        return ordered[low] + (ordered[high] - ordered[low]) * (position - low)

    return {
        "n": len(ordered),
        "p50_seconds": percentile(0.50),
        "p95_seconds": percentile(0.95),
        "max_seconds": ordered[-1] if ordered else None,
    }


def _paired_summary(baseline, labels, scores, repositories, n_boot, comparator):
    from evaltools.bootstrap import paired_difference

    ap_change = paired_difference(
        labels,
        scores[MODEL_CANDIDATE],
        scores[comparator],
        repositories,
        baseline.average_precision,
        n_boot=n_boot,
        seed=BOOTSTRAP_SEED,
    )
    auc_change = paired_difference(
        labels,
        scores[MODEL_CANDIDATE],
        scores[comparator],
        repositories,
        lambda y, s: _roc_auc(baseline, y, s),
        n_boot=n_boot,
        seed=BOOTSTRAP_SEED,
    )
    capture = lambda y, s: baseline.expected_top_capture(y, s, 0.20)[
        "expected_conflicts"
    ]
    capture_change = paired_difference(
        labels,
        scores[MODEL_CANDIDATE],
        scores[comparator],
        repositories,
        capture,
        n_boot=n_boot,
        seed=BOOTSTRAP_SEED,
    )
    return {
        "direction": f"{MODEL_CANDIDATE} minus {comparator}",
        "average_precision": ap_change,
        "roc_auc": auc_change,
        "expected_conflicts_at_20_percent": capture_change,
    }


def _scope_report(baseline, records, labels, scores, indices, n_boot):
    scoped_labels = [labels[records[index]["instance_id"]] for index in indices]
    repositories = [records[index]["repo"] for index in indices]
    scoped_scores = {
        name: [scores[name][index] for index in indices]
        for name in CANDIDATES
    }
    from evaltools.bootstrap import cluster_bootstrap

    metrics = {}
    for name in CANDIDATES:
        summary = _metric_summary(baseline, scoped_labels, scoped_scores[name])
        summary["average_precision_95_cluster_interval"] = cluster_bootstrap(
            scoped_labels, scoped_scores[name], repositories,
            baseline.average_precision, n_boot=n_boot, seed=BOOTSTRAP_SEED,
        )
        summary["roc_auc_95_cluster_interval"] = cluster_bootstrap(
            scoped_labels, scoped_scores[name], repositories,
            lambda y, s: _roc_auc(baseline, y, s),
            n_boot=n_boot, seed=BOOTSTRAP_SEED,
        )
        summary["ap_minus_prevalence_95_cluster_interval"] = (
            baseline._ap_minus_prevalence(
                scoped_labels, scoped_scores[name], repositories, n_boot,
                BOOTSTRAP_SEED,
            )
        )
        metrics[name] = summary

    paired = {}
    for name in (
        MATCHED_CANDIDATE, "path_overlap", "lexical_tfidf_cosine", "fixed_blend"
    ):
        if name == MODEL_CANDIDATE:
            continue
        paired[name] = _paired_summary(
            baseline, scoped_labels, scoped_scores, repositories, n_boot, name
        )
    random_flag_reference = baseline.expected_top_capture(
        scoped_labels, [0.0] * len(scoped_labels), 0.20
    )
    return {
        "cohort": {
            "pairs": len(indices),
            "conflicts": sum(scoped_labels),
            "repositories": len(set(repositories)),
            "prevalence": sum(scoped_labels) / len(scoped_labels),
        },
        "models": metrics,
        "random_20_percent_flag_reference": random_flag_reference,
        "paired_primary_differences": paired,
    }


def _row_score(prior, encoder, row, bundle, snapshot):
    path_row = prior.localize_pair(row["task_a"], row["task_b"], snapshot)
    scalar = prior.text_scalars(row["task_a"], row["task_b"])
    lexical = float(prior.text_cosine(bundle["text_encoder"], [row])[0])
    dense = prior.raw_dense([path_row], [scalar], [lexical])
    semantic = encoder.pair_features(row["task_a"], row["task_b"])[
        "semantic_cosine"
    ]
    dense_with_semantic = __import__("numpy").column_stack((dense, [semantic]))
    path_matrix = bundle["path_scaler"].transform(dense)
    semantic_matrix = bundle["semantic_scaler"].transform(dense_with_semantic)
    return {
        MATCHED_CANDIDATE: float(
            bundle["path_model"].predict_proba(path_matrix)[0, 1]
        ),
        MODEL_CANDIDATE: float(
            bundle["semantic_model"].predict_proba(semantic_matrix)[0, 1]
        ),
    }


def _snapshot_for_row(prior, row):
    if row.get("snapshot_kind") == "directory":
        return prior.SnapshotIndex.from_directory(row["snapshot_path"])
    return prior.SnapshotIndex.from_archive(
        row["snapshot_path"], row["snapshot_sha256"]
    )


def _inference_timings(prior, encoder, records, fold_map, bundles,
                       sample_size):
    strict_candidates = [
        index for index, row in enumerate(records) if row["strict"]
    ]
    ordered = sorted(
        strict_candidates,
        key=lambda index: hashlib.sha256(
            records[index]["instance_id"].encode("utf-8")
        ).hexdigest(),
    )[:min(sample_size, len(strict_candidates))]
    cold, warm = [], []
    for index in ordered:
        row = records[index]
        bundle = bundles[fold_map[index]]
        started = time.perf_counter()
        snapshot = _snapshot_for_row(prior, row)
        _row_score(prior, encoder, row, bundle, snapshot)
        cold.append(time.perf_counter() - started)

        started = time.perf_counter()
        _row_score(prior, encoder, row, bundle, snapshot)
        warm.append(time.perf_counter() - started)
    return {
        "scope": "fixed_strict_60_subset",
        "strict_pairs": len(strict_candidates),
        "sample_pairs": len(ordered),
        "cold_includes_archive_hash_extract_index_and_full_pair_score": (
            _timing_summary(cold)
        ),
        "warm_end_to_end_on_indexed_archive": _timing_summary(warm),
        "note": (
            "The ONNX session is initialized once and its load time is reported "
            "separately. Each fresh call constructs a new snapshot index and "
            "includes archive hash/extract/index work; the operating-system "
            "file cache may be warm because feature extraction preceded timing. "
            "Warm timing reuses only that indexed snapshot and recomputes path "
            "features, lexical cosine, semantic embeddings, scaling, and both "
            "dense predictions."
        ),
    }


def _run_experiment(args):
    run_started = time.perf_counter()
    prior_cli, baseline = _load_prior_cli(args.baseline_code_root)
    protocol = prior_cli.load_protocol(args.base_protocol)
    private = Path(args.private_root)
    verify_started = time.perf_counter()
    paths = prior_cli.verify_inputs(protocol, private)
    records, audit = baseline.load_dev_cohort(
        paths["private_table"], paths["sealed_split"],
        paths["stage_manifest"], require_snapshot=True,
    )
    input_verify_seconds = time.perf_counter() - verify_started
    expected_main = protocol["cohort"]["main"]["pairs"]
    if expected_main != 90 or len(records) != 90:
        raise ExperimentError("the frozen main cohort is not exactly 90 rows")
    strict_indices = [i for i, row in enumerate(records) if row["strict"]]
    if len(strict_indices) != 60:
        raise ExperimentError("the frozen strict subset is not exactly 60 rows")
    if len({row["repo"] for row in records}) != 90:
        raise ExperimentError("the frozen main cohort is not 90 repositories")

    encoder_started = time.perf_counter()
    encoder = load_offline_encoder(args.model_directory)
    model_load_seconds = time.perf_counter() - encoder_started
    localization_started = time.perf_counter()
    path_rows, scalars, localization = baseline.build_localization(records)
    localization_seconds = time.perf_counter() - localization_started
    semantic_started = time.perf_counter()
    semantic_cosines = []
    for index, row in enumerate(records):
        try:
            semantic_cosines.append(
                encoder.pair_features(row["task_a"], row["task_b"])[
                    "semantic_cosine"
                ]
            )
        except Exception as exc:
            raise ExperimentError(
                "semantic feature extraction failed before label access at "
                f"development row {index + 1}: {type(exc).__name__}"
            ) from exc
    semantic_seconds = time.perf_counter() - semantic_started

    # Attach labels only after dev filtering and all snapshot/model features.
    labels = baseline.attach_dev_labels(
        records, paths["private_table"], paths["sealed_split"]
    )
    if set(labels) != {row["instance_id"] for row in records}:
        raise ExperimentError("label join did not match the frozen dev rows")
    folds, fold_map = baseline.make_folds(records, labels, 5, 0)
    if len(folds) != 5 or set(fold_map) != set(range(len(records))):
        raise ExperimentError("prior five-fold assignment is incomplete")

    import numpy as np
    from sklearn.preprocessing import StandardScaler

    scores = {name: [None] * len(records) for name in CANDIDATES}
    fold_rows = []
    bundles = []
    crossval_started = time.perf_counter()
    for fold_number, (train_indices, test_indices) in enumerate(folds):
        train_rows = [records[i] for i in train_indices]
        test_rows = [records[i] for i in test_indices]
        y_train = [labels[row["instance_id"]] for row in train_rows]
        y_test = [labels[records[i]["instance_id"]] for i in test_indices]
        if len(set(y_train)) != 2:
            raise ExperimentError("a training fold lacks both classes")
        train_prevalence = sum(y_train) / len(y_train)
        for index in test_indices:
            scores["fold_prevalence"][index] = train_prevalence

        text_started = time.perf_counter()
        text_encoder = baseline.fit_text_encoder(train_rows)
        lexical_train = baseline.text_cosine(text_encoder, train_rows)
        lexical_test = baseline.text_cosine(text_encoder, test_rows)
        for index, value in zip(test_indices, lexical_test):
            value = float(value)
            scores["lexical_tfidf_cosine"][index] = value
            overlap = float(path_rows[index]["topk_weighted_overlap"])
            scores["path_overlap"][index] = overlap
            scores["fixed_blend"][index] = 0.5 * value + 0.5 * overlap

        x_path_train = baseline.raw_dense(
            [path_rows[i] for i in train_indices],
            [scalars[i] for i in train_indices],
            lexical_train,
        )
        x_path_test = baseline.raw_dense(
            [path_rows[i] for i in test_indices],
            [scalars[i] for i in test_indices],
            lexical_test,
        )
        path_scaler = StandardScaler().fit(x_path_train)
        x_path_train_scaled = path_scaler.transform(x_path_train)
        x_path_test_scaled = path_scaler.transform(x_path_test)

        x_semantic_train = np.column_stack((
            x_path_train, [semantic_cosines[i] for i in train_indices]
        ))
        x_semantic_test = np.column_stack((
            x_path_test, [semantic_cosines[i] for i in test_indices]
        ))
        semantic_scaler = StandardScaler().fit(x_semantic_train)
        x_semantic_train_scaled = semantic_scaler.transform(x_semantic_train)
        x_semantic_test_scaled = semantic_scaler.transform(x_semantic_test)

        path_model = baseline.fit_logistic(x_path_train_scaled, y_train)
        semantic_model = baseline.fit_logistic(x_semantic_train_scaled, y_train)
        path_predictions = path_model.predict_proba(x_path_test_scaled)[:, 1]
        semantic_predictions = semantic_model.predict_proba(
            x_semantic_test_scaled
        )[:, 1]
        for index, value in zip(test_indices, path_predictions):
            scores[MATCHED_CANDIDATE][index] = float(value)
        for index, value in zip(test_indices, semantic_predictions):
            scores[MODEL_CANDIDATE][index] = float(value)
        bundles.append({
            "text_encoder": text_encoder,
            "path_scaler": path_scaler,
            "semantic_scaler": semantic_scaler,
            "path_model": path_model,
            "semantic_model": semantic_model,
        })
        text_seconds = time.perf_counter() - text_started
        strict_test_indices = [i for i in test_indices if records[i]["strict"]]
        strict_test_labels = [labels[records[i]["instance_id"]]
                              for i in strict_test_indices]
        strict_fold_models = {
            name: _metric_summary(
                baseline, strict_test_labels,
                [scores[name][i] for i in strict_test_indices],
            )
            for name in CANDIDATES
        } if strict_test_indices else {}
        fold_rows.append({
            "fold": fold_number,
            "train_pairs": len(train_indices),
            "test_pairs": len(test_indices),
            "train_repositories": len({records[i]["repo"] for i in train_indices}),
            "test_repositories": len({records[i]["repo"] for i in test_indices}),
            "training_prevalence": train_prevalence,
            "test_prevalence": sum(y_test) / len(y_test),
            "strict_test_pairs": len(strict_test_indices),
            "strict_test_conflicts": sum(strict_test_labels),
            "strict_test_prevalence": (
                sum(strict_test_labels) / len(strict_test_labels)
                if strict_test_labels else None
            ),
            "models": {
                name: _metric_summary(
                    baseline, y_test, [scores[name][i] for i in test_indices]
                )
                for name in CANDIDATES
            },
            "strict_models": strict_fold_models,
            "feature_and_fit_seconds": text_seconds,
        })
    crossval_seconds = time.perf_counter() - crossval_started
    for name, values in scores.items():
        if any(value is None for value in values):
            raise ExperimentError(f"candidate {name} did not score all 90 rows")

    repositories_main = [row["repo"] for row in records]
    strict_set = set(strict_indices)
    strict_rows = [row for row in records if row["strict"]]
    labels_strict = [labels[row["instance_id"]] for row in strict_rows]
    metrics_started = time.perf_counter()
    main_report = _scope_report(
        baseline, records, labels, scores, list(range(len(records))), args.bootstrap
    )
    strict_report = _scope_report(
        baseline, records, labels, scores, sorted(strict_set), args.bootstrap
    )
    bootstrap_seconds = time.perf_counter() - metrics_started
    timing = _inference_timings(
        baseline, encoder, records, fold_map, bundles,
        args.timing_sample,
    )
    cold_p95 = timing["cold_includes_archive_hash_extract_index_and_full_pair_score"][
        "p95_seconds"
    ]
    warm_p95 = timing["warm_end_to_end_on_indexed_archive"]["p95_seconds"]
    feature_coverage = len(semantic_cosines) / len(records)
    result = {
        "schema": "semantic-prestart-dev-1",
        "status": "aggregate-only development comparison",
        "base_protocol_sha256": protocol["protocol_sha256"],
        "model": {
            "repo": "sentence-transformers/all-MiniLM-L6-v2",
            "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
            "onnx_sha256": "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
            "tokenizer_sha256": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
            "max_tokens": MAX_TOKENS,
            "embedding_dimension": 384,
            "provider": encoder.session.get_providers(),
            "threads": {"onnx_intra_op": 1, "onnx_inter_op": 1},
        },
        "prior_code_commit": "139e50928",
        "cohort_coverage": {
            "development_pairs": protocol["cohort"]["coverage"]["dev_pairs"],
            "development_pairs_with_ready_snapshot": protocol["cohort"][
                "coverage"]["dev_with_ready_snapshot"],
            "development_pairs_with_distinct_text": protocol["cohort"][
                "text_only_auxiliary"]["pairs"],
            "eligible_main_pairs": len(records),
            "eligible_main_repositories": len(set(repositories_main)),
            "main_pairs_per_development_pair": (
                len(records) / protocol["cohort"]["coverage"]["dev_pairs"]
            ),
            "main_pairs_per_ready_snapshot_pair": (
                len(records) / protocol["cohort"]["coverage"][
                    "dev_with_ready_snapshot"]
            ),
            "main_pairs_per_distinct_text_pair": (
                len(records) / protocol["cohort"]["text_only_auxiliary"]["pairs"]
            ),
            "eligibility_attrition": audit.get("dropped", {}),
            "semantic_feature_coverage": feature_coverage,
            "strict_pairs": len(strict_indices),
            "strict_pair_coverage": len(strict_indices) / len(records),
            "strict_main_pair_attrition": len(records) - len(strict_indices),
            "strict_semantic_feature_coverage": (
                len(strict_indices) / len(strict_indices) if strict_indices else 0.0
            ),
            "strict_conflicts": sum(labels_strict),
            "strict_repositories": len({row["repo"] for row in strict_rows}),
        },
        "fold_protocol": {
            "scheme": "prior repository/task grouped 5-fold",
            "seed": 0,
            "folds": fold_rows,
            "metric_note": (
                "Pooled OOF AP is primary. Within-fold AP/AUC and prevalence "
                "are diagnostics only; no candidate or metric was reselected."
            ),
        },
        "main_90": main_report,
        "strict_60": strict_report,
        "efficiency": {
            "input_verify_seconds": input_verify_seconds,
            "onnx_session_load_seconds": model_load_seconds,
            "archive_index_and_path_feature_seconds": localization_seconds,
            "archive_index_seconds_total": localization[
                "snapshot_seconds_total"],
            "path_localization_seconds_total": localization[
                "localize_seconds_total"],
            "source_files_indexed_total": localization["source_files_total"],
            "semantic_pair_feature_seconds": semantic_seconds,
            "semantic_pairs": len(semantic_cosines),
            "cross_validation_seconds": crossval_seconds,
            "paired_metrics_and_bootstrap_seconds": bootstrap_seconds,
            "inference_latency": timing,
            "cheap_target_checks": {
                "fresh_index_pair_p95_at_most_15_seconds": (
                    cold_p95 is not None and cold_p95 <= 15.0
                ),
                "warm_end_to_end_pair_p95_at_most_1_second": (
                    warm_p95 is not None and warm_p95 <= 1.0
                ),
                "process_count_one": True,
                "blas_thread_count_one": True,
            },
            "processes": 1,
            "blas_threads": 1,
            "peak_rss_kb": int(resource.getrusage(
                resource.RUSAGE_SELF).ru_maxrss),
            "total_seconds": time.perf_counter() - run_started,
        },
        "runtime_versions": {
            name: importlib.metadata.version(name)
            for name in (
                "onnxruntime", "tokenizers", "numpy", "scikit-learn",
                "scipy", "joblib", "threadpoolctl", "flatbuffers",
                "protobuf", "packaging", "narwhals",
            )
        },
        "limits": [
            "Development-only, retrospective evidence.",
            "The sealed test side was excluded before feature and label access.",
            "No row-level scores, features, pair IDs, repositories, or task text are stored.",
            "No minimum AP gain or sample-size gate is applied.",
        ],
    }
    return result


def _write_private_json(path: Path, document):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)


def _smoke(args):
    started = time.perf_counter()
    encoder = load_offline_encoder(args.model_directory)
    load_seconds = time.perf_counter() - started
    if encoder.session.get_providers() != ["CPUExecutionProvider"]:
        raise ExperimentError("synthetic smoke did not use CPUExecutionProvider")
    started = time.perf_counter()
    feature = encoder.pair_features(MODEL_TASK_A, MODEL_TASK_B)
    cold_seconds = time.perf_counter() - started
    warm = []
    for _ in range(10):
        started = time.perf_counter()
        encoder.pair_features(MODEL_TASK_A, MODEL_TASK_B)
        warm.append(time.perf_counter() - started)
    long_text = "repeated truncation probe " * 600
    token_count = len(encoder.tokenizer.encode(
        long_text, add_special_tokens=True).ids)
    vector = encoder.encode(long_text)
    if token_count != MAX_TOKENS or len(vector) != 384:
        raise ExperimentError("synthetic truncation or embedding shape check failed")
    summary = {
        "provider": encoder.session.get_providers(),
        "model_load_seconds": load_seconds,
        "synthetic_cold_pair_seconds": cold_seconds,
        "synthetic_warm_pair_seconds": _timing_summary(warm),
        "synthetic_semantic_cosine": feature["semantic_cosine"],
        "truncated_tokens": token_count,
        "embedding_dimension": len(vector),
    }
    print(json.dumps(summary, sort_keys=True))
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    smoke = sub.add_parser("smoke", help="real-model synthetic smoke only")
    smoke.add_argument("--model-directory", type=Path, required=True)
    experiment = sub.add_parser("experiment", help="run the fixed dev comparison")
    experiment.add_argument("--baseline-code-root", type=Path)
    experiment.add_argument("--base-protocol", type=Path, required=True)
    experiment.add_argument("--private-root", type=Path, required=True)
    experiment.add_argument("--model-directory", type=Path, required=True)
    experiment.add_argument("--out", type=Path, required=True)
    experiment.add_argument("--bootstrap", type=int, choices=(2000,), default=2000)
    experiment.add_argument("--timing-sample", type=int, choices=(20,), default=20)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "smoke":
        _smoke(args)
        return 0
    if args.bootstrap < 1 or args.timing_sample < 1:
        raise SystemExit("bootstrap and timing sample must be positive")
    result = _run_experiment(args)
    _write_private_json(args.out, result)
    print(json.dumps({
        "main_pairs": result["main_90"]["cohort"]["pairs"],
        "strict_pairs": result["strict_60"]["cohort"]["pairs"],
        "output": str(args.out),
        "elapsed_seconds": result["efficiency"]["total_seconds"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
