#!/usr/bin/env python3
"""Development-only training, evaluation and scoring for the prestart model.

The four commands are fixed before fitting:

    python scripts/prestart_learned_experiment.py smoke
    python scripts/prestart_learned_experiment.py experiment \
        --out data/natural-cohort-2026-11/prestart-learned-experiment.json
    python scripts/prestart_learned_experiment.py train \
        --out models/collisionguard-prestart-dev-v1.joblib
    python scripts/prestart_learned_experiment.py score \
        --model models/collisionguard-prestart-dev-v1.joblib \
        --text-a "Fix login token" --text-b "Update login tests" \
        --repo /path/to/base/checkout

Only canonical sealed development IDs are materialized with labels. The
sealed test side is never scored. Outputs are aggregate only.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from collisionguard.prestart_learned import (  # noqa: E402
    DEFAULT_MODEL,
    DEFAULT_PROTOCOL,
    TRUSTED_JOBLIB_CAVEAT,
    PrestartModel,
    GuardError,
    ProtocolError,
    SnapshotError,
    attach_dev_labels,
    build_localization,
    fit_final_model,
    load_dev_cohort,
    load_protocol,
    quantiles_from_scores,
    run_cross_validation,
    run_pipeline,
    run_text_only,
    sha256_file,
    smoke,
)
from evaltools.metrics import average_precision  # noqa: E402
from evaltools.bootstrap import cluster_bootstrap  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

PRIVATE_PREFIX = "data/private/"


def private_root(value=None) -> Path:
    if value:
        return Path(value)
    configured = os.environ.get("COLLISIONGUARD_PRIVATE_ROOT")
    if configured:
        return Path(configured)
    return Path("/home/satyal/cse-572/Project/data/private")


def resolve_input(relative: str, private: Path) -> Path:
    local = ROOT / relative
    if local.exists():
        return local
    if relative.startswith(PRIVATE_PREFIX):
        candidate = private / relative[len(PRIVATE_PREFIX):]
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"pinned input is unavailable: {relative}")


def verify_inputs(protocol: dict, private: Path) -> dict[str, Path]:
    paths = {}
    for key in ("sealed_split", "private_table", "stage_manifest"):
        relative = protocol["inputs"][f"{key}_path"]
        path = resolve_input(relative, private)
        expected = protocol["inputs"][f"{key}_sha256"]
        actual = sha256_file(path)
        if actual != expected:
            raise ProtocolError(
                f"{key} changed since the prestart protocol was frozen")
        paths[key] = path
    return paths


def check_cohort(protocol: dict, records, labels, scope: str) -> dict:
    expected = protocol["cohort"][scope]
    conflicts = sum(labels[row["instance_id"]] for row in records)
    actual = {
        "pairs": len(records),
        "repositories": len({row["repo"] for row in records}),
        "conflicts": conflicts,
        "prevalence": conflicts / len(records),
    }
    for key in ("pairs", "repositories", "conflicts"):
        if actual[key] != expected[key]:
            raise ProtocolError(
                f"{scope} {key} changed: protocol {expected[key]}, "
                f"observed {actual[key]}")
    return actual


def _load(protocol: dict, private: Path, require_snapshot: bool = True):
    paths = verify_inputs(protocol, private)
    records, audit = load_dev_cohort(
        paths["private_table"], paths["sealed_split"],
        paths["stage_manifest"], require_snapshot=require_snapshot)
    audit["stage_manifest_sha256"] = protocol["inputs"][
        "stage_manifest_sha256"]
    labels = attach_dev_labels(
        records, paths["private_table"], paths["sealed_split"])
    return records, labels, audit, paths


def command_experiment(args) -> int:
    protocol = load_protocol(args.protocol)
    private = private_root(args.private_root)
    records, labels, audit, _paths = _load(protocol, private, True)
    cohort = check_cohort(protocol, records, labels, "main")
    strict_records = [row for row in records if row["strict"]]
    strict_expected = protocol["cohort"]["strict_sensitivity"]
    if len(strict_records) != strict_expected["pairs"] or sum(
            labels[row["instance_id"]] for row in strict_records) != strict_expected[
            "conflicts"]:
        raise ProtocolError("strict sensitivity cohort changed")
    result = run_pipeline(records, labels, protocol, audit,
                          n_boot=args.bootstrap)
    result["cohort"] = cohort
    result["audit"] = audit
    result["coverage"] = {
        "scored_rows": len(records),
        "dev_pairs": protocol["cohort"]["coverage"]["dev_pairs"],
        "main_of_dev": len(records) / protocol["cohort"]["coverage"]["dev_pairs"],
        "main_of_dev_issue_text_pairs": (
            len(records) / protocol["cohort"]["text_only_auxiliary"]["pairs"]),
        "ready_snapshot_dev_pairs": protocol["cohort"]["coverage"][
            "dev_with_ready_snapshot"],
        "scoring_coverage": 1.0,
    }
    result["script_sha256"] = sha256_file(Path(__file__))

    text_records, text_labels, text_audit, _ = _load(
        protocol, private, require_snapshot=False)
    text_cohort = check_cohort(
        protocol, text_records, text_labels, "text_only_auxiliary")
    text_result = run_text_only(text_records, text_labels,
                                n_boot=args.bootstrap, seed=0)
    text_result["cohort"] = text_cohort
    strict_text = [row for row in text_records if row["strict"]]
    if len(strict_text) != protocol["cohort"]["text_only_strict_auxiliary"][
            "pairs"] or sum(text_labels[row["instance_id"]]
                            for row in strict_text) != protocol["cohort"][
            "text_only_strict_auxiliary"]["conflicts"]:
        raise ProtocolError("text-only strict auxiliary cohort changed")
    text_result["strict_sensitivity"] = run_text_only(
        strict_text, text_labels, n_boot=max(200, args.bootstrap // 2),
        seed=0)
    result["text_only_auxiliary"] = text_result
    result["text_only_audit"] = text_audit

    result["protocol"] = {
        "path": str(Path(args.protocol)),
        "sha256": protocol["protocol_sha256"],
        "version": protocol["protocol_version"],
        "gates": protocol["gates"],
        "correction": protocol.get("protocol_correction"),
        "evidence_scope": protocol["evidence_scope"],
    }
    result["commands"] = {
        "smoke": "python scripts/prestart_learned_experiment.py smoke",
        "experiment": ("python scripts/prestart_learned_experiment.py "
                       "experiment --out "
                       "data/natural-cohort-2026-11/"
                       "prestart-learned-experiment.json"),
        "train": ("python scripts/prestart_learned_experiment.py train "
                  "--out models/collisionguard-prestart-dev-v1.joblib"),
        "score": ("python scripts/prestart_learned_experiment.py score "
                  "--model models/collisionguard-prestart-dev-v1.joblib "
                  "--text-a FILE --text-b FILE --repo DIR"),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    _print_summary(result)
    print(f"aggregate_output={out}")
    return 0


def command_train(args) -> int:
    protocol = load_protocol(args.protocol)
    private = private_root(args.private_root)
    records, labels, audit, _paths = _load(protocol, private, True)
    check_cohort(protocol, records, labels, "main")
    path_rows, scalars, _localization = build_localization(records)
    scores, folds, _fit_seconds = run_cross_validation(
        records, labels, path_rows, scalars)
    primary = scores["primary_text_path_logistic"]
    y = [labels[row["instance_id"]] for row in records]
    clusters = [row["repo"] for row in records]
    cv_metrics = {
        "average_precision": float(average_precision(y, primary)),
        "average_precision_interval": cluster_bootstrap(
            y, primary, clusters, average_precision, 2000, 20261201),
        "roc_auc": float(roc_auc_score(y, primary)),
        "folds": len(folds),
        "cohort": {"pairs": len(records), "conflicts": sum(y),
                   "repositories": len(set(clusters))},
    }
    model = fit_final_model(
        records, labels, path_rows, scalars,
        quantiles_from_scores(primary), protocol, audit)
    model.metadata["cv_metrics"] = cv_metrics
    path = model.save(args.out)
    digest = sha256_file(path)
    sidecar = {
        "artifact": str(path),
        "artifact_sha256": digest,
        "artifact_bytes": path.stat().st_size,
        "format": model.metadata.get("model"),
        "protocol_sha256": protocol["protocol_sha256"],
        "cohort": model.metadata["cohort"],
        "cv_metrics": cv_metrics,
        "privacy": model.metadata["privacy"],
        "score_quantiles": model.score_quantiles,
        "row_scores_stored": False,
        "trusted_joblib_caveat": model.metadata.get(
            "trusted_joblib_caveat"),
    }
    sidecar_path = path.with_suffix(".json")
    sidecar_path.write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")
    print(json.dumps(sidecar, indent=2, sort_keys=True))
    return 0


def _read_text(value: str | None, path: str | None, label: str) -> str:
    if value and path:
        raise SystemExit(f"pass only one of --text-{label} and --{label}")
    if path:
        return Path(path).read_text(encoding="utf-8")
    if value:
        return value
    raise SystemExit(f"missing --text-{label} or --{label}")


def command_score(args) -> int:
    model = PrestartModel.load(args.model)
    task_a = _read_text(args.text_a, args.a, "a")
    task_b = _read_text(args.text_b, args.b, "b")
    if args.repo:
        snapshot = args.repo
    elif args.snapshot:
        if not args.snapshot_sha256:
            raise SystemExit("--snapshot requires --snapshot-sha256")
        snapshot = {"path": args.snapshot, "sha256": args.snapshot_sha256}
    else:
        raise SystemExit("pass --repo DIR or --snapshot TAR --snapshot-sha256")
    import time
    started = time.perf_counter()
    result = model.score(task_a, task_b, snapshot)
    result["elapsed_seconds"] = time.perf_counter() - started
    result["model_protocol_sha256"] = model.metadata.get("protocol_sha256")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def command_publish_safe(args) -> int:
    """Rewrite a legacy artifact with coarse quantiles and no row scores."""
    source = PrestartModel.load(args.source)
    metadata = dict(source.metadata)
    metadata["artifact_migration"] = {
        "from_format": "collisionguard-prestart-learned-1",
        "row_scores_discarded": True,
        "parameters_unchanged": True,
    }
    metadata["trusted_joblib_caveat"] = (
        metadata.get("trusted_joblib_caveat") or TRUSTED_JOBLIB_CAVEAT)
    safe = PrestartModel(
        text_encoder=source.text_encoder,
        scaler=source.scaler,
        logistic=source.logistic,
        score_quantiles=source.score_quantiles,
        metadata=metadata,
    )
    path = safe.save(args.out)
    loaded = PrestartModel.load(path)
    if not __import__("numpy").allclose(
            source.logistic.coef_, loaded.logistic.coef_):
        raise SystemExit("safe artifact coefficients differ from the source")
    if source.score_quantiles != loaded.score_quantiles:
        raise SystemExit("safe artifact quantiles differ from the migration")
    sidecar = {
        "artifact": str(path),
        "artifact_sha256": sha256_file(path),
        "artifact_bytes": path.stat().st_size,
        "format": "prestart_text_path_logistic_safe_v2",
        "source_format": "collisionguard-prestart-learned-1",
        "source_artifact_sha256": sha256_file(args.source),
        "protocol_sha256": metadata.get("protocol_sha256"),
        "cohort": metadata.get("cohort"),
        "cv_metrics": metadata.get("cv_metrics"),
        "score_quantiles": loaded.score_quantiles,
        "row_scores_stored": False,
        "trusted_joblib_caveat": metadata["trusted_joblib_caveat"],
        "privacy": metadata.get("privacy"),
    }
    path.with_suffix(".json").write_text(
        json.dumps(sidecar, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(json.dumps(sidecar, indent=2, sort_keys=True))
    return 0


def command_smoke(_args) -> int:
    result = smoke()
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _print_summary(result: dict) -> None:
    cohort = result["cohort"]
    print(f"cohort: {cohort['pairs']} pairs, {cohort['conflicts']} conflicts, "
          f"{cohort['repositories']} repositories, "
          f"prevalence {cohort['prevalence']:.3f}")
    for name in ("constant", "text_tfidf_cosine", "path_overlap",
                 "fixed_blend", "pair_text_logistic", "path_logistic",
                 "primary_text_path_logistic", "bounded_boosting",
                 "v02_dev_refit", "primary_plus_agent",
                 "primary_plus_repo_metadata"):
        metric = result["models"].get(name)
        if not metric:
            continue
        interval = metric["average_precision_interval"]
        print(f"  {name:32s} AP={metric['average_precision']:.3f} "
              f"[{interval['low']:.3f}, {interval['high']:.3f}] "
              f"AUC={metric['roc_auc']:.3f}")
    selection = result.get("selection") or {}
    if selection.get("primary_minus_strongest"):
        change = selection["primary_minus_strongest"]
        print(f"primary minus strongest ({selection['strongest_valid_comparator_by_dev_ap']}): "
              f"{change['point']:+.3f} [{change['low']:+.3f}, {change['high']:+.3f}]")
    timing = result.get("efficiency", {}).get("inference", {})
    if timing:
        print(f"inference cold p95 "
              f"{timing['cold_includes_index']['p95_seconds']:.3f}s, "
              f"warm end-to-end p95 "
              f"{timing['warm_end_to_end_on_indexed_base']['p95_seconds']:.3f}s, "
              f"precomputed-feature p95 "
              f"{timing['warm_precomputed_features_only']['p95_seconds']:.3f}s")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / DEFAULT_PROTOCOL)
    parser.add_argument("--private-root", type=Path, default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    experiment = sub.add_parser("experiment",
                                help="cross-validate all fixed candidates")
    experiment.add_argument("--out", type=Path, required=True)
    experiment.add_argument("--bootstrap", type=int, default=2000)

    train = sub.add_parser("train", help="fit and save the primary artifact")
    train.add_argument("--out", type=Path, default=ROOT / DEFAULT_MODEL)

    score = sub.add_parser("score", help="score one pair against a base")
    score.add_argument("--model", type=Path, default=ROOT / DEFAULT_MODEL)
    score.add_argument("--text-a")
    score.add_argument("--a", help="file containing task A text")
    score.add_argument("--text-b")
    score.add_argument("--b", help="file containing task B text")
    score.add_argument("--repo", help="base checkpoint directory")
    score.add_argument("--snapshot", help="verified tar snapshot")
    score.add_argument("--snapshot-sha256")

    publish = sub.add_parser(
        "publish-safe",
        help="rewrite a legacy artifact without row-level OOF scores")
    publish.add_argument("--source", type=Path, required=True)
    publish.add_argument("--out", type=Path, default=ROOT / DEFAULT_MODEL)

    sub.add_parser("smoke", help="synthetic fixture, no private inputs")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "experiment":
            return command_experiment(args)
        if args.command == "train":
            return command_train(args)
        if args.command == "score":
            return command_score(args)
        if args.command == "publish-safe":
            return command_publish_safe(args)
        return command_smoke(args)
    except (GuardError, ProtocolError, SnapshotError, FileNotFoundError) as exc:
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    sys.exit(main())
