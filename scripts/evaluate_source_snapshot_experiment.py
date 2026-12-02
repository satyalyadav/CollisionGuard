#!/usr/bin/env python3
"""Evaluate fixed source-overlap features against v0.2 on the natural cohort.

This consumer reads the private per-shard retrieval outputs produced by
``source_snapshot_experiment.py``. It validates that the 32-shard set is
complete and internally consistent, joins every row to the verified private
table and the public product rows, and keeps only complete cases: the pair is
in the product, the shard row succeeded, its task-text digest matches the
declared text variant, and every fixed source-overlap feature is present and
finite.

The comparison is deliberately small and fixed:

- no-source: v0.2-style title, language, tree-size, and agent-pair features
  with the same class-balanced logistic plus ExtraTrees ensemble used by the
  history experiment.
- plus-source: the same features with five pair-level overlap measures and a
  shared-candidate indicator appended: candidate overlap count and Jaccard,
  shared top-five count, shared package count, the best shared rank, and
  whether any candidate is shared.

Both models see the same rows and the same canonical repository-grouped folds.
The optional ``--history`` comparator adds the eight fixed history features on
the rows where both source and history are complete. It does not replace the
source comparison.

The output is aggregate only. It contains no pair IDs, repository names, task
text, paths, or per-pair scores. Keep the shard directory private.

    .venv/bin/python scripts/evaluate_source_snapshot_experiment.py \
        --shards /scratch/private/source-retrieval-issue \
        --text-variant issue --shard-count 32 \
        --out data/natural-cohort-2026-11/source-snapshot-experiment-issue.json
"""

import argparse
import hashlib
import json
import math
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_history_experiment import (  # noqa: E402
    BOOTSTRAPS,
    BOOTSTRAP_SEED,
    N_TREES,
    OPERATING_POINTS,
    SEALED_SPLIT,
    _atomic_json,
    _base_features,
    _load_json,
    _make_folds,
    _metric_block,
    _out_of_fold,
    _require_development_rows,
    _sha256,
    load_product,
    load_table,
    now_iso,
    verified_development_scope,
    validate_history,
)
from evaltools.bootstrap import paired_difference  # noqa: E402
from evaltools.metrics import average_precision  # noqa: E402
from source_snapshot_experiment import (  # noqa: E402
    DEFAULT_TEXT_VARIANT,
    OUTPUT_SCHEMA,
    TEXT_VARIANTS,
    VERSION,
    _payload_digest,
    _source_text,
    canonical_json,
    config_hash,
    repository_shard,
)

PROTOCOL_VERSION = "source-snapshot-experiment-1"
PRIVATE = ROOT / "data/private/research/natural-cohort-2026-11"
TABLE = PRIVATE / "table.json"
PRODUCT = ROOT / "data/natural-cohort-2026-11/file-predictor.json"

SOURCE_FEATURE_SPECS = (
    ("src_log_overlap_count", "candidate_overlap_count", "log1p"),
    ("src_overlap_jaccard", "candidate_overlap_jaccard", "identity"),
    ("src_log_shared_top5", "shared_top5_count", "log1p"),
    ("src_log_shared_packages", "shared_package_count", "log1p"),
    ("src_best_shared_rank_inverse", "best_shared_rank_sum", "inverse_plus_one"),
    ("src_has_shared", "best_shared_rank_sum", "present"),
)
REJECTION_KEYS = (
    "unknown_pair",
    "repo_mismatch",
    "invalid_provenance",
    "text_digest_mismatch",
    "invalid_source_features",
)
STATUS_PREFIX = "status_"
OBJECT_ID = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
SHA256 = re.compile(r"[0-9a-f]{64}")


def _shard_name(index, count):
    return f"shard-{index:02d}-of-{count:02d}.json"


def _number(features, key):
    value = features.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} is not numeric")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{key} is not finite and non-negative")
    return value


def source_features(record):
    """Return the fixed pair-level source-overlap features for one row."""
    features = record.get("features")
    if not isinstance(features, dict):
        raise ValueError("features is not an object")
    result = {}
    for name, key, transform in SOURCE_FEATURE_SPECS:
        if key not in features:
            raise ValueError(f"missing {key}")
        if transform == "present":
            result[name] = 0.0 if features[key] is None else 1.0
            continue
        if transform == "inverse_plus_one" and features[key] is None:
            result[name] = 0.0
            continue
        value = _number(features, key)
        if transform == "log1p":
            value = math.log1p(value)
        elif transform == "inverse_plus_one":
            value = 1.0 / (1.0 + value)
        elif name == "src_overlap_jaccard" and value > 1:
            raise ValueError(f"{key} is above one")
        result[name] = value
    return result


def load_shards(shard_dir, table, text_variant, shard_count,
                expected_manifest_sha256=None):
    """Load and validate one complete, same-variant shard set.

    The set must contain exactly ``shard-00 .. shard-NN``. Every document must
    carry the current schema and version, the same manifest and table digests,
    a recomputable configuration digest for its index, a valid payload digest,
    and rows that belong to its repository shard. Row IDs must be unique across
    the set.
    """
    if text_variant not in TEXT_VARIANTS:
        raise ValueError(f"unknown text variant: {text_variant}")
    if not isinstance(shard_count, int) or not 1 <= shard_count <= 100:
        raise ValueError("shard count must be in [1, 100]")
    directory = Path(shard_dir)
    if not directory.is_dir():
        raise ValueError(f"shard directory does not exist: {directory}")
    expected_names = [_shard_name(index, shard_count)
                      for index in range(shard_count)]
    present_names = sorted(path.name for path in directory.glob("shard-*.json"))
    if present_names != sorted(expected_names):
        missing = sorted(set(expected_names) - set(present_names))
        extra = sorted(set(present_names) - set(expected_names))
        raise ValueError(
            f"shard set incomplete: found {len(present_names)} of "
            f"{shard_count} files; missing={missing[:3]} extra={extra[:3]}")

    manifest_hashes = set()
    seen_ids = set()
    records = []
    shard_files = []
    for index, name in enumerate(expected_names):
        path = directory / name
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"{name}: cannot read shard: {exc}") from exc
        if not isinstance(document, dict):
            raise ValueError(f"{name}: shard document is not an object")
        if document.get("schema") != OUTPUT_SCHEMA:
            raise ValueError(f"{name}: unexpected schema")
        if document.get("version") != VERSION:
            raise ValueError(f"{name}: unexpected retrieval version")
        if document.get("text_variant") != text_variant:
            raise ValueError(
                f"{name}: text variant {document.get('text_variant')!r} "
                f"does not match {text_variant!r}")
        if document.get("payload_sha256") != _payload_digest(document):
            raise ValueError(f"{name}: payload digest mismatch")
        if (document.get("shard_index") != index
                or document.get("shard_count") != shard_count):
            raise ValueError(f"{name}: shard index or count mismatch")
        if document.get("table_sha256") != table["table_sha256"]:
            raise ValueError(f"{name}: table digest mismatch")
        manifest_hash = document.get("manifest_sha256")
        if (not isinstance(manifest_hash, str)
                or len(manifest_hash) != 64
                or any(char not in "0123456789abcdef" for char in manifest_hash)):
            raise ValueError(f"{name}: manifest digest is not a SHA-256")
        if (expected_manifest_sha256 is not None
                and manifest_hash != expected_manifest_sha256):
            raise ValueError(f"{name}: manifest digest does not match the pin")
        expected_config = config_hash(
            manifest_hash, table["table_sha256"], index, shard_count,
            text_variant)
        if document.get("config_sha256") != expected_config:
            raise ValueError(f"{name}: configuration digest mismatch")
        rows = document.get("rows")
        if not isinstance(rows, list):
            raise ValueError(f"{name}: rows is not a list")
        if document.get("expected_pair_count") != len(rows):
            raise ValueError(f"{name}: expected pair count does not match rows")
        manifest_hashes.add(manifest_hash)
        for record in rows:
            if not isinstance(record, dict):
                raise ValueError(f"{name}: row is not an object")
            instance_id = record.get("instance_id")
            if not isinstance(instance_id, str) or not instance_id:
                raise ValueError(f"{name}: row has no instance ID")
            if instance_id in seen_ids:
                raise ValueError(f"{name}: duplicate pair ID across shards")
            seen_ids.add(instance_id)
            repo = record.get("repo")
            if not isinstance(repo, str) or not repo:
                raise ValueError(f"{name}: row has no repository")
            if repository_shard(repo, shard_count) != index:
                raise ValueError(f"{name}: row belongs to another shard")
            records.append(record)
        shard_files.append((name, document["payload_sha256"]))

    if len(manifest_hashes) != 1:
        raise ValueError("shards do not share one manifest digest")
    set_digest = hashlib.sha256(canonical_json(shard_files)).hexdigest()
    return {
        "rows": records,
        "manifest_sha256": manifest_hashes.pop(),
        "shard_files": [name for name, _digest in shard_files],
        "shard_set_sha256": set_digest,
        "shard_count": shard_count,
    }


def validate_id_set(records, product):
    """Require the shard rows to cover the product pair IDs exactly once."""
    ids = [record["instance_id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate pair IDs in the shard set")
    expected = set(product)
    missing = expected - set(ids)
    extra = set(ids) - expected
    if missing or extra:
        raise ValueError(
            f"shard rows do not match the product: {len(ids)} rows, "
            f"{len(expected)} product IDs, {len(missing)} missing, "
            f"{len(extra)} extra")


def complete_rows(records, table, product, text_variant,
                  development_ids=None):
    """Join shard rows to the table and keep rows with fixed valid features."""
    _require_development_rows(records, development_ids)
    table_pairs = {pair["instance_id"]: pair for pair in table["pairs"]}
    counts = Counter()
    usable = []
    for record in records:
        instance_id = record["instance_id"]
        pair = table_pairs.get(instance_id)
        if pair is None:
            counts["unknown_pair"] += 1
            continue
        product_row = product[instance_id]
        if record.get("repo") != pair["repo"]:
            counts["repo_mismatch"] += 1
            continue
        if (product_row.get("repo") != pair["repo"]
                or product_row.get("label") != pair["label"]):
            raise ValueError("product row disagrees with the private table")
        status = record.get("status")
        if status != "ok":
            counts[STATUS_PREFIX + str(status)] += 1
            continue
        if (not isinstance(record.get("anchor_commit"), str)
                or OBJECT_ID.fullmatch(record["anchor_commit"]) is None
                or not isinstance(record.get("tree_oid"), str)
                or OBJECT_ID.fullmatch(record["tree_oid"]) is None
                or not isinstance(record.get("snapshot_sha256"), str)
                or SHA256.fullmatch(record["snapshot_sha256"]) is None):
            counts["invalid_provenance"] += 1
            continue
        expected_digests = {
            side: hashlib.sha256(
                _source_text(pair, side, text_variant).encode("utf-8")
            ).hexdigest()
            for side in ("a", "b")
        }
        if record.get("task_text_sha256") != expected_digests:
            counts["text_digest_mismatch"] += 1
            continue
        try:
            features = source_features(record)
        except ValueError:
            counts["invalid_source_features"] += 1
            continue
        usable.append({
            "instance_id": instance_id,
            "repo": pair["repo"],
            "label": int(pair["label"] == "conflict"),
            "pair": pair,
            "product": product_row,
            "source": features,
            "record": record,
        })

    usable.sort(key=lambda row: row["instance_id"])
    rejected = {}
    for key in REJECTION_KEYS:
        if counts[key]:
            rejected[key] = counts[key]
    for key in sorted(counts):
        if key.startswith(STATUS_PREFIX):
            rejected[key] = counts[key]
    if len(usable) + sum(rejected.values()) != len(records):
        raise ValueError("source attrition does not account for every row")
    if not usable:
        raise ValueError("no complete-case source rows")

    labels = [row["label"] for row in usable]
    attrition = {
        "table_pairs": len(table["pairs"]),
        "product_pairs": len(product),
        "shard_rows": len(records),
        "rejected": rejected,
        "usable_pairs": len(usable),
        "usable_conflicts": sum(labels),
        "usable_repositories": len({row["repo"] for row in usable}),
        "usable_prevalence": sum(labels) / len(labels),
        "product_without_usable_source": len(product) - len(usable),
        "coverage_of_product": len(usable) / len(product) if product else 0.0,
    }
    return usable, attrition


def _plus_source_features(row):
    features = _base_features(row)
    features.update(row["source"])
    return features


def _plus_history_features(row):
    features = _base_features(row)
    features.update(row["history"])
    return features


def _cohort(rows):
    labels = [row["label"] for row in rows]
    return {
        "pairs": len(rows),
        "conflicts": sum(labels),
        "repositories": len({row["repo"] for row in rows}),
        "prevalence": sum(labels) / len(labels),
    }


def compare(rows, table, feature_functions, n_boot, seed,
            development_ids=None):
    """Fit fixed out-of-fold models on identical rows and folds."""
    _require_development_rows(rows, development_ids)
    labels = [row["label"] for row in rows]
    if len(set(labels)) < 2:
        raise ValueError("complete cases lack both outcome classes")
    repos = [row["repo"] for row in rows]
    folds, fold_details = _make_folds(rows, table, development_ids)
    scores = {}
    for name, feature_function in feature_functions.items():
        scores[name] = _out_of_fold(rows, folds, feature_function)
    models = {
        name: _metric_block(labels, score, repos, n_boot, seed)
        for name, score in scores.items()
    }
    baseline = next(iter(feature_functions))
    paired = {}
    for name in feature_functions:
        if name == baseline:
            continue
        change = paired_difference(
            labels, scores[name], scores[baseline], repos,
            average_precision, n_boot, seed)
        change["direction"] = f"{name} minus {baseline}"
        change["share_plus_better"] = change.pop("share_a_better")
        paired[f"{name}_minus_{baseline}"] = change
    return {
        "cohort": _cohort(rows),
        "models": models,
        "paired_ap_change": paired,
        "folds": fold_details,
    }


def load_history_comparator(history_path, table, product, source_rows,
                            development_ids, sealed_test_ids):
    """Align history-complete rows to the source-complete rows."""
    _require_development_rows(source_rows, development_ids)
    document = _load_json(history_path)
    if not isinstance(document, dict) or not isinstance(
            document.get("records"), list):
        raise ValueError("history file has no records list")
    usable, attrition = validate_history(
        document["records"], table, product, development_ids,
        sealed_test_ids)
    by_id = {row["instance_id"]: row for row in usable}
    matched = []
    for row in source_rows:
        history_row = by_id.get(row["instance_id"])
        if history_row is None:
            continue
        merged = dict(row)
        merged["history"] = history_row["history"]
        matched.append(merged)
    if len({row["label"] for row in matched}) < 2:
        raise ValueError("history-matched rows lack both classes")
    source_ids = {row["instance_id"] for row in source_rows}
    history_ids = set(by_id)
    info = {
        "history_records": attrition["history_records"],
        "sealed_test_records_excluded": (
            attrition["sealed_test_records_excluded"]),
        "history_usable_pairs": len(usable),
        "matched_pairs": len(matched),
        "matched_conflicts": sum(row["label"] for row in matched),
        "source_without_history": len(source_ids - history_ids),
        "history_without_source": len(history_ids - source_ids),
        "history_rejected": attrition["rejected"],
    }
    return matched, info


def _variant_note(text_variant):
    if text_variant == "pr_title":
        return ("PR titles are written after coding starts. This run is a "
                "retrospective comparison, not a pre-dispatch estimate.")
    return ("Linked issue text is created before coding but may have changed. "
            "This run is a retrospective feature study, not a pre-dispatch "
            "estimate.")


def build_summary(table, attrition, result, shard_info, text_variant,
                  product_path, history_path, history_info, history_result,
                  n_boot, seed, sealed_info=None):
    source_protocol = {
        "models": {
            "v02_no_source": (
                f"v0.2-style title, language, tree size, and agent-pair "
                f"features with the class-balanced logistic plus {N_TREES}-tree "
                f"ExtraTrees ensemble"),
            "v02_plus_source": (
                "the same features and estimators with the fixed source-overlap "
                "features appended"),
        },
        "source_features": [
            {"name": name, "source": key, "transform": transform}
            for name, key, transform in SOURCE_FEATURE_SPECS
        ],
    }
    summary = {
        "protocol_version": PROTOCOL_VERSION,
        "generated_at": now_iso(),
        "script_sha256": _sha256(Path(__file__)),
        "inputs": {
            "table_sha256": table["table_sha256"],
            "product_file": Path(product_path).name,
            "shard_count": shard_info["shard_count"],
            "shard_files": shard_info["shard_files"],
            "shard_set_sha256": shard_info["shard_set_sha256"],
            "manifest_sha256": shard_info["manifest_sha256"],
            "shard_rows": len(shard_info["rows"]),
        },
        "protocol": {
            "text_variant": text_variant,
            "source_text_variant": text_variant,
            "v02_text_input": "PR titles (fixed v0.2 features)",
            "evidence_scope": "retrospective",
            "pr_title_retrospective": text_variant == "pr_title",
            "linked_issue_sensitivity": text_variant == "issue",
            "variant_note": _variant_note(text_variant),
            "complete_case": (
                "unique pair ID in the complete shard set, a matching product "
                "and private-table row, status ok, full anchor, tree, and "
                "snapshot IDs, a task-text digest for the declared variant, "
                "and all fixed source features"),
            "forbidden_inputs": [
                "labels as features", "changed paths", "conflict paths",
                "post-cut history as source features",
                "repository names as features",
                "mixing issue and PR-title text in one run",
            ],
            **source_protocol,
            "folds": {
                "scheme": "canonical repository-grouped 5-fold",
                "count": len(result["folds"]),
                "same_rows_and_folds_for_both_models": True,
            },
            "operating_points": list(OPERATING_POINTS),
            "bootstrap": {
                "unit": "repository",
                "resamples": n_boot,
                "seed": seed,
                "paired": True,
            },
            "shard_validation": {
                "complete_set_required": True,
                "row_ids_match_product": True,
                "config_and_payload_digests": True,
                "task_text_digest_matches_variant": True,
            },
        },
        "attrition": attrition,
        "cohort": result["cohort"],
        "models": result["models"],
        "paired_ap_change": result["paired_ap_change"][
            "v02_plus_source_minus_v02_no_source"],
        "folds": result["folds"],
        "sealed_split": sealed_info,
        "limits": [
            "The shard rows must cover the full product set. A partial array "
            "fails aggregation instead of reporting a biased subset.",
            "Snapshots are trusted by their staged SHA-256 and the manifest's "
            "anchor fields. The extractor does not prove that a tar archive "
            "came from the recorded commit.",
            "Linked issue text may have changed after the PR. PR titles are "
            "written after coding starts, so that variant is retrospective.",
            "Source features rank files from task text only. They do not read "
            "changed paths, labels, or post-cut history.",
            "The paired interval resamples repositories and assumes complete "
            "cases represent the comparison population.",
            "The local fixture test is a pipeline smoke, not cohort evidence.",
        ],
    }
    if history_path is None:
        summary["history_comparator"] = {"included": False}
    else:
        summary["history_comparator"] = {
            "included": True,
            "history_file": Path(history_path).name,
            **history_info,
            "cohort": history_result["cohort"],
            "models": history_result["models"],
            "paired_ap_change": history_result["paired_ap_change"],
            "folds": history_result["folds"],
        }
    return summary


def run(shards, table_path, product_path, text_variant, shard_count, out_path,
        history_path=None, n_boot=BOOTSTRAPS, seed=BOOTSTRAP_SEED,
        expected_manifest_sha256=None, sealed_split=SEALED_SPLIT):
    table = load_table(table_path)
    product = load_product(product_path, table)
    scope = verified_development_scope(table, product, sealed_split)
    shard_info = load_shards(
        shards, table, text_variant, shard_count, expected_manifest_sha256)
    validate_id_set(shard_info["rows"], product)
    development_records = [
        record for record in shard_info["rows"]
        if record.get("instance_id") in scope["development_ids"]]
    rows, attrition = complete_rows(
        development_records, scope["table"], scope["product"], text_variant,
        scope["development_ids"])
    attrition["sealed_test_shard_records_excluded"] = (
        len(shard_info["rows"]) - len(development_records))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = compare(rows, scope["table"], {
            "v02_no_source": _base_features,
            "v02_plus_source": _plus_source_features,
        }, n_boot, seed, scope["development_ids"])
        history_info = None
        history_result = None
        if history_path is not None:
            matched, history_info = load_history_comparator(
                history_path, scope["table"], scope["product"], rows,
                scope["development_ids"], scope["test_ids"])
            history_result = compare(matched, scope["table"], {
                "v02_no_source": _base_features,
                "v02_plus_source": _plus_source_features,
                "v02_plus_history": _plus_history_features,
            }, n_boot, seed, scope["development_ids"])
    summary = build_summary(
        table, attrition, result, shard_info, text_variant, product_path,
        history_path, history_info, history_result, n_boot, seed,
        sealed_info=scope["summary"])
    _atomic_json(out_path, summary)
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, required=True,
                        help="private directory with the complete shard set")
    parser.add_argument("--out", type=Path, required=True,
                        help="public aggregate JSON output")
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--product", type=Path, default=PRODUCT)
    parser.add_argument("--text-variant", choices=TEXT_VARIANTS,
                        default=DEFAULT_TEXT_VARIANT)
    parser.add_argument("--shard-count", type=int, default=32)
    parser.add_argument("--manifest-sha256",
                        help="optional pin for the staged manifest digest")
    parser.add_argument("--sealed-split", type=Path,
                        default=SEALED_SPLIT,
                        help="frozen split manifest required for development CV")
    parser.add_argument("--history", type=Path,
                        help="optional history collector output for an "
                             "aligned comparator")
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAPS)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        summary = run(
            args.shards, args.table, args.product, args.text_variant,
            args.shard_count, args.out, args.history, args.bootstrap,
            args.seed, args.manifest_sha256, args.sealed_split)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"error: {exc}") from exc

    no_source = summary["models"]["v02_no_source"]
    plus_source = summary["models"]["v02_plus_source"]
    paired = summary["paired_ap_change"]
    print(f"variant {summary['protocol']['text_variant']} "
          f"({summary['protocol']['evidence_scope']})")
    print(f"complete cases {summary['attrition']['usable_pairs']} of "
          f"{summary['attrition']['product_pairs']} product rows "
          f"({summary['attrition']['usable_conflicts']} conflicts, "
          f"{summary['attrition']['usable_repositories']} repositories)")
    print(f"no source: AP {no_source['average_precision']:.3f} "
          f"AUC {no_source['roc_auc']:.3f}")
    print(f"plus source: AP {plus_source['average_precision']:.3f} "
          f"AUC {plus_source['roc_auc']:.3f}")
    print(f"paired AP change {paired['point']:+.3f} "
          f"[{paired['low']:+.3f}, {paired['high']:+.3f}] "
          f"over {paired['n_clusters']} repositories")
    if summary["history_comparator"]["included"]:
        comparator = summary["history_comparator"]
        print(f"history comparator on {comparator['matched_pairs']} matched "
              f"complete cases")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
