"""Run frozen-label scheduling simulations over CollisionGuard risk scores.

Compares unrestricted parallelism, conservative serialization, random gating,
and risk-ranked gating across models and serialization budgets.

By default, natural-cohort runs filter strictly to the development split in
data/natural-cohort-2026-11/sealed-split.json so sealed test pairs stay untouched.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaltools.scheduler import DEFAULT_BUDGETS, compare_schedulers 
from evaltools.schema import normalize_label
from evaltools.synthetic import make_synthetic_records, make_synthetic_scores

NATURAL_DIR = ROOT / "data" / "natural-cohort-2026-11"
SEALED_PATH = NATURAL_DIR / "sealed-split.json"

CAVEATS = (
    "Frozen-label simulation holds patches, conflict outcomes, and task durations fixed.",
    "Pairwise latency models unit tasks (parallel time = 1.0, serial time = 2.0) unless custom durations are provided.",
    "Serializing a conflicting pair assumes the conflict would be avoided; causal live-agent effects are not tested.",
    "Natural-cohort PR titles are written after coding starts and serve as a retrospective proxy.",
)


def _clean_json(value: Any) -> Any:
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value, dict):
        return {k: _clean_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean_json(v) for v in value]
    return value


def _fmt(val: float | None, pct: bool = False) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "n/a"
    return f"{val * 100:5.1f}%" if pct else f"{val:6.3f}"


def _filter_by_split(
    records: list[dict[str, Any]],
    scores_by_model: dict[str, list[float]],
    split: str,
    sealed_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    if split == "all":
        return records, scores_by_model
    manifest = json.loads(sealed_path.read_text(encoding="utf-8"))
    allowed = set(manifest["dev_ids"] if split == "dev" else manifest["test_ids"])
    keep = [i for i, rec in enumerate(records) if rec["instance_id"] in allowed]
    if not keep:
        raise ValueError(f"no records matched split={split!r} in {sealed_path}")
    filtered_records = [records[i] for i in keep]
    filtered_scores = {
        name: [vals[i] for i in keep]
        for name, vals in scores_by_model.items()
    }
    return filtered_records, filtered_scores


def load_natural_results(
    source: str,
    *,
    split: str = "dev",
    natural_dir: Path = NATURAL_DIR,
    sealed_path: Path = SEALED_PATH,
) -> tuple[list[dict[str, Any]], dict[str, list[float]], str]:
    """Load public per-pair scores from data/natural-cohort-2026-11/."""
    if source in ("natural-title", "natural-issue"):
        filename = "results-title.json" if source == "natural-title" else "results-issue_title.json"
        payload = json.loads((natural_dir / filename).read_text(encoding="utf-8"))
        rows = payload["scores"]
        records = [
            {
                "instance_id": str(row["instance_id"]),
                "repo": str(row["repo"]),
                "label": normalize_label(row["label"]),
            }
            for row in rows
        ]
        scores_by_model = {
            model_name: [float(row[model_name]) for row in rows]
            for model_name in ("fold_prior", "tfidf", "logistic")
        }
        desc = f"{source} ({filename}, split={split})"
    elif source == "natural-file":
        payload = json.loads((natural_dir / "file-predictor.json").read_text(encoding="utf-8"))
        rows = payload["per_pair"]
        records = [
            {
                "instance_id": str(row["instance_id"]),
                "repo": str(row["repo"]),
                "label": normalize_label(row["label"]),
            }
            for row in rows
        ]
        scores_by_model = {
            "text_score": [float(row["text_score"]) for row in rows],
            "predicted_overlap": [float(row["predicted_overlap"]) for row in rows],
            "blend_equal": [float(row["blend_equal"]) for row in rows],
        }
        desc = f"natural-file (file-predictor.json, split={split})"
    else:
        raise ValueError(f"unknown natural source: {source!r}")

    records, scores_by_model = _filter_by_split(records, scores_by_model, split, sealed_path)
    return records, scores_by_model, desc


def load_synthetic_results(seed: int = 0) -> tuple[list[dict[str, Any]], dict[str, list[float]], str]:
    """Generate synthetic records with weak/moderate/strong risk signals for smoke checks."""
    records = make_synthetic_records(n_repos=24, pairs_per_repo=6, conflict_rate=0.25, seed=seed)
    scores_by_model = {
        "noise": make_synthetic_scores(records, signal=0.0, seed=seed + 1),
        "weak_signal": make_synthetic_scores(records, signal=0.15, seed=seed + 2),
        "strong_signal": make_synthetic_scores(records, signal=0.35, seed=seed + 3),
    }
    return records, scores_by_model, "synthetic (invented smoke data; not accuracy evidence)"


def format_summary_table(report: dict[str, Any]) -> str:
    """Format a compact plain-text tradeoff table across baselines and models."""
    lines = [
        f"Dataset: {report['n_pairs']} pairs, {report['n_conflicts']} conflicts "
        f"({report['prevalence']:.1%} base rate), {report['n_repos']} repos, "
        f"rework_penalty={report['rework_penalty']:.2f}",
        "",
        f"{'Policy / Model':<22} {'Budget':>7} {'Serial':>7} {'Concur':>7} "
        f"{'Avoided':>8} {'Missed':>7} {'ParConf':>8} {'AddDelay':>8} {'EffTime':>8} {'vsPar':>7} {'BreakEven':>9}",
        "-" * 112,
    ]
    for key in ("unrestricted_parallel", "conservative_serial"):
        b = report["baselines"][key]
        lines.append(
            f"{key:<22} {_fmt(b['target_fraction'], True):>7} {_fmt(b['serialization_rate'], True):>7} "
            f"{_fmt(b['concurrency_rate'], True):>7} {_fmt(b['conflicts_avoided_rate'], True):>8} "
            f"{_fmt(b['missed_conflict_rate'], True):>7} {_fmt(b['parallel_conflict_rate'], True):>8} "
            f"{_fmt(b['added_delay_mean']):>8} {_fmt(b['effective_time_mean']):>8} "
            f"{b['effective_time_delta_vs_parallel']:>+7.3f} {_fmt(b['breakeven_rework_penalty']):>9}"
        )

    for model_name, rows in report["models"].items():
        lines.append("")
        for row in rows:
            rand = row["random_expected"]
            lines.append(
                f"{model_name:<22} {_fmt(row['target_fraction'], True):>7} {_fmt(row['serialization_rate'], True):>7} "
                f"{_fmt(row['concurrency_rate'], True):>7} {_fmt(row['conflicts_avoided_rate'], True):>8} "
                f"{_fmt(row['missed_conflict_rate'], True):>7} {_fmt(row['parallel_conflict_rate'], True):>8} "
                f"{_fmt(row['added_delay_mean']):>8} {_fmt(row['effective_time_mean']):>8} "
                f"{row['effective_time_delta_vs_parallel']:>+7.3f} {_fmt(row['breakeven_rework_penalty']):>9}  "
                f"(rand avoided: {_fmt(rand['conflicts_avoided_rate'], True)})"
            )
    return "\n".join(lines)


def format_markdown(report: dict[str, Any], source_desc: str) -> str:
    """Render a Markdown report summarizing the scheduling simulation."""
    lines = [
        "# CollisionGuard Frozen-Label Scheduling Simulation",
        "",
        f"Source: `{source_desc}`  ",
        f"Pairs: {report['n_pairs']} ({report['n_conflicts']} conflicts, "
        f"{report['prevalence']:.1%} base rate, {report['n_repos']} repositories)  ",
        f"Assumed conflict rework penalty: `{report['rework_penalty']:.2f}` time units",
        "",
        "| Policy / Model | Target Budget | Serialized | Concurrency Retained | Conflicts Avoided | "
        "Missed Conflicts | Parallel Conflict Rate | Added Delay | Effective Time | Delta vs Parallel | Break-even Rework | Random Avoided |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in ("unrestricted_parallel", "conservative_serial"):
        b = report["baselines"][key]
        lines.append(
            f"| `{key}` | {_fmt(b['target_fraction'], True)} | {_fmt(b['serialization_rate'], True)} | "
            f"{_fmt(b['concurrency_rate'], True)} | {_fmt(b['conflicts_avoided_rate'], True)} | "
            f"{_fmt(b['missed_conflict_rate'], True)} | {_fmt(b['parallel_conflict_rate'], True)} | "
            f"{_fmt(b['added_delay_mean'])} | {_fmt(b['effective_time_mean'])} | "
            f"{b['effective_time_delta_vs_parallel']:+.3f} | {_fmt(b['breakeven_rework_penalty'])} | — |"
        )
    for model_name, rows in report["models"].items():
        for row in rows:
            rand = row["random_expected"]
            lines.append(
                f"| `{model_name}` | {_fmt(row['target_fraction'], True)} | {_fmt(row['serialization_rate'], True)} | "
                f"{_fmt(row['concurrency_rate'], True)} | {_fmt(row['conflicts_avoided_rate'], True)} | "
                f"{_fmt(row['missed_conflict_rate'], True)} | {_fmt(row['parallel_conflict_rate'], True)} | "
                f"{_fmt(row['added_delay_mean'])} | {_fmt(row['effective_time_mean'])} | "
                f"{row['effective_time_delta_vs_parallel']:+.3f} | {_fmt(row['breakeven_rework_penalty'])} | {_fmt(rand['conflicts_avoided_rate'], True)} |"
            )
    lines.extend(["", "## Caveats", *[f"- {c}" for c in CAVEATS], ""])
    return "\n".join(lines)


def plot_tradeoff(report: dict[str, Any], path: Path) -> bool:
    """Plot serialization rate vs. conflicts avoided across models. Returns False if matplotlib is unavailable."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot([0.0, 1.0], [0.0, 1.0], color="0.6", linestyle="--", label="random serialization")
    for model_name, rows in report["models"].items():
        xs = [0.0] + [r["serialization_rate"] for r in rows] + [1.0]
        ys = [0.0] + [r["conflicts_avoided_rate"] for r in rows] + [1.0]
        ax.plot(xs, ys, marker="o", label=model_name)

    ax.set_xlabel("Fraction of pairs serialized (added delay)")
    ax.set_ylabel("Fraction of conflicts avoided (recall)")
    ax.set_title("Scheduling Tradeoff: Conflicts Avoided vs. Serialization")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--source",
        choices=("natural-title", "natural-issue", "natural-file", "synthetic"),
        default="natural-title",
        help="score source to simulate (default: natural-title)",
    )
    parser.add_argument(
        "--split",
        choices=("dev", "test", "all"),
        default="dev",
        help="split filter for natural sources; defaults to dev so sealed test stays untouched",
    )
    parser.add_argument(
        "--include-sealed",
        action="store_true",
        help="required acknowledgment when --split is test or all",
    )
    parser.add_argument(
        "--budgets",
        type=float,
        nargs="+",
        default=list(DEFAULT_BUDGETS),
        help="top-fraction serialization budgets in [0, 1]",
    )
    parser.add_argument(
        "--rework-penalty",
        type=float,
        default=2.0,
        help="extra time cost incurred when a parallel pair actually conflicts (default: 2.0)",
    )
    parser.add_argument("--json", type=Path, default=None, help="optional path to write JSON results")
    parser.add_argument("--markdown", type=Path, default=None, help="optional path to write Markdown report")
    parser.add_argument("--plot", type=Path, default=None, help="optional path to save tradeoff PNG plot")
    args = parser.parse_args(argv)

    if args.source != "synthetic" and args.split in ("test", "all") and not args.include_sealed:
        parser.error("--split test or --split all touches sealed test IDs; pass --include-sealed explicitly if intended")

    if args.source == "synthetic":
        records, scores_by_model, source_desc = load_synthetic_results()
    else:
        records, scores_by_model, source_desc = load_natural_results(args.source, split=args.split)

    report = compare_schedulers(
        records,
        scores_by_model,
        budgets=args.budgets,
        rework_penalty=args.rework_penalty,
    )
    report["source"] = source_desc
    report["caveats"] = list(CAVEATS)

    print(f"Source: {source_desc}")
    print(format_summary_table(report))

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(_clean_json(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote JSON: {args.json}")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(format_markdown(report, source_desc), encoding="utf-8")
        print(f"Wrote Markdown: {args.markdown}")
    if args.plot:
        if plot_tradeoff(report, args.plot):
            print(f"Wrote plot: {args.plot}")
        else:
            print("Skipped plot: matplotlib not installed")


if __name__ == "__main__":
    main()
