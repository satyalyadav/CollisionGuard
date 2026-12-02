"""Benchmark speed, scaling, and multi-language recall of the hybrid predictor.

Runs three checks:
  1. Speed benchmark on the current CollisionGuard Git commit (interleaved
     uncached path TF-IDF vs. cached PinnedIndex).
  2. Multi-language & natural-language symbol ablation on a temporary repo
     (Python, Go, TypeScript; path-only vs. exact Python AST vs. full hybrid).
  3. Optional real ParallACT-12 evaluation when --parallact-repos-dir points
     to local clones containing the pinned base commits.

Usage:
    python3 scripts/benchmark_hybrid_predictor.py
    python3 scripts/benchmark_hybrid_predictor.py --json /tmp/hybrid_bench.json
    python3 scripts/benchmark_hybrid_predictor.py --parallact-repos-dir ~/repos
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaltools.report import evaluate
from evaltools.schema import normalize_records
from file_predictor import predict_files_tfidf
from hybrid_file_predictor import PinnedIndex
from hybrid_predictor_adapter import HybridPairAdapter


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout.decode("utf-8").strip()


def _uncached_pair_predict(paths: list[str], task_a: str, task_b: str, top_k: int = 5) -> tuple[float, float]:
    start = time.perf_counter()
    ra = predict_files_tfidf(task_a, paths, top_k=len(paths))[:top_k]
    rb = predict_files_tfidf(task_b, paths, top_k=len(paths))[:top_k]
    left = {p for p, s in ra if s > 0}
    right = {p for p, s in rb if s > 0}
    risk = len(left & right) / len(left | right) if (left | right) else 0.0
    return time.perf_counter() - start, risk


def benchmark_repo_speed(repo: Path, commit: str, pairs: list[tuple[str, str]], repeats: int = 3) -> dict[str, Any]:
    """Compare uncached path TF-IDF, legacy scores, and the cached scorer.

    All variants use the same pairs, top-k and positive-evidence Jaccard rule.
    The first pair is run once per index as a warm-up before timed trials.
    """
    legacy = PinnedIndex(repo, commit)
    cached = PinnedIndex(repo, commit, scorer="cached")
    paths = list(cached.paths)

    warm_a, warm_b = pairs[0]
    legacy.predict_pair(warm_a, warm_b, top_k=5)
    cached.predict_pair(warm_a, warm_b, top_k=5)

    uncached_times: list[float] = []
    legacy_times: list[float] = []
    cached_times: list[float] = []
    legacy_risk_matches = 0
    cached_risk_matches = 0
    compared = 0
    for _ in range(repeats):
        for task_a, task_b in pairs:
            uncached_seconds, uncached_risk = _uncached_pair_predict(paths, task_a, task_b, top_k=5)
            legacy_result = legacy.predict_pair(task_a, task_b, top_k=5)
            cached_result = cached.predict_pair(task_a, task_b, top_k=5)
            uncached_times.append(uncached_seconds)
            legacy_times.append(legacy_result["prediction_seconds"])
            cached_times.append(cached_result["prediction_seconds"])
            compared += 1
            legacy_risk_matches += int(legacy_result["risk_score"] == uncached_risk)
            cached_risk_matches += int(cached_result["risk_score"] == legacy_result["risk_score"])

    mean_uncached = sum(uncached_times) / len(uncached_times)
    mean_legacy = sum(legacy_times) / len(legacy_times)
    mean_cached = sum(cached_times) / len(cached_times)
    amortized_cached = (cached.index_seconds / len(pairs)) + mean_cached
    return {
        "repo": str(repo),
        "commit": commit,
        "indexed_paths": len(paths),
        "indexed_symbol_files": len(cached.symbols),
        "pair_queries": len(pairs) * repeats,
        "warmup_queries": 1,
        "legacy_index_seconds": legacy.index_seconds,
        "cached_index_seconds": cached.index_seconds,
        "uncached_path_mean_seconds": mean_uncached,
        "legacy_pair_mean_seconds": mean_legacy,
        "cached_pair_mean_seconds": mean_cached,
        "cached_amortized_per_pair_seconds": amortized_cached,
        "query_speedup_vs_uncached": mean_uncached / max(mean_cached, 1e-12),
        "cached_speedup_vs_legacy": mean_legacy / max(mean_cached, 1e-12),
        "legacy_vs_uncached_risk_matches": f"{legacy_risk_matches}/{compared}",
        "cached_vs_legacy_risk_matches": f"{cached_risk_matches}/{compared}",
        "legacy_scorer": legacy.scorer,
        "cached_scorer": cached.scorer,
    }


def run_multilang_ablation() -> dict[str, Any]:
    """Compare path-only vs. exact Python AST vs. multi-lang tokenized hybrid."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        _git(repo, "init", "-q")

        (repo / "src").mkdir()
        (repo / "pkg").mkdir()
        (repo / "web").mkdir()
        (repo / "src" / "settings.py").write_text("def parse_config(raw):\n    return raw\n", encoding="utf-8")
        (repo / "src" / "worker.py").write_text("def flush_queue(items):\n    return len(items)\n", encoding="utf-8")
        (repo / "pkg" / "audit.go").write_text(
            "package pkg\n\ntype MultiEmitter struct{}\n\nfunc NewWriterEmitter() *MultiEmitter { return nil }\n",
            encoding="utf-8",
        )
        (repo / "pkg" / "reader.go").write_text(
            "package pkg\n\nfunc NewJSONLineReader() {}\n",
            encoding="utf-8",
        )
        (repo / "web" / "sanitizer.ts").write_text(
            "export function transformStyleAttributes(el: HTMLElement): void {}\n",
            encoding="utf-8",
        )
        (repo / "web" / "billing.ts").write_text(
            "export function renderRenewalNotice(plan: string): string { return plan; }\n",
            encoding="utf-8",
        )
        for i in range(40):
            (repo / "pkg" / f"extra_{i:02d}.py").write_text(f"def helper_fn_{i:02d}():\n    pass\n", encoding="utf-8")

        _git(repo, "add", ".")
        _git(repo, "-c", "user.name=Bench", "-c", "user.email=bench@example.invalid", "commit", "-qm", "base")
        commit = _git(repo, "rev-parse", "HEAD")

        # Natural-language / tokenized descriptions without explicit file paths.
        pairs = [
            (
                "Fix the parse config validation error on nested keys",
                "Update parse config interpolation for environment variables",
                "src/settings.py",
                "src/settings.py",
                1,
            ),
            (
                "Configure stdout emitter with NewWriterEmitter for multi backend audit",
                "Validate NewWriterEmitter error aggregation on close",
                "pkg/audit.go",
                "pkg/audit.go",
                1,
            ),
            (
                "Rewrite inline height in transform style attributes for HTML emails",
                "Sanitize fixed position in transform style attributes during email prep",
                "web/sanitizer.ts",
                "web/sanitizer.ts",
                1,
            ),
            (
                "Fix the parse config validation error on nested keys",
                "Improve batch flush queue retry handling",
                "src/settings.py",
                "src/worker.py",
                0,
            ),
            (
                "Configure stdout emitter with NewWriterEmitter for multi backend audit",
                "Support 10 MiB lines in NewJSONLineReader",
                "pkg/audit.go",
                "pkg/reader.go",
                0,
            ),
            (
                "Rewrite inline height in transform style attributes for HTML emails",
                "Show discounted period in render renewal notice",
                "web/sanitizer.ts",
                "web/billing.ts",
                0,
            ),
        ]

        variants = {
            "path_only": None,
            "python_exact": HybridPairAdapter(repo, commit, top_k=5, multi_lang=False, enable_token_symbols=False),
            "multilang_exact": HybridPairAdapter(repo, commit, top_k=5, multi_lang=True, enable_token_symbols=False),
            "multilang_tokenized": HybridPairAdapter(repo, commit, top_k=5, multi_lang=True, enable_token_symbols=True),
        }
        all_paths = list(variants["multilang_tokenized"]._index.paths)

        summary: dict[str, Any] = {}
        for name, adapter in variants.items():
            labels, scores, times, recalls_5, recalls_10 = [], [], [], [], []
            for task_a, task_b, target_a, target_b, label in pairs:
                if adapter is None:
                    start = time.perf_counter()
                    ra = [{"path": p, "score": s} for p, s in predict_files_tfidf(task_a, all_paths, top_k=10)]
                    rb = [{"path": p, "score": s} for p, s in predict_files_tfidf(task_b, all_paths, top_k=10)]
                    elapsed = time.perf_counter() - start
                    left = {r["path"] for r in ra[:5] if r["score"] > 0}
                    right = {r["path"] for r in rb[:5] if r["score"] > 0}
                    score = len(left & right) / len(left | right) if (left | right) else 0.0
                else:
                    ra = adapter._index.rank(task_a, top_k=10)
                    rb = adapter._index.rank(task_b, top_k=10)
                    out = adapter.predict(task_a=task_a, task_b=task_b)
                    score = out["risk_score"]
                    elapsed = out["prediction_seconds"]

                labels.append(label)
                scores.append(score)
                times.append(elapsed)
                recalls_5.extend([target_a in [r["path"] for r in ra[:5]], target_b in [r["path"] for r in rb[:5]]])
                recalls_10.extend([target_a in [r["path"] for r in ra[:10]], target_b in [r["path"] for r in rb[:10]]])

            summary[name] = {
                "recall_at_5": sum(recalls_5) / len(recalls_5),
                "recall_at_10": sum(recalls_10) / len(recalls_10),
                "average_precision": float(average_precision_score(labels, scores)),
                "roc_auc": float(roc_auc_score(labels, scores)),
                "mean_prediction_seconds": sum(times) / len(times),
                "index_seconds": 0.0 if adapter is None else adapter.index_seconds,
            }
    return {"fixture_pairs": len(pairs), "variants": summary}


def evaluate_parallact_clones(repos_dir: Path, top_k: int = 5) -> dict[str, Any]:
    """Score ParallACT-12 pairs whose local Git clones contain the pinned base_commit."""
    features = json.loads((ROOT / "data" / "parallact-12" / "features.json").read_text(encoding="utf-8"))
    targets = json.loads((ROOT / "data" / "parallact-12" / "targets.json").read_text(encoding="utf-8"))
    target_by_id = {t["instance_id"]: t["label"] for t in targets}

    adapters: dict[tuple[Path, str], HybridPairAdapter] = {}
    scored_rows, scores, timings = [], {}, []
    skipped = []

    for feat in features:
        slug = feat["repo"].replace("/", "__")
        candidates = [repos_dir / slug, repos_dir / feat["repo"], repos_dir / feat["repo"].split("/")[-1]]
        repo_path = next((p for p in candidates if p.exists()), None)
        if repo_path is None:
            skipped.append({"instance_id": feat["instance_id"], "reason": "missing_clone"})
            continue

        key = (repo_path, feat["base_commit"])
        if key not in adapters:
            try:
                adapters[key] = HybridPairAdapter(repo_path, feat["base_commit"], top_k=top_k)
            except Exception as exc:
                skipped.append({"instance_id": feat["instance_id"], "reason": str(exc)})
                continue

        out = adapters[key].predict(task_a=feat["task_a"], task_b=feat["task_b"])
        iid = feat["instance_id"]
        scores[iid] = out["risk_score"]
        timings.append(out["prediction_seconds"])
        scored_rows.append({
            "instance_id": iid,
            "repo": feat["repo"],
            "task_a": feat["task_a"],
            "task_b": feat["task_b"],
            "label": target_by_id[iid],
        })

    eval_summary = None
    if len({r["repo"] for r in scored_rows}) >= 2:
        records = normalize_records(scored_rows)
        eval_summary = evaluate(records, scores, calibrated=False, n_boot=500, seed=0)

    return {
        "scored_pairs": len(scored_rows),
        "skipped": skipped,
        "unique_indexes": len(adapters),
        "total_index_seconds": sum(a.index_seconds for a in adapters.values()),
        "mean_prediction_seconds": (sum(timings) / len(timings)) if timings else None,
        "scores": scores,
        "evaluation": eval_summary,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=3, help="interleaved repeats for speed benchmark")
    parser.add_argument("--parallact-repos-dir", type=Path, default=None, help="optional dir of local ParallACT clones")
    parser.add_argument("--json", type=Path, default=None, help="optional output JSON path")
    args = parser.parse_args(argv)

    head_commit = _git(ROOT, "rev-parse", "HEAD")
    cg_pairs = [
        ("Update simulate_scheduling budget selection in scheduler.py", "Add rework penalty checks in test_scheduler.py"),
        ("Fix PinnedIndex path matrix caching in hybrid_file_predictor.py", "Update HybridPairAdapter contract tests"),
        ("Update TF-IDF LogisticRegressionBaseline in baselines.py", "Run sealed_split check in compare_predictors.py"),
        ("Freeze candidate brief hashes in harvest_prospective_pairs.py", "Validate development manifest schema"),
    ]

    speed = benchmark_repo_speed(ROOT, head_commit, cg_pairs, repeats=args.repeats)
    ablation = run_multilang_ablation()
    payload: dict[str, Any] = {
        "collisionguard_speed_benchmark": speed,
        "multilang_ablation_smoke": ablation,
    }
    if args.parallact_repos_dir is not None:
        payload["parallact_evaluation"] = evaluate_parallact_clones(args.parallact_repos_dir)

    print("=== CollisionGuard Repo Speed Benchmark ===")
    print(
        f"paths={speed['indexed_paths']} symbol_files={speed['indexed_symbol_files']} "
        f"index(legacy/cached)={speed['legacy_index_seconds'] * 1000:.1f}/"
        f"{speed['cached_index_seconds'] * 1000:.1f}ms | "
        f"uncached={speed['uncached_path_mean_seconds'] * 1000:.2f}ms/pair | "
        f"legacy={speed['legacy_pair_mean_seconds'] * 1000:.2f}ms/pair | "
        f"cached={speed['cached_pair_mean_seconds'] * 1000:.2f}ms/pair "
        f"({speed['query_speedup_vs_uncached']:.1f}x vs uncached, "
        f"{speed['cached_speedup_vs_legacy']:.1f}x vs legacy, "
        f"amortized={speed['cached_amortized_per_pair_seconds'] * 1000:.2f}ms/pair)"
    )
    print(
        f"risk matches: legacy-vs-uncached={speed['legacy_vs_uncached_risk_matches']} "
        f"cached-vs-legacy={speed['cached_vs_legacy_risk_matches']} (warm, matched inputs)"
    )

    print("\n=== Multi-Language Symbol Ablation (Synthetic 6-Pair Fixture) ===")
    print(f"{'Variant':<22} {'R@5':>6} {'R@10':>6} {'AP':>6} {'AUC':>6} {'Pair(ms)':>9} {'Idx(ms)':>8}")
    print("-" * 68)
    for name, row in ablation["variants"].items():
        print(
            f"{name:<22} {row['recall_at_5']:>6.3f} {row['recall_at_10']:>6.3f} "
            f"{row['average_precision']:>6.3f} {row['roc_auc']:>6.3f} "
            f"{row['mean_prediction_seconds'] * 1000:>9.2f} {row['index_seconds'] * 1000:>8.1f}"
        )

    if "parallact_evaluation" in payload:
        pe = payload["parallact_evaluation"]
        print(f"\n=== ParallACT-12 Local Clone Evaluation ===")
        print(f"scored={pe['scored_pairs']} skipped={len(pe['skipped'])}")
        if pe["evaluation"] is not None:
            ev = pe["evaluation"]
            print(f"AP={ev['average_precision']:.3f} PR-AUC={ev['pr_auc_trapezoid']:.3f}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"\nWrote JSON: {args.json}")


if __name__ == "__main__":
    main()
