"""Frozen-label scheduling simulation.

Evaluates the conflict-vs-concurrency tradeoff of gating parallel task pairs
by pre-execution conflict risk scores. Policies compare:
  - unrestricted_parallel -  run all pairs concurrently
  - conservative_serial -  serialize every pair
  - threshold / budget gating - serialize pairs above a risk cutoff

All labels and task durations are held fixed so this
measures dispatch-time tradeoff on recorded pairs rather than causal effects of
rescheduling live coding agents.
"""
from __future__ import annotations

import math
from typing import Any

from .schema import align_scores, normalize_label

DEFAULT_BUDGETS = (0.10, 0.20, 0.30, 0.50)
DEFAULT_THRESHOLDS = (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)
DEFAULT_REWORK_PENALTY = 2.0


def _validate_records_and_durations(
    records: list[dict[str, Any]],
    durations: list[tuple[float, float]] | dict[str, tuple[float, float]] | None,
) -> tuple[list[int], list[tuple[float, float]]]:
    if not records:
        raise ValueError("records must be non-empty")
    labels = [normalize_label(r["label"]) for r in records]

    if durations is None:
        return labels, [(1.0, 1.0)] * len(records)

    if isinstance(durations, dict):
        missing = [r["instance_id"] for r in records if r["instance_id"] not in durations]
        if missing:
            raise ValueError(f"missing durations for instance_id(s): {missing[:3]}")
        pairs = [durations[r["instance_id"]] for r in records]
    else:
        pairs = list(durations)
        if len(pairs) != len(records):
            raise ValueError(f"got {len(pairs)} durations for {len(records)} records")

    validated: list[tuple[float, float]] = []
    for pair in pairs:
        if len(pair) != 2:
            raise ValueError("each duration entry must be a (duration_a, duration_b) pair")
        da, db = float(pair[0]), float(pair[1])
        if not (math.isfinite(da) and math.isfinite(db)) or da < 0 or db < 0:
            raise ValueError(f"durations must be finite and non-negative, got {(da, db)}")
        validated.append((da, db))
    return labels, validated


def _validate_scores(records: list[dict[str, Any]], scores: list[float] | dict[str, float]) -> list[float]:
    aligned = align_scores(records, scores)
    for val in aligned:
        if not math.isfinite(val):
            raise ValueError(f"scores must be finite, got {val!r}")
    return aligned


def _validate_rework_penalty(rework_penalty: float) -> float:
    penalty = float(rework_penalty)
    if not math.isfinite(penalty) or penalty < 0:
        raise ValueError(f"rework_penalty must be finite and non-negative, got {rework_penalty!r}")
    return penalty


def select_by_threshold(scores: list[float], threshold: float) -> list[bool]:
    """Return True for each score >= threshold."""
    if math.isnan(threshold):
        raise ValueError("threshold must not be NaN")
    return [s >= threshold for s in scores]


def select_by_budget(scores: list[float], fraction: float) -> tuple[list[bool], float]:
    """Flag at most `fraction` of pairs without splitting tied scores.

    Returns (serialize_mask, cutoff_threshold). When fraction == 0.0, nothing
    is serialized; when fraction == 1.0, everything is serialized.
    """
    n = len(scores)
    if n == 0:
        raise ValueError("scores must be non-empty")
    if not math.isfinite(fraction) or fraction < 0.0 or fraction > 1.0:
        raise ValueError(f"fraction must be in [0, 1], got {fraction!r}")

    if fraction == 0.0:
        return [False] * n, float("inf")
    if fraction == 1.0:
        return [True] * n, min(scores)

    max_flagged = math.floor(fraction * n)
    if max_flagged == 0:
        return [False] * n, float("inf")

    # Group indices by distinct score descending so ties move together
    groups: dict[float, list[int]] = {}
    for idx, val in enumerate(scores):
        groups.setdefault(val, []).append(idx)

    mask = [False] * n
    flagged = 0
    cutoff = float("inf")
    for score_val in sorted(groups, reverse=True):
        idxs = groups[score_val]
        if flagged + len(idxs) > max_flagged:
            break
        for idx in idxs:
            mask[idx] = True
        flagged += len(idxs)
        cutoff = score_val
    return mask, cutoff


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else float("nan")


def simulate_schedule(
    records: list[dict[str, Any]],
    scores: list[float] | dict[str, float],
    serialize_mask: list[bool],
    *,
    policy_name: str = "custom",
    threshold: float | None = None,
    target_fraction: float | None = None,
    durations: list[tuple[float, float]] | dict[str, tuple[float, float]] | None = None,
    rework_penalty: float = DEFAULT_REWORK_PENALTY,
) -> dict[str, Any]:
    """Compute conflict-avoidance and latency metrics for a fixed serialization mask."""
    labels, dur_pairs = _validate_records_and_durations(records, durations)
    _validate_scores(records, scores)
    penalty = _validate_rework_penalty(rework_penalty)
    if len(serialize_mask) != len(records):
        raise ValueError(f"got mask of length {len(serialize_mask)} for {len(records)} records")

    n = len(records)
    total_conflicts = sum(labels)
    tp = fp = tn = fn = 0
    base_parallel_total = 0.0
    base_serial_total = 0.0
    dispatch_total = 0.0
    effective_total = 0.0

    for label, serialized, (da, db) in zip(labels, serialize_mask, dur_pairs):
        t_par = max(da, db)
        t_ser = da + db
        base_parallel_total += t_par
        base_serial_total += t_ser

        if serialized:
            dispatch_total += t_ser
            effective_total += t_ser
            if label == 1:
                tp += 1
            else:
                fp += 1
        else:
            dispatch_total += t_par
            effective_total += t_par + (penalty if label == 1 else 0.0)
            if label == 1:
                fn += 1
            else:
                tn += 1

    serialized_pairs = tp + fp
    parallel_pairs = tn + fn
    added_delay_total = dispatch_total - base_parallel_total
    unrestricted_effective_mean = (base_parallel_total + penalty * total_conflicts) / n
    serial_effective_mean = base_serial_total / n

    prevalence = total_conflicts / n
    serialized_conflict_rate = _safe_div(tp, serialized_pairs)
    lift = _safe_div(serialized_conflict_rate, prevalence) if not math.isnan(serialized_conflict_rate) else float("nan")
    breakeven_rework = _safe_div(added_delay_total, tp)

    return {
        "policy": policy_name,
        "threshold": threshold,
        "target_fraction": target_fraction,
        "total_pairs": n,
        "total_conflicts": total_conflicts,
        "prevalence": prevalence,
        "serialized_pairs": serialized_pairs,
        "parallel_pairs": parallel_pairs,
        "serialization_rate": serialized_pairs / n,
        "concurrency_rate": parallel_pairs / n,
        "conflicts_avoided": tp,
        "missed_conflicts": fn,
        "unnecessary_serializations": fp,
        "clean_parallel": tn,
        "conflicts_avoided_rate": _safe_div(tp, total_conflicts),
        "missed_conflict_rate": _safe_div(fn, total_conflicts),
        "parallel_conflict_rate": _safe_div(fn, parallel_pairs),
        "serialized_conflict_rate": serialized_conflict_rate,
        "lift_over_base_rate": lift,
        "base_parallel_time_mean": base_parallel_total / n,
        "base_serial_time_mean": serial_effective_mean,
        "dispatch_makespan_total": dispatch_total,
        "dispatch_makespan_mean": dispatch_total / n,
        "added_delay_total": added_delay_total,
        "added_delay_mean": added_delay_total / n,
        "breakeven_rework_penalty": breakeven_rework,
        "rework_penalty": penalty,
        "effective_time_total": effective_total,
        "effective_time_mean": effective_total / n,
        "effective_time_delta_vs_parallel": (effective_total / n) - unrestricted_effective_mean,
        "effective_time_delta_vs_serial": (effective_total / n) - serial_effective_mean,
    }


def simulate_baselines(
    records: list[dict[str, Any]],
    *,
    durations: list[tuple[float, float]] | dict[str, tuple[float, float]] | None = None,
    rework_penalty: float = DEFAULT_REWORK_PENALTY,
) -> dict[str, dict[str, Any]]:
    """Simulate the two non-predictive extremes: unrestricted parallel and full serial."""
    zeros = [0.0] * len(records)
    return {
        "unrestricted_parallel": simulate_schedule(
            records,
            zeros,
            [False] * len(records),
            policy_name="unrestricted_parallel",
            threshold=float("inf"),
            target_fraction=0.0,
            durations=durations,
            rework_penalty=rework_penalty,
        ),
        "conservative_serial": simulate_schedule(
            records,
            zeros,
            [True] * len(records),
            policy_name="conservative_serial",
            threshold=float("-inf"),
            target_fraction=1.0,
            durations=durations,
            rework_penalty=rework_penalty,
        ),
    }


def random_baseline_expected(
    records: list[dict[str, Any]],
    serialization_rate: float,
    *,
    durations: list[tuple[float, float]] | dict[str, tuple[float, float]] | None = None,
    rework_penalty: float = DEFAULT_REWORK_PENALTY,
) -> dict[str, Any]:
    """Exact analytic expectation for randomly serializing `serialization_rate` of pairs."""
    if not math.isfinite(serialization_rate) or serialization_rate < 0.0 or serialization_rate > 1.0:
        raise ValueError(f"serialization_rate must be in [0, 1], got {serialization_rate!r}")
    labels, dur_pairs = _validate_records_and_durations(records, durations)
    penalty = _validate_rework_penalty(rework_penalty)

    n = len(records)
    total_conflicts = sum(labels)
    prevalence = total_conflicts / n
    f = float(serialization_rate)

    base_parallel_mean = sum(max(da, db) for da, db in dur_pairs) / n
    base_serial_mean = sum(da + db for da, db in dur_pairs) / n
    added_delay_mean = f * (base_serial_mean - base_parallel_mean)
    dispatch_mean = base_parallel_mean + added_delay_mean
    effective_mean = dispatch_mean + (1.0 - f) * prevalence * penalty
    unrestricted_effective_mean = base_parallel_mean + prevalence * penalty

    return {
        "policy": "random_expected",
        "target_fraction": f,
        "total_pairs": n,
        "total_conflicts": total_conflicts,
        "prevalence": prevalence,
        "serialization_rate": f,
        "concurrency_rate": 1.0 - f,
        "conflicts_avoided": f * total_conflicts,
        "missed_conflicts": (1.0 - f) * total_conflicts,
        "conflicts_avoided_rate": f if total_conflicts > 0 else float("nan"),
        "missed_conflict_rate": (1.0 - f) if total_conflicts > 0 else float("nan"),
        "parallel_conflict_rate": prevalence if f < 1.0 else float("nan"),
        "serialized_conflict_rate": prevalence if f > 0.0 else float("nan"),
        "lift_over_base_rate": 1.0 if f > 0.0 and total_conflicts > 0 else float("nan"),
        "dispatch_makespan_mean": dispatch_mean,
        "added_delay_mean": added_delay_mean,
        "rework_penalty": penalty,
        "effective_time_mean": effective_mean,
        "effective_time_delta_vs_parallel": effective_mean - unrestricted_effective_mean,
        "effective_time_delta_vs_serial": effective_mean - base_serial_mean,
    }


def sweep_budgets(
    records: list[dict[str, Any]],
    scores: list[float] | dict[str, float],
    budgets: tuple[float, ...] | list[float] = DEFAULT_BUDGETS,
    *,
    durations: list[tuple[float, float]] | dict[str, tuple[float, float]] | None = None,
    rework_penalty: float = DEFAULT_REWORK_PENALTY,
) -> list[dict[str, Any]]:
    """Simulate gating at each top-fraction serialization budget."""
    aligned = _validate_scores(records, scores)
    results = []
    for frac in budgets:
        mask, cutoff = select_by_budget(aligned, frac)
        row = simulate_schedule(
            records,
            aligned,
            mask,
            policy_name=f"top_{round(frac * 100)}pct",
            threshold=cutoff,
            target_fraction=float(frac),
            durations=durations,
            rework_penalty=rework_penalty,
        )
        row["random_expected"] = random_baseline_expected(
            records,
            row["serialization_rate"],
            durations=durations,
            rework_penalty=rework_penalty,
        )
        results.append(row)
    return results


def sweep_thresholds(
    records: list[dict[str, Any]],
    scores: list[float] | dict[str, float],
    thresholds: tuple[float, ...] | list[float] = DEFAULT_THRESHOLDS,
    *,
    durations: list[tuple[float, float]] | dict[str, tuple[float, float]] | None = None,
    rework_penalty: float = DEFAULT_REWORK_PENALTY,
) -> list[dict[str, Any]]:
    """Simulate gating at each explicit score threshold."""
    aligned = _validate_scores(records, scores)
    results = []
    for thr in thresholds:
        mask = select_by_threshold(aligned, float(thr))
        row = simulate_schedule(
            records,
            aligned,
            mask,
            policy_name=f"threshold_{thr:.2f}",
            threshold=float(thr),
            target_fraction=None,
            durations=durations,
            rework_penalty=rework_penalty,
        )
        row["random_expected"] = random_baseline_expected(
            records,
            row["serialization_rate"],
            durations=durations,
            rework_penalty=rework_penalty,
        )
        results.append(row)
    return results


def compare_schedulers(
    records: list[dict[str, Any]],
    scores_by_model: dict[str, list[float] | dict[str, float]],
    *,
    budgets: tuple[float, ...] | list[float] = DEFAULT_BUDGETS,
    durations: list[tuple[float, float]] | dict[str, tuple[float, float]] | None = None,
    rework_penalty: float = DEFAULT_REWORK_PENALTY,
) -> dict[str, Any]:
    """Compare non-predictive policies and multiple risk predictors on identical records."""
    if not scores_by_model:
        raise ValueError("scores_by_model must be non-empty")
    baselines = simulate_baselines(records, durations=durations, rework_penalty=rework_penalty)
    models = {
        name: sweep_budgets(
            records,
            scores,
            budgets=budgets,
            durations=durations,
            rework_penalty=rework_penalty,
        )
        for name, scores in scores_by_model.items()
    }
    return {
        "n_pairs": len(records),
        "n_conflicts": baselines["unrestricted_parallel"]["total_conflicts"],
        "n_repos": len({r["repo"] for r in records}),
        "prevalence": baselines["unrestricted_parallel"]["prevalence"],
        "rework_penalty": float(rework_penalty),
        "budgets": [float(b) for b in budgets],
        "baselines": baselines,
        "models": models,
    }
