"""Four-predictor comparison on the natural cohort with a sealed test split.

Comparison methods use task text and repository metadata, plus a prevalence baseline:
  prevalence  one tied development score; sealed scoring uses the training rate
  tfidf       TF-IDF cosine similarity of the two task texts
  logistic    the six-feature logistic regression baseline
  boosting    gradient boosting over the product feature set

One command reproduces the whole comparison (development stage, then the sealed
test set scored once, then the report and plot):

    python3 scripts/compare_predictors.py --stage all

It needs the private task table. The two stages can also be run separately.
The development stage never touches the sealed test pairs:

    python3 scripts/compare_predictors.py --stage dev

It removes development pairs that share a normalized task identity with the
sealed side before grouped 5-fold cross-validation, boosting selection and
threshold selection. The test stage refits on those same purged development rows,
fits its calibrators from their out-of-fold scores and scores the sealed side
once:

    python3 scripts/compare_predictors.py --stage test

A ledger records the run; scoring the sealed set a second time needs
--allow-rerun and leaves the earlier entry in place.

    python3 scripts/compare_predictors.py --stage dev --synthetic

runs the same code on invented data to show that the pipeline works. Synthetic
numbers mean nothing.
"""

import argparse
import hashlib
import json
import math
import random
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import roc_auc_score

from baselines import LogisticRegressionBaseline, TfidfBaseline
from collisionguard.features import pair_features
from collisionguard.model import SigmoidCalibrator
from evaltools import metrics as m
from evaltools import sealed, splits
from evaltools.bootstrap import paired_difference
from evaltools.report import evaluate
from evaltools.schema import normalize_records, task_id

PROTOCOL_VERSION = "sealed-comparison-1"
PUBLIC_DIR = ROOT / "data/natural-cohort-2026-11"
TABLE = ROOT / "data/private/research/natural-cohort-2026-11/table.json"
FILE_RESULTS = PUBLIC_DIR / "file-predictor.json"
SEALED = PUBLIC_DIR / "sealed-split.json"
LEDGER = PUBLIC_DIR / "sealed-test-ledger.json"
DEFAULT_REPORT = ROOT / "docs/evaluation/four-predictor-comparison.md"
DEFAULT_PLOT = ROOT / "docs/evaluation/figures/calibration-test.png"

N_SPLITS = 5
SEED = 0
PREDICTORS = ("prevalence", "tfidf", "logistic", "boosting")
# Settings are fixed here so they are visible before any score exists. The
# development stage picks one by cross-validated average precision.
BOOSTING_GRID = (
    {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 2},
    {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3},
    {"n_estimators": 150, "learning_rate": 0.10, "max_depth": 2},
)
PAIRED = (
    ("tfidf", "prevalence"), ("logistic", "prevalence"), ("boosting", "prevalence"),
    ("logistic", "tfidf"), ("boosting", "tfidf"), ("boosting", "logistic"),
)
CAVEATS = (
    "Retrospective co-active PR pairs, not tasks dispatched from a common queue.",
    "PR titles are written when the PR opens, after coding has started; they proxy the task text.",
    "Labels are merges of final PR heads; prevalence is not a population base rate.",
    "Development boosting settings and supervised F1 thresholds use the same fold scores as "
    "their summaries, so those development metrics are optimistic.",
    "Development Brier, log loss and ECE are omitted because boosting selection is not nested "
    "inside the calibration folds.",
    "The sealed-run calibrator uses development-only scores after boosting settings were selected "
    "on the same folds; sealed log loss evaluates that full procedure.",
    "The loader parses one source table containing both sides. Development fitting receives only "
    "eligible, purged development rows. Identical-task exclusions use the schema task id; all "
    "sealed-side task identities still participate in the development purge. Sealed labels do not "
    "enter development fitting, aggregates or artifacts; held-out outcome metrics are computed "
    "only after the test run reserves the ledger.",
    "Pairs whose two task ids are identical remain in full manifest verification but are excluded "
    "from development fitting and sealed scoring. The report gives side-specific counts only.",
    "The cohort was used for earlier cross-validation and for the v0.2 product model, so the "
    "sealed split protects against tuning from now on, not against earlier exposure.",
    "Paired differences across several predictor pairs are exploratory; none is corrected for "
    "multiple comparisons.",
)


# ---------------------------------------------------------------- data

def rows_from_table(table, file_results=None):
    """Build all frozen candidates; missing optional footprints use tree_files=0."""
    pairs = table["pairs"]
    ids = [str(pair["instance_id"]) for pair in pairs]
    if len(ids) != len(set(ids)):
        raise ValueError("task table has duplicate instance ids")
    by_id = {str(pair["instance_id"]): pair for pair in pairs}

    footprints = {}
    if file_results is not None:
        for result in file_results.get("per_pair", []):
            iid = str(result["instance_id"])
            if iid not in by_id:
                raise ValueError(f"file results contain unknown pair id {iid}")
            if iid in footprints:
                raise ValueError(f"file results have duplicate pair id {iid}")
            if result.get("tree_files") is not None:
                footprints[iid] = result["tree_files"]

    rows = []
    for iid in sorted(by_id):
        pair = by_id[iid]
        a, b = pair["title_a"], pair["title_b"]
        rows.append({
            "instance_id": iid,
            "repo": pair["repo"],
            "label": 1 if pair["label"] == "conflict" else 0,
            "task_a": a,
            "task_b": b,
            "language": pair.get("language"),
            "tree_files": footprints.get(iid),
            "file_footprint_available": iid in footprints,
            "same_agent": pair.get("stratum") == "same",
            "agent_a": pair.get("agent_a"),
            "agent_b": pair.get("agent_b"),
        })
    return rows


def scorable_rows(rows):
    """Exclude identical normalized-task pairs without consulting labels."""
    eligible = [row for row in rows
                if task_id(row["task_a"]) != task_id(row["task_b"])]
    return eligible, len(rows) - len(eligible)


def load_rows(table_path=TABLE, file_results_path=FILE_RESULTS):
    """Join the private task text to optional public tree sizes."""
    from build_natural_cohort import verify_table  # needs duckdb; kept lazy for --synthetic
    table = json.loads(Path(table_path).read_text(encoding="utf-8"))
    verify_table(table)
    file_results = None
    if Path(file_results_path).is_file():
        file_results = json.loads(Path(file_results_path).read_text(encoding="utf-8"))
        if file_results.get("table_sha256") != table["table_sha256"]:
            raise ValueError("file results belong to a different table")
    return rows_from_table(table, file_results), table["table_sha256"]


def file_footprint_coverage(rows):
    """Report only the supplied side's optional file-footprint coverage."""
    tracked = [row for row in rows if "file_footprint_available" in row]
    if not tracked:
        return None
    available = sum(bool(row["file_footprint_available"]) for row in tracked)
    return {
        "available_pairs": available,
        "missing_pairs": len(tracked) - available,
        "fallback": "tree_files=0",
    }


def synthetic_rows(n_repos=90, seed=0):
    """Invented pairs with a planted rule: shared task type raises conflict odds."""
    rng = random.Random(seed)
    topics = {
        "docs": ["Update documentation for {x}", "Fix typos in the readme about {x}"],
        "tests": ["Add tests for {x}", "Improve test coverage of {x}"],
        "deps": ["Bump dependency versions for {x}", "Upgrade package {x}"],
        "ui": ["Restyle the {x} button", "Fix {x} layout in the frontend"],
        "api": ["Add an endpoint for {x}", "Change the {x} request handler"],
    }
    names = sorted(topics)
    languages = ["Python", "Go", "TypeScript", "Java"]
    agents = ["OpenAI_Codex", "Cursor", "Copilot"]
    rows = []
    for r in range(n_repos):
        repo = "synthetic/repo%03d" % r
        language = rng.choice(languages)
        for k in range(rng.choice((1, 1, 2, 3))):
            ta, tb = rng.choice(names), rng.choice(names)
            a = rng.choice(topics[ta]).format(x="module%d" % rng.randrange(100000))
            b = rng.choice(topics[tb]).format(x="module%d" % rng.randrange(100000))
            if a.casefold() == b.casefold():
                continue
            odds = 0.55 if ta == tb else 0.12
            agent_a, agent_b = rng.choice(agents), rng.choice(agents)
            rows.append({
                "instance_id": "syn-%03d-%d" % (r, k),
                "repo": repo,
                "label": int(rng.random() < odds),
                "task_a": a,
                "task_b": b,
                "features": pair_features(
                    a, b, language=language, tree_files=rng.randrange(50, 3000),
                    same_agent=agent_a == agent_b, agent_a=agent_a, agent_b=agent_b),
            })
    return rows


# ---------------------------------------------------------------- predictors

def _labels(rows):
    return [int(r["label"]) for r in rows]


def score_prevalence(train, test, config=None):
    rate = sum(_labels(train)) / len(train)
    return [rate] * len(test)


def score_tfidf(train, test, config=None):
    model = TfidfBaseline().fit([t for r in train for t in (r["task_a"], r["task_b"])])
    return [model.predict_score(r["task_a"], r["task_b"]) for r in test]


def score_logistic(train, test, config=None):
    model = LogisticRegressionBaseline().fit(
        [(r["task_a"], r["task_b"]) for r in train], _labels(train),
        [(r["repo"], r["repo"]) for r in train])
    return [model.predict_proba(r["task_a"], r["task_b"], r["repo"], r["repo"]) for r in test]


def _features(row):
    if "features" in row:
        return row["features"]
    return pair_features(
        row["task_a"], row["task_b"], language=row.get("language"),
        tree_files=row.get("tree_files"), same_agent=row.get("same_agent", False),
        agent_a=row.get("agent_a"), agent_b=row.get("agent_b"))


def score_boosting(train, test, config=None):
    config = config or BOOSTING_GRID[0]
    y = _labels(train)
    if len(set(y)) < 2:
        raise ValueError("boosting needs both classes in training")
    vectorizer = DictVectorizer(sparse=False)
    X = vectorizer.fit_transform([_features(r) for r in train])
    model = GradientBoostingClassifier(subsample=0.8, random_state=SEED, **config).fit(X, y)
    proba = model.predict_proba(vectorizer.transform([_features(r) for r in test]))[:, 1]
    return [float(v) for v in proba]


SCORERS = {"prevalence": score_prevalence, "tfidf": score_tfidf,
           "logistic": score_logistic, "boosting": score_boosting}


def _records(rows):
    return normalize_records([{
        "instance_id": r["instance_id"], "repo": sealed.repo_key(r["repo"]), "label": r["label"],
        "task_a": r["task_a"], "task_b": r["task_b"]} for r in rows])


def out_of_fold(name, rows, folds, config=None):
    scores = [None] * len(rows)
    for train, test in folds:
        part = SCORERS[name]([rows[i] for i in train], [rows[i] for i in test], config)
        for i, value in zip(test, part):
            scores[i] = value
    return scores


# ---------------------------------------------------------------- helpers

def _clean(value):
    """Replace nan and inf so the JSON stays valid."""
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def best_f1_threshold(y, s):
    """Score cut that maximizes F1 (highest cut wins ties)."""
    pos = sum(y)
    best, cut = -1.0, None
    for thr, tp, fp in m._curve(y, s):
        precision, recall = tp / (tp + fp), tp / pos
        f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
        if f1 > best:
            best, cut = f1, thr
    return cut


def _roc_auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")




def summarize(records, raw, threshold, n_boot, seed, calibrated=None):
    """Report ranking metrics; calibration metrics require held-out probabilities."""
    y = [r["label"] for r in records]
    result = evaluate(records, raw, threshold=threshold, n_boot=n_boot, seed=seed,
                      calibrated=False)
    summary = {
        "pairs": result["n"], "conflicts": result["positives"],
        "prevalence": result["prevalence"], "repositories": result["n_repos"],
        "average_precision": result["average_precision"],
        "ap_interval": result["ap_interval"],
        "pr_auc_trapezoid": result["pr_auc_trapezoid"],
        "roc_auc": _roc_auc(y, raw),
        "precision_at_recall_0_5": result["precision_at_recall"]["precision"],
        "recall_at_top_20pct": result["recall_at_budget"]["recall"],
        "threshold": threshold,
        "confusion": result["confusion"],
        "warnings": [w for w in result["warnings"] if not w.startswith("repo ")],
    }
    if calibrated is not None:
        in_unit = all(0 <= value <= 1 for value in calibrated)
        summary.update({
            "brier": m.brier_score(y, calibrated) if in_unit else float("nan"),
            "brier_constant": m.prevalence(y) * (1 - m.prevalence(y)),
            "log_loss": m.log_loss(y, calibrated) if in_unit else float("nan"),
            "ece": m.expected_calibration_error(y, calibrated) if in_unit else float("nan"),
            "reliability": m.reliability_table(y, calibrated) if in_unit else [],
        })
    return summary


def paired_ap(records, raw_by_name, n_boot, seed):
    y = [r["label"] for r in records]
    repos = [r["repo"] for r in records]
    out = {}
    for a, b in PAIRED:
        out[f"{a}_minus_{b}"] = paired_difference(
            y, raw_by_name[a], raw_by_name[b], repos, m.average_precision, n_boot, seed)
    return out


def _score_rows(rows, records, raw, calibrated=None):
    scores = []
    for i, record in enumerate(records):
        row = {"instance_id": record["instance_id"], "repo": record["repo"],
               "label": record["label"]}
        row.update({name: raw[name][i] for name in PREDICTORS})
        if calibrated is not None:
            row.update({f"{name}_calibrated": calibrated[name][i] for name in PREDICTORS})
        scores.append(row)
    return scores



# ---------------------------------------------------------------- stages

def analyse_dev(dev_rows, test_rows, n_boot=1000, seed=SEED):
    """Exclude identical-task pairs, then purge and cross-validate development rows."""
    eligible_dev_rows, dev_excluded = scorable_rows(dev_rows)
    eligible_test_rows, test_excluded = scorable_rows(test_rows)
    # Use every frozen sealed-side task identity for the privacy purge, including
    # rows excluded from scoring by the identical-task rule.
    train_rows, purged = drop_shared_task_identity(eligible_dev_rows, test_rows)
    records = _records(train_rows)
    y = [r["label"] for r in records]
    folds = splits.group_kfold(records, N_SPLITS, seed)
    for train, test in folds:
        splits.assert_no_leakage(splits.take(records, train), splits.take(records, test))
    for i, (train, test) in enumerate(folds):
        if len({y[j] for j in train}) < 2:
            raise ValueError(f"fold {i} trains on a single class; the development side is too small")

    grid = []
    boosting_oof = []
    for config in BOOSTING_GRID:
        scores = out_of_fold("boosting", train_rows, folds, config)
        boosting_oof.append(scores)
        grid.append({"config": config, "average_precision": m.average_precision(y, scores)})
    selected = max(range(len(grid)), key=lambda k: (grid[k]["average_precision"], -k))

    raw_oof = {"tfidf": out_of_fold("tfidf", train_rows, folds),
               "logistic": out_of_fold("logistic", train_rows, folds),
               "boosting": boosting_oof[selected]}
    # A pooled development ranking baseline must tie every row. Fold-specific
    # training rates would rank validation folds against one another.
    raw = {"prevalence": [m.prevalence(y)] * len(y), **raw_oof}
    thresholds = {"prevalence": 0.0}  # the constant baseline flags every pair
    for name in ("tfidf", "logistic", "boosting"):
        thresholds[name] = best_f1_threshold(y, raw[name])

    models = {name: summarize(records, raw[name], thresholds[name], n_boot, seed)
              for name in PREDICTORS}
    eligibility = {
        "development": {
            "frozen_pairs": len(dev_rows),
            "eligible_pairs": len(eligible_dev_rows),
            "identical_task_exclusions": dev_excluded,
        },
        "sealed_test": {
            "frozen_pairs": len(test_rows),
            "eligible_pairs": len(eligible_test_rows),
            "identical_task_exclusions": test_excluded,
        },
    }
    result = {
        "stage": "dev",
        "records": len(records),
        "input_dev_pairs": len(dev_rows),
        "eligibility": eligibility,
        "purged_shared_task_pairs": purged,
        "validation": {"scheme": "repository and task grouped k-fold inside purged development rows",
                       "folds": N_SPLITS, "seed": seed, "leakage_audit_passed": True},
        "boosting": {"grid": grid, "selected_index": selected, "selected": grid[selected]["config"]},
        "thresholds": thresholds,
        "models": models,
        "paired_ap_differences": paired_ap(records, raw, n_boot, seed),
        "scores": _score_rows(train_rows, records, raw),
        "_oof": raw_oof,              # used to fit the sealed-run calibrators
        "_labels": y,
        "_folds": folds,
        "_train_rows": train_rows,    # reused verbatim for the final refit
        "_input_dev_pairs": len(dev_rows),
        "_eligible_dev_pairs": len(eligible_dev_rows),
    }
    coverage = file_footprint_coverage(train_rows)
    if coverage is not None:
        result["optional_file_footprints"] = coverage
    return result


def drop_shared_task_identity(dev_rows, test_rows):
    """Purge dev pairs sharing a normalized task identity with the sealed side.

    Only stripped task-text identities are read from test rows. Labels, repository
    metadata and model features on the sealed side do not affect this filter.
    """
    test_tasks = {
        task_id(text)
        for row in test_rows
        for text in (row["task_a"], row["task_b"])
    }
    keep = [
        row for row in dev_rows
        if task_id(row["task_a"]) not in test_tasks
        and task_id(row["task_b"]) not in test_tasks
    ]
    return keep, len(dev_rows) - len(keep)


def analyse_test(test_rows, dev, n_boot=1000, seed=SEED):
    """Refit on the exact purged dev rows and score eligible sealed pairs."""
    train_rows = dev["_train_rows"]
    eligible_test_rows, excluded = scorable_rows(test_rows)
    expected_test_eligibility = dev["eligibility"]["sealed_test"]
    if (len(test_rows) != expected_test_eligibility["frozen_pairs"]
            or excluded != expected_test_eligibility["identical_task_exclusions"]):
        raise ValueError("sealed-side eligibility changed between development and scoring")
    test_records = _records(eligible_test_rows)
    splits.assert_no_leakage(_records(train_rows), test_records)
    config = dev["boosting"]["selected"]

    raw = {name: SCORERS[name](train_rows, eligible_test_rows, config) for name in PREDICTORS}
    calibrated = {"prevalence": list(raw["prevalence"])}
    for name in ("tfidf", "logistic", "boosting"):
        calibrator = SigmoidCalibrator().fit(dev["_oof"][name], dev["_labels"])
        calibrated[name] = calibrator.predict(raw[name])

    thresholds = dict(dev["thresholds"])
    thresholds["prevalence"] = raw["prevalence"][0]
    models = {
        name: summarize(test_records, raw[name], thresholds[name], n_boot, seed,
                        calibrated[name])
        for name in PREDICTORS
    }
    return {
        "stage": "test",
        "records": len(test_records),
        "eligibility": dev["eligibility"],
        "fit": {
            "train_pairs": len(train_rows),
            "dev_pairs": dev["_input_dev_pairs"],
            "eligible_dev_pairs": dev["_eligible_dev_pairs"],
            "dropped_for_shared_task_identities": dev["purged_shared_task_pairs"],
            "boosting": config,
            "thresholds_from": "best F1 on purged development out-of-fold scores",
            "calibration": "Platt scaling fitted on purged development out-of-fold scores",
        },
        "models": models,
        "paired_ap_differences": paired_ap(test_records, raw, n_boot, seed),
        "scores": _score_rows(eligible_test_rows, test_records, raw, calibrated),
        "dev_models": {
            name: {key: dev["models"][name][key] for key in
                   ("average_precision", "ap_interval", "roc_auc", "prevalence")}
            for name in PREDICTORS
        },
        "optional_file_footprints": {
            "development_fit": file_footprint_coverage(train_rows),
            "sealed_score": file_footprint_coverage(eligible_test_rows),
        },
    }


# ---------------------------------------------------------------- output

def _f(value, digits=3):
    return "n/a" if value is None or (isinstance(value, float) and math.isnan(value)) \
        else f"{value:.{digits}f}"


def format_table(result):
    lines = [f"{'predictor':<11}{'AP':>7} {'95% interval':>16}{'AUC':>7}"
             f"{'prec':>7}{'recall':>7}{'F1':>7}{'Brier':>7}{'LogLoss':>9}{'ECE':>7}"]
    for name in PREDICTORS:
        summary = result["models"][name]
        confusion, interval = summary["confusion"], summary["ap_interval"]
        lines.append(
            f"{name:<11}{_f(summary['average_precision']):>7} "
            f"{'[' + _f(interval['low']) + ', ' + _f(interval['high']) + ']':>16}"
            f"{_f(summary['roc_auc']):>7}"
            f"{_f(confusion['precision']):>7}{_f(confusion['recall']):>7}"
            f"{_f(confusion['f1']):>7}{_f(summary.get('brier')):>7}"
            f"{_f(summary.get('log_loss')):>9}{_f(summary.get('ece')):>7}")
    prevalence = result["models"]["prevalence"]
    constant_brier = prevalence.get("brier_constant")
    baseline_note = "a constant score earns AP = prevalence"
    if constant_brier is not None:
        baseline_note += f"; constant Brier {_f(constant_brier)}"
    lines.append(f"pairs {prevalence['pairs']}, conflicts {prevalence['conflicts']}, "
                 f"prevalence {_f(prevalence['prevalence'])} ({baseline_note})")
    return "\n".join(lines)


def format_markdown(result, title):
    stage = result["stage"]
    eligibility = result["eligibility"]
    eligibility_lines = [
        "Eligibility counts (frozen pairs, eligible pairs, identical-task exclusions):",
        ("- Development: {frozen_pairs}, {eligible_pairs}, {identical_task_exclusions}".format(
            **eligibility["development"])),
        ("- Sealed test: {frozen_pairs}, {eligible_pairs}, {identical_task_exclusions}".format(
            **eligibility["sealed_test"])),
    ]
    rows = [
        "| Predictor | AP (95% interval) | AP minus prevalence | ROC AUC | Precision | Recall "
        "| F1 | Brier | Log loss | ECE |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    prevalence = result["models"]["prevalence"]["prevalence"]
    for name in PREDICTORS:
        summary = result["models"][name]
        confusion, interval = summary["confusion"], summary["ap_interval"]
        rows.append(
            f"| {name} | {_f(summary['average_precision'])} "
            f"({_f(interval['low'])} to {_f(interval['high'])}) "
            f"| {_f(summary['average_precision'] - prevalence)} | {_f(summary['roc_auc'])} "
            f"| {_f(confusion['precision'])} | {_f(confusion['recall'])} "
            f"| {_f(confusion['f1'])} | {_f(summary.get('brier'))} "
            f"| {_f(summary.get('log_loss'))} | {_f(summary.get('ece'))} |")
    diffs = ["| Difference in AP | Point | 95% interval |", "|---|---|---|"]
    for key, difference in result["paired_ap_differences"].items():
        a, b = key.split("_minus_")
        diffs.append(
            f"| {a} minus {b} | {_f(difference['point'])} "
            f"| {_f(difference['low'])} to {_f(difference['high'])} |")
    if stage == "dev":
        calibration_note = (
            "Development Brier, log loss and ECE are omitted because boosting settings "
            "were selected on these folds. Development F1 thresholds are also selection "
            "diagnostics, not holdout estimates.")
    else:
        calibration_note = (
            "Brier, log loss and ECE use a Platt calibrator fitted on purged development "
            "out-of-fold scores. The constant-score Brier is "
            f"{_f(result['models']['prevalence'].get('brier_constant'))}.")
    prevalence_note = ("the pooled observed development conflict rate" if stage == "dev"
                       else "the full development conflict rate")
    denominator_note = (
        f"Development CV used {result['records']} records after cross-side task purging "
        f"removed {result['purged_shared_task_pairs']} of "
        f"{eligibility['development']['eligible_pairs']} eligible development pairs."
        if stage == "dev" else
        f"Sealed scoring used {result['records']} eligible test records."
    )
    return "\n".join([
        f"# {title}", "",
        f"Stage: {stage}. Records {result['records']}. Repository-clustered bootstrap intervals.", "",
        *eligibility_lines, "", denominator_note, "",
        *rows, "",
        "Supervised-model thresholds use best F1 on purged development out-of-fold scores. "
        f"Prevalence uses {prevalence_note}. {calibration_note}", "",
        *diffs, "",
        "Caveats:", *[f"- {caveat}" for caveat in result["caveats"]], ""])


def plot_calibration(result, path):
    """Reliability curves from the calibrated scores. Returns False if matplotlib is missing."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="0.6", linestyle="--", label="perfect")
    has_calibration = False
    for name in PREDICTORS:
        rows = [r for r in result["models"][name].get("reliability", []) if r[2]]
        has_calibration = has_calibration or bool(rows)
        if rows:
            ax.plot([r[3] for r in rows], [r[4] for r in rows], marker="o", label=name)
    if not has_calibration:
        plt.close(fig)
        return False
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed conflict rate")
    ax.set_title(f"Calibration, {result['stage']} stage")
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def _public(result):
    """Drop the in-memory working fields before writing."""
    return {k: v for k, v in result.items() if not k.startswith("_")}


def _write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(_clean(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256_json(payload):
    return hashlib.sha256(json.dumps(_clean(payload), sort_keys=True).encode("utf-8")).hexdigest()


def _emit(result, stage, out_dir, markdown_parts):
    """Print a stage's table and write its JSON. Markdown is collected for one report."""
    print(f"\n{stage.upper()} stage")
    print(format_table(result))
    if stage == "dev":
        print(f"boosting settings chosen on development folds: {result['boosting']['selected']}")
    for side_name in ("development", "sealed_test"):
        counts = result["eligibility"][side_name]
        print(f"{side_name}: {counts['frozen_pairs']} frozen, {counts['eligible_pairs']} "
              f"eligible, {counts['identical_task_exclusions']} identical-task exclusions")
    if stage == "dev":
        print(f"development CV records after cross-side task purge: {result['records']} "
              f"({result['purged_shared_task_pairs']} eligible pairs purged)")
    if out_dir:
        _write_json(out_dir / f"comparison-{stage}.json", _public(result))
        print(f"wrote {out_dir / ('comparison-' + stage + '.json')}")
    markdown_parts.append(format_markdown(result, f"Four-predictor comparison ({stage} stage)"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("dev", "test", "all"), required=True,
                        help="'all' runs dev, then scores the sealed test set once, then reports")
    parser.add_argument("--synthetic", action="store_true",
                        help="run on invented data; nothing is written unless --out-dir is given")
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--file-results", type=Path, default=FILE_RESULTS)
    parser.add_argument("--sealed", type=Path, default=SEALED)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--markdown", type=Path, default=None,
                        help="also write a Markdown report (default for --stage all: "
                             "docs/evaluation/four-predictor-comparison.md)")
    parser.add_argument("--plot", type=Path, default=None,
                        help="also write a calibration plot (default for --stage all: "
                             "docs/evaluation/figures/calibration-test.png)")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--allow-rerun", action="store_true")
    args = parser.parse_args(argv)

    if args.stage == "all" and not args.synthetic:
        args.markdown = args.markdown or DEFAULT_REPORT
        args.plot = args.plot or DEFAULT_PLOT

    if args.synthetic:
        rows, table_sha = synthetic_rows(), "synthetic"
        manifest = sealed.freeze(rows, source="synthetic")
        out_dir = args.out_dir
    else:
        rows, table_sha = load_rows(args.table, args.file_results)
        manifest = json.loads(args.sealed.read_text(encoding="utf-8"))
        out_dir = args.out_dir or PUBLIC_DIR
    dev_rows, test_rows = sealed.verify_against_rows(manifest, rows)
    print(f"{'synthetic' if args.synthetic else 'natural cohort'}: "
          f"{len(dev_rows)} frozen development pairs, {len(test_rows)} frozen sealed pairs "
          f"(manifest {manifest['manifest_sha256'][:12]})")
    if args.synthetic:
        print("Synthetic data: this checks the pipeline, not prediction quality.")

    opens_test = args.stage in ("test", "all")
    if opens_test and not args.synthetic:
        reservation = sealed.reserve_test_run(
            args.ledger, manifest["manifest_sha256"], args.allow_rerun,
            manifest_path=args.sealed,
            metadata={"table_sha256": table_sha, "test_pairs": len(test_rows)})
    else:
        from contextlib import nullcontext
        reservation = nullcontext(None)

    with reservation as reserved:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dev = analyse_dev(dev_rows, test_rows, n_boot=args.n_boot)
            test = analyse_test(test_rows, dev, n_boot=args.n_boot) if opens_test else None

        stamp = {
            "protocol_version": PROTOCOL_VERSION,
            "manifest_sha256": manifest["manifest_sha256"],
            "synthetic": args.synthetic,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "caveats": list(CAVEATS),
        }
        reports = []
        if args.stage in ("dev", "all"):
            dev.update(stamp)
            _emit(dev, "dev", out_dir, reports)
        if test is not None:
            test.update(stamp)
            test["table_sha256"] = table_sha
            _emit(test, "test", out_dir, reports)
        result = test if test is not None else dev

        if args.markdown:
            args.markdown.parent.mkdir(parents=True, exist_ok=True)
            args.markdown.write_text("\n".join(reports), encoding="utf-8")
            print(f"wrote {args.markdown}")
        if args.plot:
            print(f"wrote {args.plot}" if plot_calibration(result, args.plot)
                  else "calibration metrics are unavailable; skipped the calibration plot")
        if reserved is not None:
            reserved["results_sha256"] = _sha256_json(_public(test))
            reserved["boosting"] = dev["boosting"]["selected"]

    if reserved is not None:
        print(f"recorded the run in {args.ledger}")
    return result


if __name__ == "__main__":
    main()
