"""Four-predictor comparison on the natural cohort with a sealed test split.

Predictors, all using only pre-start inputs (PR titles, repository metadata):
  prevalence  constant score equal to the development conflict rate
  tfidf       TF-IDF cosine similarity of the two task texts
  logistic    the six-feature logistic regression baseline
  boosting    gradient boosting over the product feature set

One command reproduces the whole comparison (development stage, then the sealed
test set scored once, then the report and plot):

    python3 scripts/compare_predictors.py --stage all

It needs the private task table. The two stages can also be run separately.
The development stage never touches the sealed test pairs:

    python3 scripts/compare_predictors.py --stage dev

It runs repository-grouped 5-fold cross-validation inside the development side,
picks the boosting settings from a small fixed grid on those folds, and fixes the
decision threshold (best F1 on out-of-fold scores) and the probability
calibration. The test stage then refits everything on the whole development side
and scores the sealed side once:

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
from evaltools.schema import normalize_records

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
    "Development averages are optimistic for boosting: its settings were picked on the same folds.",
    "The cohort was used for earlier cross-validation and for the v0.2 product model, so the "
    "sealed split protects against tuning from now on, not against earlier exposure.",
    "Paired differences across several predictor pairs are exploratory; none is corrected for "
    "multiple comparisons.",
)


# ---------------------------------------------------------------- data

def load_rows(table_path=TABLE, file_results_path=FILE_RESULTS):
    """Join the private task text to the public tree sizes, as the product trainer does."""
    from build_natural_cohort import verify_table  # needs duckdb; kept lazy for --synthetic
    table = json.loads(Path(table_path).read_text(encoding="utf-8"))
    verify_table(table)
    file_results = json.loads(Path(file_results_path).read_text(encoding="utf-8"))
    if file_results.get("table_sha256") != table["table_sha256"]:
        raise ValueError("file results belong to a different table")
    tree = {row["instance_id"]: row.get("tree_files", 0) for row in file_results["per_pair"]}
    pairs = {pair["instance_id"]: pair for pair in table["pairs"]}
    rows = []
    for iid in sorted(tree):
        pair = pairs[iid]
        a, b = pair["title_a"], pair["title_b"]
        if a.strip().casefold() == b.strip().casefold():
            continue
        rows.append({
            "instance_id": iid,
            "repo": pair["repo"],
            "label": 1 if pair["label"] == "conflict" else 0,
            "task_a": a,
            "task_b": b,
            "features": pair_features(
                a, b, language=pair.get("language"), tree_files=tree[iid],
                same_agent=pair["stratum"] == "same",
                agent_a=pair.get("agent_a"), agent_b=pair.get("agent_b")),
        })
    return rows, table["table_sha256"]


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


def score_boosting(train, test, config=None):
    config = config or BOOSTING_GRID[0]
    y = _labels(train)
    if len(set(y)) < 2:
        raise ValueError("boosting needs both classes in training")
    vectorizer = DictVectorizer(sparse=False)
    X = vectorizer.fit_transform([r["features"] for r in train])
    model = GradientBoostingClassifier(subsample=0.8, random_state=SEED, **config).fit(X, y)
    proba = model.predict_proba(vectorizer.transform([r["features"] for r in test]))[:, 1]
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


def crossfit_calibrated(oof, y, folds):
    """Platt-scale each fold with a calibrator fitted on the other folds' scores."""
    out = [None] * len(oof)
    for train, test in folds:
        calibrator = SigmoidCalibrator().fit([oof[i] for i in train], [y[i] for i in train])
        for i, value in zip(test, calibrator.predict([oof[i] for i in test])):
            out[i] = value
    return out


def summarize(records, raw, calibrated, threshold, n_boot, seed):
    """Ranking metrics use raw scores; probability metrics use calibrated scores."""
    y = [r["label"] for r in records]
    result = evaluate(records, raw, threshold=threshold, n_boot=n_boot, seed=seed,
                      calibrated=False)
    in_unit = all(0 <= v <= 1 for v in calibrated)
    return {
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
        "brier": m.brier_score(y, calibrated) if in_unit else float("nan"),
        "brier_constant": m.prevalence(y) * (1 - m.prevalence(y)),
        "log_loss": m.log_loss(y, calibrated) if in_unit else float("nan"),
        "ece": m.expected_calibration_error(y, calibrated) if in_unit else float("nan"),
        "reliability": m.reliability_table(y, calibrated) if in_unit else [],
        "warnings": [w for w in result["warnings"] if not w.startswith("repo ")],
    }


def paired_ap(records, raw_by_name, n_boot, seed):
    y = [r["label"] for r in records]
    repos = [r["repo"] for r in records]
    out = {}
    for a, b in PAIRED:
        out[f"{a}_minus_{b}"] = paired_difference(
            y, raw_by_name[a], raw_by_name[b], repos, m.average_precision, n_boot, seed)
    return out


def _score_rows(rows, records, raw, calibrated):
    return [dict({"instance_id": r["instance_id"], "repo": r["repo"], "label": r["label"]},
                 **{name: raw[name][i] for name in PREDICTORS},
                 **{f"{name}_calibrated": calibrated[name][i] for name in PREDICTORS})
            for i, r in enumerate(rows)]


# ---------------------------------------------------------------- stages

def analyse_dev(dev_rows, n_boot=1000, seed=SEED):
    """Cross-validate inside the development side. Test pairs never reach this function."""
    records = _records(dev_rows)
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
        scores = out_of_fold("boosting", dev_rows, folds, config)
        boosting_oof.append(scores)
        grid.append({"config": config, "average_precision": m.average_precision(y, scores)})
    selected = max(range(len(grid)), key=lambda k: (grid[k]["average_precision"], -k))

    rate = sum(y) / len(y)
    raw = {"prevalence": [rate] * len(y),
           "tfidf": out_of_fold("tfidf", dev_rows, folds),
           "logistic": out_of_fold("logistic", dev_rows, folds),
           "boosting": boosting_oof[selected]}
    calibrated = {"prevalence": list(raw["prevalence"])}
    thresholds = {"prevalence": rate}
    for name in ("tfidf", "logistic", "boosting"):
        calibrated[name] = crossfit_calibrated(raw[name], y, folds)
        thresholds[name] = best_f1_threshold(y, raw[name])

    models = {name: summarize(records, raw[name], calibrated[name], thresholds[name], n_boot, seed)
              for name in PREDICTORS}
    return {
        "stage": "dev",
        "records": len(records),
        "validation": {"scheme": "repository-grouped k-fold inside the development side",
                       "folds": N_SPLITS, "seed": seed, "leakage_audit_passed": True},
        "boosting": {"grid": grid, "selected_index": selected, "selected": grid[selected]["config"]},
        "thresholds": thresholds,
        "models": models,
        "paired_ap_differences": paired_ap(records, raw, n_boot, seed),
        "scores": _score_rows(dev_rows, records, raw, calibrated),
        "_oof": raw,            # kept in memory for the test stage; stripped before writing
        "_labels": y,
        "_folds": folds,
    }


def drop_shared_text(dev_rows, test_rows):
    """Remove development pairs whose task text also appears in a sealed pair.

    The split is by repository, so a generic title such as "Update README" can sit on
    both sides. The sealed set stays as frozen; only the training pairs shrink. Only
    task text is compared, never labels.
    """
    test_tasks = {t for r in _records(test_rows) for t in (r["task_a"], r["task_b"])}
    keep = [row for row, rec in zip(dev_rows, _records(dev_rows))
            if rec["task_a"] not in test_tasks and rec["task_b"] not in test_tasks]
    return keep, len(dev_rows) - len(keep)


def analyse_test(dev_rows, test_rows, dev, n_boot=1000, seed=SEED):
    """Refit on the development pairs and score the sealed pairs once."""
    y_dev = dev["_labels"]
    train_rows, dropped = drop_shared_text(dev_rows, test_rows)
    test_records = _records(test_rows)
    splits.assert_no_leakage(_records(train_rows), test_records)
    config = dev["boosting"]["selected"]

    raw = {name: SCORERS[name](train_rows, test_rows, config) for name in PREDICTORS}
    calibrated = {"prevalence": list(raw["prevalence"])}
    for name in ("tfidf", "logistic", "boosting"):
        calibrator = SigmoidCalibrator().fit(dev["_oof"][name], y_dev)
        calibrated[name] = calibrator.predict(raw[name])

    thresholds = dict(dev["thresholds"])
    thresholds["prevalence"] = raw["prevalence"][0]  # the constant flags every pair by definition
    models = {name: summarize(test_records, raw[name], calibrated[name],
                              thresholds[name], n_boot, seed) for name in PREDICTORS}
    return {
        "stage": "test",
        "records": len(test_records),
        "fit": {"train_pairs": len(train_rows), "dev_pairs": len(dev_rows),
                "dropped_for_shared_task_text": dropped, "boosting": config,
                "thresholds_from": "best F1 on development out-of-fold scores",
                "calibration": "Platt scaling fitted on development out-of-fold scores"},
        "models": models,
        "paired_ap_differences": paired_ap(test_records, raw, n_boot, seed),
        "scores": _score_rows(test_rows, test_records, raw, calibrated),
        "dev_models": {name: {k: dev["models"][name][k] for k in
                              ("average_precision", "ap_interval", "roc_auc", "prevalence")}
                       for name in PREDICTORS},
    }


# ---------------------------------------------------------------- output

def _f(value, digits=3):
    return "n/a" if value is None or (isinstance(value, float) and math.isnan(value)) \
        else f"{value:.{digits}f}"


def format_table(result):
    lines = [f"{'predictor':<11}{'AP':>7} {'95% interval':>16}{'AUC':>7}"
             f"{'prec':>7}{'recall':>7}{'F1':>7}{'Brier':>7}{'ECE':>7}"]
    for name in PREDICTORS:
        s = result["models"][name]
        c, ci = s["confusion"], s["ap_interval"]
        lines.append(
            f"{name:<11}{_f(s['average_precision']):>7} "
            f"{'[' + _f(ci['low']) + ', ' + _f(ci['high']) + ']':>16}{_f(s['roc_auc']):>7}"
            f"{_f(c['precision']):>7}{_f(c['recall']):>7}{_f(c['f1']):>7}"
            f"{_f(s['brier']):>7}{_f(s['ece']):>7}")
    any_model = result["models"]["prevalence"]
    lines.append(f"pairs {any_model['pairs']}, conflicts {any_model['conflicts']}, "
                 f"prevalence {_f(any_model['prevalence'])} "
                 f"(a constant score earns AP = prevalence; constant Brier "
                 f"{_f(any_model['brier_constant'])})")
    return "\n".join(lines)


def format_markdown(result, title):
    stage = result["stage"]
    rows = ["| Predictor | AP (95% interval) | AP minus prevalence | ROC AUC | Precision | Recall "
            "| F1 | Brier | ECE |", "|---|---|---|---|---|---|---|---|---|"]
    prevalence = result["models"]["prevalence"]["prevalence"]
    for name in PREDICTORS:
        s = result["models"][name]
        c, ci = s["confusion"], s["ap_interval"]
        rows.append(
            f"| {name} | {_f(s['average_precision'])} ({_f(ci['low'])} to {_f(ci['high'])}) "
            f"| {_f(s['average_precision'] - prevalence)} | {_f(s['roc_auc'])} "
            f"| {_f(c['precision'])} | {_f(c['recall'])} | {_f(c['f1'])} "
            f"| {_f(s['brier'])} | {_f(s['ece'])} |")
    diffs = ["| Difference in AP | Point | 95% interval |", "|---|---|---|"]
    for key, d in result["paired_ap_differences"].items():
        a, b = key.split("_minus_")
        diffs.append(f"| {a} minus {b} | {_f(d['point'])} | {_f(d['low'])} to {_f(d['high'])} |")
    constant = result["models"]["prevalence"]["brier_constant"]
    return "\n".join([
        f"# {title}", "",
        f"Stage: {stage}. Pairs {result['records']}. Repository-clustered bootstrap intervals.", "",
        *rows, "",
        f"Threshold: best F1 on development out-of-fold scores. Brier uses Platt-calibrated "
        f"scores; the constant-score Brier is {_f(constant)}.", "",
        *diffs, "",
        "Caveats:", *[f"- {c}" for c in result["caveats"]], ""])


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
    for name in PREDICTORS:
        rows = [r for r in result["models"][name]["reliability"] if r[2]]
        if rows:
            ax.plot([r[3] for r in rows], [r[4] for r in rows], marker="o", label=name)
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
    dev_rows, test_rows = sealed.split_rows(manifest, rows)
    print(f"{'synthetic' if args.synthetic else 'natural cohort'}: "
          f"{len(dev_rows)} development pairs, {len(test_rows)} sealed pairs "
          f"(manifest {manifest['manifest_sha256'][:12]})")
    if args.synthetic:
        print("Synthetic data: this checks the pipeline, not prediction quality.")

    opens_test = args.stage in ("test", "all")
    ledger = [] if args.synthetic else sealed.read_ledger(args.ledger)
    if opens_test and not args.synthetic:
        sealed.check_unopened(ledger, manifest["manifest_sha256"], args.allow_rerun)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dev = analyse_dev(dev_rows, n_boot=args.n_boot)
        test = analyse_test(dev_rows, test_rows, dev, n_boot=args.n_boot) if opens_test else None

    stamp = {
        "protocol_version": PROTOCOL_VERSION,
        "manifest_sha256": manifest["manifest_sha256"],
        "table_sha256": table_sha,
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
        _emit(test, "test", out_dir, reports)
    result = test if test is not None else dev

    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text("\n".join(reports), encoding="utf-8")
        print(f"wrote {args.markdown}")
    if args.plot:
        print(f"wrote {args.plot}" if plot_calibration(result, args.plot)
              else "matplotlib is not installed; skipped the calibration plot")
    if test is not None and not args.synthetic:
        sealed.append_ledger(args.ledger, {
            "run_at": test["generated_at"],
            "manifest_sha256": manifest["manifest_sha256"],
            "table_sha256": table_sha,
            "allow_rerun": args.allow_rerun,
            "test_pairs": len(test_rows),
            "boosting": dev["boosting"]["selected"],
            "results_sha256": _sha256_json(_public(test)),
        })
        print(f"recorded the run in {args.ledger}")
    return result


if __name__ == "__main__":
    main()
