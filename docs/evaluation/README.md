# Evaluation tools

Code lives in `src/evaltools/`, tests in `tests/test_evaltools_*.py` and
`tests/test_run_evaluation.py`. The tools use only the standard library.

This page first covers the original twelve-pair demonstration tools, then the
[sealed split and four-predictor comparison](#sealed-split-and-four-predictor-comparison)
used for the natural cohort.

Two runnable entry points:

```sh
uv run --locked python src/eval_demo.py        # made-up scores, shows the leakage check catching a random split
uv run --locked python src/run_evaluation.py   # scores the baselines from src/run_baselines.py on the public twelve pairs
```

`run_evaluation.py` first audits the leave-one-repository-out folds used by
`run_baselines.py` for shared repositories, tasks and task pairs, then reports
metrics with repo-cluster bootstrap intervals. The numbers demonstrate that the
workflow runs. Twelve pairs cannot establish prediction accuracy.

## Input contract

One dict per task pair, following [local-record-format.md](../data/local-record-format.md):

| Field | Meaning |
| --- | --- |
| `instance_id` | Unique pair id |
| `repo` | Split group |
| `task_a`, `task_b` | Task text, or `task_a_id`, `task_b_id` if already hashed |
| `label` | `conflict` / `clean` (or 1 / 0) |
| `family` | Optional. Variants of one task, kept on one side of every split |
| `time` | Optional. Only used by the forward-time split |

Predictions are one score per pair, a list in record order or a dict by
`instance_id`. Higher means more conflict risk; use values in [0, 1] if you want
Brier score, log loss and calibration. Whoever builds a baseline only has to
produce those scores.

## What is checked

- `splits.group_kfold` and `holdout_split` tie together every pair that shares a
  repo, a task or a family, and never divide a group. Too few groups raises an
  error instead of producing a weaker split.
- `splits.assert_no_leakage` fails on shared instance ids, repos, tasks,
  families or unordered task pairs.
- `splits.forward_time_split` trains on earlier pairs and drops later pairs that
  share a task or family with training (optionally also seen repos).
- `metrics`: average precision and trapezoid PR-AUC (reported separately because
  they differ), precision at a recall target, recall at a review budget,
  confusion counts, Brier score, log loss, reliability table and ECE.
- `bootstrap`: resamples whole repos for intervals and for paired differences
  between two models.
- `report.evaluate` collects these and lists warnings (few repos, few positives,
  repos with no positives).

## Limits

- With the 12 verified ParallACT pairs across 8 repos there are 1 to 2 pairs
  per repo, so any result is a demonstration. The report warns about this.
- The ParallACT pairs carry no usable timestamps, so the forward-time split
  cannot be run on them.
- Undefined metrics (for example AP in a resample with no positives) are
  reported as nan or counted as skipped, never silently set to zero.

## Sealed split and four-predictor comparison

The natural cohort (673 pairs, 616 repositories) needs a test set that nobody
tunes against. `src/evaltools/sealed.py` freezes one, and
`scripts/compare_predictors.py` compares four predictors on it.

### The split

A repository goes to the sealed test set when a hash of its name falls below a
fixed fraction (0.20). Every pair of a repository stays on one side, so train and
test never share a repository. The rule needs no task text, so anyone can
recompute it from the public pair list. The committed manifest
`data/natural-cohort-2026-11/sealed-split.json` records the rule, the ids, their
digests and the caveats. Verification fails if the manifest was edited, if a pair
is missing or unknown, or if a repository sits on the wrong side.

```sh
python3 scripts/freeze_sealed_split.py     # once; refuses to overwrite, and refuses after the test set is scored
```

The manifest also holds the frozen repository lists (`dev_repositories`,
`test_repositories`) with digests, and the 135 sealed test repositories are written
one per line to `data/natural-cohort-2026-11/sealed-test-repositories.txt` so the
list can be read and diffed without opening the JSON. Verification fails if a pair
sits on a repository outside the list for its side.

The older fixed 5-fold column in `hf/pairs.csv` is not this split. Fold 4 was
inspected during development, so it does not count as an untouched test.

What sealed means here: no tuning, feature choice or model selection on the test
repositories from the freeze onward. It does not mean the pairs were never seen.
They were used for earlier cross-validation and to build the v0.2 product model,
and that artifact was trained on every pair, so its scores must not be reported on
this split.

### Reproduce the comparison with one command

```sh
python3 scripts/compare_predictors.py --stage all
```

This fits and selects everything on the development side, then scores the sealed
test set once, and writes `comparison-dev.json`, `comparison-test.json`,
`docs/evaluation/four-predictor-comparison.md` and a calibration plot. It needs the
private task table under `data/private/` (the public files hold ids, scores and
counts only). Scoring the sealed set a second time is refused unless you pass
`--allow-rerun`. The two stages can also be run separately, as below.

### The comparison

Predictors, using only PR titles and repository metadata:

| Name | What it is |
| --- | --- |
| `prevalence` | constant score equal to the development conflict rate |
| `tfidf` | cosine similarity of the two task texts |
| `logistic` | the six-feature logistic regression baseline |
| `boosting` | gradient boosting over the product feature set, settings chosen from a fixed grid of three |

Stage 1 never sees the sealed pairs. It runs repository-grouped 5-fold
cross-validation inside the development side, audits every fold for shared
repositories, tasks and pairs, picks the boosting settings, fixes each predictor's
decision threshold (best F1 on out-of-fold scores) and fits a Platt calibration.

```sh
python3 scripts/compare_predictors.py --stage dev --markdown docs/evaluation/comparison-dev.md --plot docs/evaluation/figures/calibration-dev.png
```

Stage 2 refits on the development side and scores the sealed side once.
Development pairs that share a task text with a sealed pair are dropped from
training, because the split is by repository and generic titles repeat across
repositories. The number dropped is written to the results. A ledger entry
(`sealed-test-ledger.json`) records the run; scoring again needs `--allow-rerun`
and keeps the earlier entry.

```sh
python3 scripts/compare_predictors.py --stage test --markdown docs/evaluation/comparison-test.md --plot docs/evaluation/figures/calibration-test.png
```

Add `--synthetic` to either stage to run the identical code on invented data.
That shows the pipeline works and nothing else.

### What is reported

- Average precision next to prevalence, with repository-clustered bootstrap
  intervals. A constant score earns exactly the prevalence.
- ROC AUC.
- Precision, recall and F1 at the threshold fixed on development data.
- Brier score and expected calibration error on Platt-calibrated scores, with the
  constant-score Brier alongside, plus reliability tables and an optional plot.
  Ranking metrics use the raw scores so calibration cannot reorder them.
- Paired differences in average precision for six predictor pairs. They are
  exploratory and not corrected for multiple comparisons.

The task text lives under `data/private/`, so the real run needs that file; the
public results contain scores and counts only.

### Limits

- The sealed side is small. Check `counts.test` in the manifest: with few conflicts
  the intervals are wide, and a single comparison will rarely separate predictors.
- PR titles are written after coding starts, so this is a proxy for pre-start text.
- Boosting settings are chosen on the same folds that report its development score,
  so that score is slightly optimistic. The sealed score is not affected.
- Labels merge final PR heads, and prevalence is not a population base rate.
