# Evaluation tools

Code lives in `src/evaltools/`, tests in `tests/test_evaltools_*.py` and
`tests/test_run_evaluation.py`. The original twelve-pair tools use the standard
library; the sealed comparison also uses scikit-learn.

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

The natural cohort uses a frozen development and test split. `src/evaltools/sealed.py`
checks its manifest, pair ids and repository assignments. The comparison script
validates that both sides contain exactly the ids in that manifest.

### The split

A repository goes to the sealed test set when a hash of its name falls below a
fixed fraction (0.20). Every pair of a repository stays on one side. The rule
needs no task text, so anyone can recompute it from the public pair list. The
committed manifest
`data/natural-cohort-2026-11/sealed-split.json` records the rule, ids, digests and
caveats. The frozen repository list is also written to
`data/natural-cohort-2026-11/sealed-test-repositories.txt`.

```sh
python3 scripts/freeze_sealed_split.py
```

The freezer refuses to overwrite an existing manifest unless `--force` is used.
The freezer and scorer use the same cross-process lock. Freezing fails while a
scoring run is active and refuses after any scoring reservation has been written.

The older fixed 5-fold column in `hf/pairs.csv` is not this split. Fold 4 was
inspected during development, so it does not count as an untouched test.

The sealed split protects against tuning from the freeze onward. It does not
make the pairs unseen. They were used for earlier cross-validation and to build
the v0.2 product model, which was trained on every pair. Do not report that
artifact's scores on this split.

### Reproduce the comparison

```sh
python3 scripts/compare_predictors.py --stage all
```

The loader parses one source table that contains both sides. Before excluding
anything, the script checks every source pair id and repository against the
complete frozen manifest. It then excludes a pair from scoring when both titles
have the same `task_id` (the schema's SHA-256 of stripped task text). Those rows
stay in full-manifest verification and are excluded from both development and
sealed scoring without consulting labels. The report gives frozen, eligible,
and identical-task exclusion counts for each side. The historical distinct-task
benchmark excluded seven such pairs from 673.

Development fitting also hashes task text from every frozen sealed row, including
rows excluded from scoring, and removes any eligible development pair that
shares either task identity. Cross-validation, boosting selection, threshold
selection, and the final refit use the same purged development list. The report
states the final development CV denominator after both eligibility exclusions
and the cross-side task purge.

Sealed labels and model features do not enter development fitting, development
label counts, or development artifacts. The development stage uses sealed rows
only for manifest checks and task identities. A real `test` or `all` run writes
a durable `started` ledger entry before fitting, then holds the lock through
scoring and output writes. A failed or interrupted run stays in the ledger and
blocks another implicit run. `--allow-rerun` keeps earlier entries and fails
while a scorer or freezer holds the lock. The freezer uses this same lock.

The loader keeps every table pair instead of dropping rows that lack optional
file-footprint results. If a footprint is absent, the tree-size feature uses
`tree_files=0`, as `pair_features` defines. Side-specific development coverage
counts cover eligible development rows used after the task-identity purge.
Identical-task rows are excluded only after full manifest verification; the
development report's eligibility summary contains counts only, with no pair ids
or task text. Development output includes no sealed outcome metrics, IDs, or
task text.

```sh
python3 scripts/compare_predictors.py --stage dev --markdown docs/evaluation/comparison-dev.md
python3 scripts/compare_predictors.py --stage test --markdown docs/evaluation/comparison-test.md --plot docs/evaluation/figures/calibration-test.png
```

Add `--synthetic` to run either stage on invented data. Synthetic runs use the
same pipeline but do not write to the real ledger.

### The comparison

| Name | What it is |
| --- | --- |
| `prevalence` | tied development score equal to pooled observed development prevalence; sealed scoring uses the purged-development training rate |
| `tfidf` | cosine similarity of the two task texts |
| `logistic` | the six-feature logistic regression baseline |
| `boosting` | gradient boosting over the product feature set, settings chosen from a fixed grid |

Repository and task identities stay grouped within every development fold. The
script audits each train/validation fold for shared repositories, tasks, task
families and unordered task pairs. Shared identities are purged across the
development and sealed sides before those folds are built.

Development scores omit Brier, log loss and ECE. The boosting configuration and
supervised F1 thresholds use the same out-of-fold scores as their development
summaries, so those summaries are optimistic. For the sealed run, Platt
calibrators fit only on purged development out-of-fold scores. The boosting
setting was selected on those same development folds, so sealed log loss,
Brier and ECE evaluate the full procedure rather than a nested calibration
estimate. The script reports those measures and reliability tables against the
held-out sealed labels.

For development ranking, every pair receives the same score, set to the pooled
observed development conflict rate. This makes the no-skill baseline AP equal
to development prevalence and ROC AUC equal to 0.5 when both classes appear.
Sealed scoring keeps the training-rate baseline fitted on purged development
rows.

### Development-only comparison

On 2026-12-01, the `dev` stage scored 517 pairs from 526 frozen development
pairs. Six pairs with identical task titles were ineligible, and three more
shared a task identity with the sealed side and were purged. The scored set had
123 conflicts and 474 repository bootstrap clusters. The run used five grouped
folds and 1,000 repository resamples. It did not score the sealed stage.

| Predictor | AP (95% repository interval) | ROC AUC |
| --- | ---: | ---: |
| prevalence | 0.238 (0.203 to 0.276) | 0.500 |
| tfidf | 0.282 (0.230 to 0.358) | 0.513 |
| logistic | 0.259 (0.209 to 0.328) | 0.517 |
| boosting | 0.372 (0.305 to 0.455) | 0.642 |

The paired AP differences use the same 1,000 repository resamples.

| AP difference | Point | 95% interval |
| --- | ---: | ---: |
| tfidf minus prevalence | 0.044 | 0.007 to 0.106 |
| logistic minus prevalence | 0.021 | -0.013 to 0.080 |
| boosting minus prevalence | 0.134 | 0.079 to 0.205 |
| logistic minus tfidf | -0.022 | -0.063 to 0.015 |
| boosting minus tfidf | 0.091 | 0.005 to 0.173 |
| boosting minus logistic | 0.113 | 0.036 to 0.192 |

### Issue-title sensitivity

The earlier all-cohort timestamp screen reported 112 pairs and 17 conflicts
before development exclusion. It establishes issue creation before the earlier
PR, not before task dispatch. The local records link each selected issue through
a PR body and record issue and PR creation times. They do not record task
dispatch times, issue-title versions at dispatch, or stacked-pair and
branch-lineage status. The timestamp rule therefore identifies a retrospective
proxy. It does not establish that either title existed in its stored form before
task dispatch. The pair table has no stacking field, so no known stacked pairs
could be excluded.

After restricting to development IDs, 91 pairs met the fixed screen: two
distinct body-linked issue IDs, distinct nonempty stored issue titles, and both
issue creation times before the earlier PR. The set has 14 conflicts, 77 clean
pairs, 90 repositories, and 90 connected repository/task groups. A single
lowercase word-unigram TF-IDF cosine candidate was scored with IDF fit on the
combined training-fold titles. It used five grouped folds and 1,000 whole-group
bootstrap resamples with seed 20261201. No tuning was done.

| Measure | Value |
| --- | ---: |
| Candidate AP (95% group interval) | 0.154 (0.087 to 0.273) |
| Constant-score AP | 0.154 |
| Candidate minus constant AP (95% paired group interval) | 0.0003 (-0.0098 to 0.0923) |

The paired interval includes zero. This sensitivity run does not show an AP
gain, and its timing evidence does not support a pre-dispatch claim.
The script writes aggregate counts and metrics only. It does not write issue
titles, pair IDs, repositories, labels by pair, or per-pair scores.

Run the command from the repository root to reproduce the retrospective
sensitivity with the private source table and frozen split used above:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  timeout -k 10s 600s /home/satyal/cse-572/Project/.venv/bin/python \
  scripts/experiment_dev_issue_title_cosine.py \
  --table /home/satyal/cse-572/Project/data/private/research/natural-cohort-2026-11/table.json \
  --split data/natural-cohort-2026-11/sealed-split.json \
  --output /tmp/collisionguard-issue-title-aggregate.json
```

Other reported measures include average precision with repository-clustered
bootstrap intervals, ROC AUC, thresholded precision/recall/F1, and six paired
AP differences. The paired differences are exploratory and are not corrected for
multiple comparisons.

### Limits

- The sealed side is small. With few conflicts, intervals are wide.
- PR titles are written after coding starts, so they proxy pre-start task text.
- Labels merge final PR heads. Prevalence is not a population base rate.
- The cohort was used in earlier validation and product-model training.

## Frozen-label scheduling simulation

`src/evaltools/scheduler.py` and `scripts/simulate_scheduling.py` measure the
conflict-vs-concurrency tradeoff when gating parallel pairs with risk scores.
Policies compare `unrestricted_parallel` (run everything concurrently),
`conservative_serial` (serialize every pair), an analytic `random_expected`
baseline at the realized serialization rate, and tie-safe top-fraction gating.

Natural runs accept only development labels. Before reading any label or score,
the loader verifies the canonical frozen-manifest digest and checks every source
pair ID and repository against that manifest. The CLI has no sealed-test selector.
The default source remains `natural-title`:

```sh
python3 scripts/simulate_scheduling.py --source natural-title
python3 scripts/simulate_scheduling.py --source natural-file --rework-penalty 2.0
python3 scripts/simulate_scheduling.py --source natural-issue
python3 scripts/simulate_scheduling.py --source synthetic
```

Pass `--markdown` or `--json` to save reports, or `--plot` to save a
tradeoff curve. The natural loader rejects every split selector except `dev`.

Natural score files and figures are descriptive historical simulations from
before the sealed freeze. Their cached cohort-wide cross-validation fits may use
rows now assigned to the sealed side. Cached title features use PR titles written
after coding began. Do not describe these cached scores as development-fit or use
them to select predictors.

### Limits

- The simulation holds labels, patches and task durations fixed; it measures
  dispatch-time tradeoffs on recorded pairs rather than causal live-agent
  effects.
- Default unit durations (`1.0` parallel, `2.0` serial) and the assumed
  conflict `rework_penalty` of `2.0` are analytical parameters;
  `breakeven_rework_penalty` reports the minimum rework cost needed for a policy
  to beat unrestricted parallelism in effective time.
