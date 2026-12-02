# External SWE-rebench full-tree pairwise ranker: development result with attrition

Status, 2 December 2026: the prepared protocol and fixtures were used for one external development fit/check run after the private acquisition stopped with genuine attrition. 62 of 64 assigned fit rows and 31 of 32 assigned check rows were usable. The learned full-tree ranker reached higher top-5 recall than the fixed lexical ranker by point estimate, but the frozen paired gate failed because the conditional-recall interval included zero. Stage 2 was not run. The predeclared attrition and provenance amendment is [aux-swerebench-ranker-amendment.md](aux-swerebench-ranker-amendment.md).

## Experiment

This is a fixed full-tree learning-to-rank experiment, distinct from the historical sparse full-tree lexical token interaction:

- One dense feature vector per task-path pair, built only from the pre-start task text and pinned tree path inventory.
- Features are character retrieval score and rank, name retrieval score and rank, path, basename and directory token overlap, identifier match, explicit path match, five file-kind indicators, depth, basename length, tree IDF token overlap and path token count.
- Fit uses positive-versus-hard-and-hash-uniform-negative feature differences. Up to eight in-tree positives, five highest lexical hard negatives and five deterministic hash-uniform negatives per fit task, capped at 40 positive-negative pairs per task, with both orientations labelled 1 and 0.
- The model is a logistic regression without intercept, C=0.1, on standardized differences. Inference scores every eligible in-tree path. There is no fixed top-20 shortlist and no positive injection.
- The comparator is the existing fixed full-tree character path TF-IDF ranker on the identical top-5 budget.

No file contents, changed paths or labels enter candidate features.

## Stage contract

The default stage is `/home/satyal/collisionguard-private/aux-swerebench-dev-20261202`. The frozen runner requires:

- `--manifest PATH`
- `--manifest-sha256` matching the manifest file bytes
- `--authorize-run`

It validates an `aux-swerebench-dev-manifest-v1` manifest with 64 fit and 32 check tasks, disjoint repositories, excluded locked, natural and previous repository sets, `frozen_before_labels: true`, `sealed_included: false`, and a rows file whose SHA-256 matches the manifest. Each row must carry `task_id`, `split`, `repo`, `base_commit`, `tree_sha256`, `tree_paths`, `task_text`, `changed_paths` and `language`. The tree digest must match the sorted path inventory.

The acquisition writes `collisionguard-aux-swe-rebench-manifest-v1`, not the ranker schema. The adapter verifies the acquisition selection, protocol, exclusion set, checkpoint and staged JSONL digests, then writes a private derived stage. The real stage lost two fit rows and one check row to pinned base identity failures, so the frozen exact-count guard would refuse it. The attrition runner accepts the proven 62/31 usable rows and keeps the 64/32 assigned denominators. The acquisition manifest SHA-256 is `d98aa016f61d8ff8962b78ade1a5b8e06332d20cc43ab0f1277f0acf48489d42`. The derived manifest SHA-256 is `fbed03079f556e6a5517af925a8e8ae2ae6c0f274c4edaa3a6814ffe5adc911c`. The derived rows SHA-256 is `b3e2ce8518b0467e1b2fe8eb00d344c5757ce4199b962b48e1aed9929dbf4f92`.

## Check metrics and gate

The check split reports, for both learned and fixed rankers:

- recall over all recorded changed paths
- conditional recall over changed paths present in the tree
- precision at five, coverage, macro and micro summaries
- paired repository-cluster bootstrap intervals and task wins
- feature, scoring and fit latency, process count and peak RSS

Stage 2 was not run. It is allowed only if conditional in-tree recall delta is positive with a paired interval low above zero on at least 16 check tasks and the all-reference recall delta point estimate is nonnegative. If that gate passes, a later natural development conflict ranking must use the frozen external coefficients and apply at most one bounded convex blend weight learned in natural training folds. No threshold or tuning comes from the check split.

## Real external check

The run used the frozen feature set, pairwise fit and top-5 budget. The check
split is 31 of 32 assigned repository-distinct tasks. Three assigned rows failed
pinned base identity verification during acquisition: two fit rows and one
check row. They were not retried, replaced or imputed. The assigned
denominators stay 64 fit and 32 check.

| Check measure | Learned full-tree | Fixed character TF-IDF | Paired delta |
| --- | ---: | ---: | ---: |
| All-reference recall at 5 | 0.493 | 0.357 | +0.136 (95% interval -0.015 to +0.288) |
| Conditional in-tree recall at 5 | 0.495 | 0.363 | +0.132 (95% interval -0.020 to +0.287) |
| Precision at 5 | 0.226 | 0.200 | not tested |
| Coverage | 0.986 | 0.986 | not tested |

The paired intervals resample the 31 check repositories with 2,000 draws and
seed 20261204. The learned ranker won 11 of 31 check tasks on conditional
recall. Its point estimates are above the fixed ranker, but the conditional
interval low is below zero. The frozen stage-2 gate therefore failed. All 31
check tasks have an in-tree reference, so the gate's 16-task floor was met; the
failure is the uncertainty requirement, not the task count.

Fit used 62 tasks and 2,976 positive-minus-negative differences. No fit task
was skipped. The fitted coefficients and scalers are in the result JSON.

| Runtime measure | Learned | Fixed |
| --- | ---: | ---: |
| Fit seconds | 0.068 | not applicable |
| Check candidate build total | 2.481 s | included in fixed scoring |
| Per-task p50 | 0.035 s | 0.014 s |
| Per-task p95 | 0.303 s | 0.038 s |
| Total wall seconds | 9.25 | 9.25 |
| Peak RSS | 149,364 KB | 149,364 KB |

The run used one process and one BLAS thread. The learned path scores every
eligible in-tree path, so its latency includes the character retrieval, name
retrieval and 18-feature construction that the fixed comparator does not need.
This is a compute cost, not a quality claim.

The check outcome is external development data reconstructed from SWE-rebench
reference changed paths. It is not an independent dispatch outcome, a sealed
label or a natural-cohort pair result. No solver or LLM call was made and no
threshold or blend was selected from the check split.

## Fixture evidence

The synthetic fixture has 64 fit and 32 check tasks, 32 distinct check repositories, six paths per tree and a mix of in-tree and missing changed paths. It runs the same validation, pairwise fit and check path as the real stage.

| Fixture measure | Value |
| --- | ---: |
| Fit / check tasks | 64 / 32 |
| Feature width | 18 |
| Pairwise training tasks / differences | 64 / 640 |
| Fit seconds | 0.011 |
| Check candidate build seconds | 0.176 |
| Learned scoring p95 | 0.0076 s |
| Fixed scoring p95 | 0.0065 s |
| Total fixture seconds | 0.660 |
| Peak RSS | 132 MB |
| Stage-2 gate on synthetic fixture | false |

The fixture has no real signal separation, so its learned and fixed metrics are equal by construction. It is a plumbing and guard test, not model evidence. The output contains no task IDs, repository names, task text or paths. These timings are from one representative fixture run; clock values vary slightly between runs.

## Guard evidence

- The frozen reader refuses without `--authorize-run` and an exact manifest SHA-256.
- The adapter verified the frozen selection, protocol, exclusion set, checkpoint and staged JSONL digests before reading task text.
- The adapter rejects a changed acquisition manifest, a changed derived rows hash, a role mismatch, a repository overlap and fewer than 16 usable check rows. An unusable assigned row becomes recorded attrition, not a replacement.
- The retained acquisition tree phase used 197 of 200 requests and 4,155,806 of 67,108,864 bytes. A duplicate acquisition process started later from a fresh budget and was stopped; the amendment records the breach and the retained stage does not use its output.
- A later acquisition attempt wrote a 64/32 stage with 299 requests, an effective cap of 320 and 3 renamed repositories. That stage and its result are excluded as a unilateral cap extension; the addendum records the hashes.
- No sealed input, locked SWE-rebench outcome, pilot label, natural-cohort pair label or test patch was read.
- Feature tests show that changing `changed_paths` does not change candidate features.
- Fitted output is JSON coefficients and scalers, not a joblib or pickle.
- Committed output contains aggregate metrics, hashes and coefficients only. It contains no task IDs, repository names, task text or paths.

Protocol `aux-swerebench-ranker-dev-1`, self-hash `25625b8e3aa7f5b01d43525f076bc36df967fc9a9b0dbd0bcb7363f99c7cce69`. Runner SHA-256 `4bb0d6aaf698d08c211858383890feb8e79b0ee3e4a892adf8e6365683991755`. Module SHA-256 `32944ba81effe6d022c419b30f6b2175d5e8350edfd3c0998bdc1378f7bb983f`.

## Resource state

The host load was 2.3 before the real check, with about 4.2 GiB available. The check used one process, one BLAS thread, 9.25 seconds and 149,364 KB peak RSS. The acquisition tree phase was network-bound. The fixture used one process, one BLAS thread and 0.8 seconds.

## Exact commands

```sh
# Synthetic fixture and focused tests
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  /home/satyal/cse-572/Project/.venv/bin/python \
  scripts/experiment_aux_swerebench_ranker.py self-check

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  /home/satyal/cse-572/Project/.venv/bin/python -m unittest \
  tests.test_aux_swerebench_ranker tests.test_aux_swerebench_adapter

# Adapter: exact acquisition manifest hash and prompt-read authorization
ASHA=d98aa016f61d8ff8962b78ade1a5b8e06332d20cc43ab0f1277f0acf48489d42
STAGE=/home/satyal/collisionguard-private/aux-swerebench-dev-20261202
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  /home/satyal/cse-572/Project/.venv/bin/python \
  scripts/adapt_aux_swerebench_stage.py --stage "$STAGE" \
  --manifest "$STAGE/manifest.json" --manifest-sha256 "$ASHA" \
  --authorize-adapt verify

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  /home/satyal/cse-572/Project/.venv/bin/python \
  scripts/adapt_aux_swerebench_stage.py --stage "$STAGE" \
  --manifest "$STAGE/manifest.json" --manifest-sha256 "$ASHA" \
  --authorize-adapt write --out-dir derived-20261202

# Attrition-tolerant external fit/check
DSHA=fbed03079f556e6a5517af925a8e8ae2ae6c0f274c4edaa3a6814ffe5adc911c
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  /home/satyal/cse-572/Project/.venv/bin/python \
  scripts/experiment_aux_swerebench_ranker_attrition.py run \
  --stage "$STAGE/derived-20261202" \
  --manifest "$STAGE/derived-20261202/derived-manifest.json" \
  --manifest-sha256 "$DSHA" --authorize-run \
  --out data/natural-cohort-2026-11/aux-swerebench-ranker-attrition-check.json
```

The frozen runner `scripts/experiment_aux_swerebench_ranker.py` still requires
exactly 64 fit and 32 check rows. It was not used on the real stage because the
acquisition lost two fit rows and one check row to pinned base identity
failures. The attrition runner reuses its feature, fit and metric functions and
changes only the accepted row counts.

Focused tests for this stage: 13 pass. The full repository suite was not
re-run; the earlier preparation recorded 499 pass, 1 skip.

## Result and limits

The external comparison is complete. The learned full-tree ranker improved
top-5 recall by point estimate but did not clear the frozen paired gate. Stage 2
is not run. The gate failure is the conditional-recall interval low of -0.020,
not a task-count failure: all 31 usable check tasks have an in-tree reference.

The result does not establish a deployment gain, a population base rate or a
causal scheduling benefit. It is external development evidence from
reconstructed SWE-rebench reference changed paths, not an independent dispatch
outcome. A duplicate acquisition process exceeded the cumulative request cap
before it was stopped; the amendment records that breach and the retained stage
does not use its output. A later 64/32 stage used 299 requests against a planned
cap of 200 and resolved 3 renamed repositories; the
[addendum](aux-swerebench-ranker-amendment-addendum.md) records why that stage
and its result are excluded.

## Files

- `src/collisionguard/aux_swerebench_ranker.py`: frozen stage validation, dense path features, pairwise fit, full-tree scoring and check metrics.
- `scripts/experiment_aux_swerebench_ranker.py`: frozen self-check, validate and run commands with the authorization gate.
- `src/collisionguard/aux_swerebench_adapter.py`: acquisition schema verification, field mapping, attrition accounting and private derived stage.
- `scripts/adapt_aux_swerebench_stage.py`: adapter `verify` and `write` commands with a prompt-read gate.
- `scripts/experiment_aux_swerebench_ranker_attrition.py`: attrition-tolerant runner that reuses the frozen feature, fit and metric functions.
- `tests/test_aux_swerebench_ranker.py`: fixture, manifest hash, split/repository guard, feature independence and full-tree scoring tests.
- `tests/test_aux_swerebench_adapter.py`: adapter hash, mapping, attrition, check-floor and runner tests.
- `data/natural-cohort-2026-11/aux-swerebench-ranker-protocol.json`: frozen protocol.
- `data/natural-cohort-2026-11/aux-swerebench-ranker-attrition-check.json`: aggregate result and fitted coefficients.
- `docs/research/aux-swerebench-ranker-amendment.md`: predeclared attrition and provenance amendment.
- `docs/research/aux-swerebench-ranker-amendment-addendum.md`: excluded 64/32 cap-violating stage and result.
