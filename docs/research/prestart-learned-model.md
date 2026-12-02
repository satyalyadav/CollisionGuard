# Pre-start learned model: development result

Research note, 2 December 2026. Status: frozen development-only experiment on the canonical sealed development IDs. The learned text plus localization model did not beat the fixed path-overlap comparator, and it did not beat prevalence on average precision. The result is kept as a null. No sealed test was scored. The fixed +0.03 AP gain and the 25-conflict / 20-positive-repository confidence thresholds were predeclared before outcomes and then superseded by the user during the run. The negative reading rests on the matched estimates and paired uncertainty, not on those thresholds.

## Result

The benchmark has 90 retrospective pairs in 90 repositories, 15 conflicts and prevalence 0.167. Folds are repository-grouped, seed 0, and every fold held out whole repositories and whole repeated task titles. All text transforms, scalers and models were fit on training folds only.

| Candidate | AP | 95% repo interval | AP minus prevalence (95%) | AUC | Top-20% conflicts | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Path overlap (fixed) | 0.291 | 0.126 to 0.506 | +0.124 (-0.004 to +0.329) | 0.575 | 4.0 of 15 | 0.222 | 0.267 |
| Fixed text+path blend | 0.266 | 0.128 to 0.454 | +0.100 (+0.003 to +0.268) | 0.612 | 3.0 of 15 | 0.167 | 0.200 |
| Text TF-IDF cosine | 0.232 | 0.128 to 0.438 | +0.066 (-0.002 to +0.257) | 0.595 | 5.0 of 15 | 0.278 | 0.333 |
| Pair-text logistic | 0.152 | 0.089 to 0.293 | -0.015 (-0.044 to +0.108) | 0.410 | 2.0 of 15 | 0.111 | 0.133 |
| Agent ablation | 0.150 | 0.086 to 0.284 | -0.016 (-0.047 to +0.093) | 0.405 | 3.0 of 15 | 0.167 | 0.200 |
| Repo-metadata ablation | 0.149 | 0.087 to 0.290 | -0.018 (-0.049 to +0.102) | 0.396 | 2.0 of 15 | 0.111 | 0.133 |
| Primary text+path logistic | 0.148 | 0.086 to 0.283 | -0.018 (-0.048 to +0.094) | 0.399 | 2.0 of 15 | 0.111 | 0.133 |
| Path-only logistic | 0.148 | 0.086 to 0.289 | -0.018 (-0.049 to +0.097) | 0.391 | 2.0 of 15 | 0.111 | 0.133 |
| Fold-prevalence diagnostic | 0.148 | 0.089 to 0.224 | -0.019 (-0.026 to +0.004) | 0.372 | 1.0 of 15 | 0.056 | 0.067 |
| Bounded boosting | 0.144 | 0.081 to 0.292 | -0.022 (-0.058 to +0.106) | 0.332 | 3.0 of 15 | 0.167 | 0.200 |
| v0.2 architecture, dev refit | 0.121 | 0.076 to 0.222 | -0.045 (-0.070 to +0.046) | 0.273 | 1.0 of 15 | 0.056 | 0.067 |

The strongest valid matched comparator is the fixed path-overlap score. The primary model is 0.143 AP below it, with a paired repository interval of -0.338 to +0.030, and only 6.7 percent of resamples favor the primary. No candidate reaches the fixed +0.03 gain gate. The fixed blend is 0.025 AP below path overlap, with interval -0.129 to +0.040.

The primary model is at chance: AP 0.148 against prevalence 0.167, AUC 0.399. The agent ablation adds 0.002 AP and the repository-metadata ablation adds 0.001 AP. Neither changes the conclusion. The v0.2 architecture refit on issue text is worse, at AP 0.121 and AUC 0.273. Its native PR-title input is post-start, so this comparison uses the issue-text input family instead.

## Cohort support and superseded gates

The coordinator fixed these reporting gates before outcomes: held-out AP at least +0.03 over the strongest valid matched pre-start comparator, paired cluster intervals above zero for that difference and for AP minus prevalence, and at least 25 conflicts across 20 positive repositories for a confident claim. The user superseded the run-wide stopping limits and the fixed +0.03 and minimum-size thresholds during the run. The table keeps the predeclared observations for transparency; it is not the basis for stopping or for a positive claim now. The negative reading comes from the matched AP difference and its paired interval.

| Predeclared check | Observation | Reading |
| --- | --- | --- |
| 25 conflicts, 20 positive repositories | 15 conflicts, 90 repositories | Below the predeclared confidence size |
| +0.03 AP over strongest comparator | -0.143 (-0.338 to +0.030) | Negative point estimate |
| AP minus prevalence interval above zero | -0.018 (-0.048 to +0.094) | Includes zero |
| 20% budget, conflict recall at least 0.30 | 0.133 (2 of 15 expected) | Below target |
| Cold p95 at most 15 s | 11.9 s | Met |
| Scoring coverage at least 0.90 | 90 of 90 scored | Met |
| One process, one BLAS thread, no API spend | Yes | Met |

The text TF-IDF cosine score meets the 20 percent recall target on its own, at 5 of 15 conflicts, precision 0.278. Its AP-minus-prevalence interval still includes zero. The fixed path-overlap score captures 4 of 15 at the same budget. The primary captures 2 of 15, and its paired capture difference against path overlap is -2.0 conflicts, interval -6.0 to +2.0. A modest reproducible improvement would have been eligible after the supersession; this run did not produce one.

## Cohort and provenance

The frozen development side has 526 pair IDs in 481 repositories. Of those, 333 have a ready staged base snapshot and 144 have both linked issue titles plus distinct task text. The main benchmark keeps 90 pairs because both a ready snapshot and issue text are required. The drops are 239 pairs without both issue titles, 193 without a ready snapshot, and 4 with identical task text.

The strict sensitivity subset, where both issues were created before the earlier PR, has 60 pairs and 9 conflicts. The primary model reaches AP 0.157 and AUC 0.410 there, not better than chance. The same-agent stratum has 88 pairs and 14 conflicts and the primary reaches AP 0.144 and AUC 0.401. The cross-agent stratum has 2 pairs and 1 conflict, so it is reported as not viable.

The predeclared protocol counted 94 main pairs before fitting. That count did not apply the already-declared distinct-task-text rule; four rows repeat the same task on both sides. The correction to 90 pairs, 60 strict pairs, 144 text-only pairs and 95 strict text-only pairs was recorded in the protocol before any model fit or per-row score. No label was used for selection.

The text-only auxiliary cohort has 144 pairs, 26 conflicts and no snapshot requirement. TF-IDF cosine reaches AP 0.203, AUC 0.559 and AP minus prevalence +0.022 (-0.014 to +0.122); the pair-text logistic reaches AP 0.142 and AUC 0.359. On the 95-pair strict text-only subset (16 conflicts), cosine reaches AP 0.225 and AUC 0.604, and the pair-text logistic reaches AP 0.220 and AUC 0.428. With 26 and 16 conflicts these are descriptive only, not selection evidence.

Inputs were pinned by SHA-256: the sealed manifest `d1461ad2...`, the private table body `80b93e88...`, and the stage manifest `bd19b42e...`. The loader verifies the sealed manifest, drops every non-development ID before reading a label, and rechecks the ID set at label join. A sealed ID raises an error. No sealed label, test score or ledger entry exists in this run.

## Protocol correction

The corrected protocol hash is `3c91f3f349bc670a0cac6eebab60ec00562275f115e9753105444746edc7ec8a`. The original hash `d1ac42da...` covered the 94-pair count. The correction block is in `data/natural-cohort-2026-11/prestart-learned-protocol.json` and records that no model had been fit. Everything else, including candidates, folds, features, metrics and gates, was unchanged.

## Efficiency

The run used one process and one BLAS thread. Snapshot indexing took 107.5 s for all 90 archives, with a median of 0.39 s and a 95th percentile of 3.92 s. Localization over the indexed files took 1.43 s in total. Cross-validation fit time was 1.31 s for the primary across five folds and 8.08 s for the v0.2 refit. The process peaked at 312 MB RSS.

Latency has three distinct readings. Cold scoring, including archive hash, extraction and indexing, had a median of 0.49 s, a 95th percentile of 11.9 s and a maximum of 13.0 s on the 20-row sample. Warm end-to-end scoring, starting from an already indexed base and recomputing localization, text similarity and the model score, had a median of 0.009 s and a 95th percentile of 0.092 s, with a bound of 0.5 s. Scoring with precomputed features only had a median of 0.0023 s and a 95th percentile of 0.0044 s. The 0.004 s figure is not end-to-end latency. Cost was local CPU only, with zero API spend.

## Interpretation

The localization features are informative when left unsupervised: the fixed top-5 path overlap ranks better than any fitted model. Fitting turned the signal into noise on 15 conflicts. The regularized logistic on a 262,144-feature hashed text block plus 22 dense interactions, a shallow boosting model, the v0.2 ensemble, and a simple text logistic all landed at or below the fold-prevalence diagnostic. Adding agent identity or repository metadata did not help.

This is a negative result for the learned candidate as specified. The fixed blend has an AP-minus-prevalence interval above zero, but it is not the strongest comparator and it does not gain over path overlap. It is not a candidate for promotion on this evidence. The artifact is delivered because the frozen protocol requires a runnable candidate even when the result is negative, not because the model is recommended.

## Artifact safety correction

The first commit, `313888bd3`, stored the sorted 90 out-of-fold scores. That is row-level score data even though no pair IDs were attached, and the package brief excluded row-level outputs. The original commit and its full artifact are preserved on the private local branch `private/prestart-learned-original` and in the private research directory; they are not part of the replacement series.

The published artifact is a safe v2 replacement. It stores the same fitted text encoder, scaler and logistic coefficients, plus 12 coarse score quantile thresholds. It stores no individual out-of-fold scores. A migration command regenerated it from the preserved original state without refitting. The original and safe artifacts return identical conflict probabilities, percentiles and bands on the verification pair.

## Artifact and commands

The artifact is `models/collisionguard-prestart-dev-v1.joblib`, SHA-256 `365c3ca820c883f6a869e3e64a12ef1ec77df648333ae3bf0bc1515aa05baca9`, 374,482 bytes, with a sidecar JSON. It stores a hashing text representation with no vocabulary, a numeric IDF vector, a scaler, logistic coefficients, 12 coarse score quantiles and aggregate metadata. It stores no task text, pair IDs, repository names, labels or individual out-of-fold scores. This was checked against every development record.

The artifact is a joblib/pickle file. Loading one can execute code. Load only artifacts from a source you trust and verify the SHA-256 before use.

The inference entry point reads two task descriptions and a base directory or verified tar snapshot. It returns a probability, percentile and band, the shared top-5 paths and the largest dense contributions.

```sh
# Synthetic smoke, no private data
python scripts/prestart_learned_experiment.py smoke

# Development experiment, aggregate output only
python scripts/prestart_learned_experiment.py experiment \
  --out data/natural-cohort-2026-11/prestart-learned-experiment.json

# Refit the frozen candidate and write the artifact plus sidecar
python scripts/prestart_learned_experiment.py train \
  --out models/collisionguard-prestart-dev-v1.joblib

# Score two task descriptions against a local base checkout
python scripts/prestart_learned_experiment.py score \
  --model models/collisionguard-prestart-dev-v1.joblib \
  --text-a task-a.txt --text-b task-b.txt --repo /path/to/base
```

Run these with the locked environment and one thread:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python scripts/prestart_learned_experiment.py smoke
```

The 11 focused tests pass with `python -m unittest tests.test_prestart_learned -v`. The full repository suite result is recorded with the final commit. The experiment and training commands read private inputs from `/home/satyal/cse-572/Project/data/private` by default; `--private-root` or `COLLISIONGUARD_PRIVATE_ROOT` overrides that path.

## Limits

- The cohort is retrospective. Issue text is created before coding but may have changed after issue creation. Snapshots are normalized base archives, not Git checkouts.
- Fifteen conflicts cannot separate a real 0.03 gain from noise. The intervals are wide and the cohort is below the confident-claim size.
- Snapshots omit oversized files, gitlinks and ignored directories. Source-file counts and localization recall are lower bounds.
- The path localizer uses a fixed lexical ranker with weights taken from the prior source-snapshot experiment. It was not tuned here.
- The v0.2 comparison is a dev refit of the architecture on issue text. The native PR-title input is post-start and unavailable for a pre-start claim.
- Bootstrap intervals cover repository sampling only, not model-selection uncertainty.
- No sealed test was scored and no sealed label was read.
- The normalized stage cache covers 58 of the 86 strict-timing development candidates for which a finished anchored history cache retains a clone and anchor. A later label-free Git path extraction could test whether that improves coverage. This run did not expand or restart the frozen fit.

## Files

- `src/collisionguard/prestart_learned.py`: guard, snapshot reader, features, candidates, folds, metrics, artifact.
- `scripts/prestart_learned_experiment.py`: smoke, experiment, train and score commands.
- `tests/test_prestart_learned.py`: guard, snapshot, fold, budget, artifact and aggregate-privacy tests.
- `data/natural-cohort-2026-11/prestart-learned-protocol.json`: frozen protocol and correction.
- `data/natural-cohort-2026-11/prestart-learned-experiment.json`: aggregate result.
- `models/collisionguard-prestart-dev-v1.joblib` and `.json`: development artifact and sidecar.
- `docs/product/prestart-learned-dev-model-card.md`: model card.
