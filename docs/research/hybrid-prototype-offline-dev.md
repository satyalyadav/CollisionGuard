# Hybrid path/function offline development comparison

Research note, 1 December 2026. Status: bounded retrospective development comparison of the PR #4 hybrid predictor against its path-only control. The result is a null: the symbol boost did not improve discrimination. No sealed test was used, no model was trained and no source repository code was executed.

## Result

The sample has 60 retrospective pairs in 60 repositories: 12 conflicts and 48 clean pairs. Both methods use the same verified normalized archive snapshot and the same full issue text for each pair, at `top_k=5`. The hybrid adds the exact PR #4 symbol bonus; the path-only control has the same paths, TF-IDF, positive-score filtering, tie sort and Jaccard, with no symbols.

| Metric | Hybrid | Path-only |
| --- | ---: | ---: |
| Average precision | 0.2105 | 0.2118 |
| ROC AUC | 0.4523 | 0.4696 |
| Paired AP difference | -0.0013 | 95% CI -0.0084 to 0.0000 |
| Paired AUC difference | -0.0174 | 95% CI -0.0466 to 0.0000 |
| Conflict-path recall | 0.1417 (n=12) | 0.1417 (n=12) |

The point estimates are slightly worse for the hybrid, and both paired intervals include zero. This is not a meaningful improvement. The hybrid changed only two rows relative to the path-only scores: both changes raised risk, while 58 of 60 risk scores were equal and 56 of 60 positive path sets were equal. Top-k score ties occurred in two rows for each method; one row had no positive prediction for each method.

## Sensitivity and latency

The early-own-issue subset has 59 rows and 11 conflicts: AP is 0.2056 for both methods; AUC is 0.4261 for hybrid and 0.4432 for path-only. The stricter both-issues-before-the-earlier-PR subset has 44 rows and 8 conflicts: AP is 0.2093 for both; AUC is 0.4271 for hybrid and 0.4375 for path-only. Neither subset supports a hybrid gain.

Index median times were 0.0647 s for hybrid and 0.0502 s for path-only. First-score medians were about 0.063 s for both; warm-score medians were 0.0602 s and 0.0615 s. The hybrid index mean was 0.1426 s against 0.1222 s for path-only, with maxima of 1.209 s and 1.013 s. The hybrid is not faster. The one-process run took 52.4 s and peaked at 350,348 KiB RSS. Host load was 0.52 before the run and no other heavy process was observed; the run used one process and one thread.

## Scope and selection

- Source: `data/private/research/natural-cohort-2026-11/offline-sol-source/20261130T030953Z`, a retrospective cache of 652 pairs in 598 repositories with 416 ready snapshots.
- Eligible after the PR #7 sealed-repository list at immutable head `8f76edcc...`, prior live pilots and touched curated cases: 94 pairs, one per repository.
- Selected by fixed SHA-256 row ranking: 60 pairs in 60 repositories. No label or conflict path was used for selection.
- Excluded with overlaps: 135 sealed repositories from the public PR #7 list, the two prior live pilots and 22 curated/controlled/CooperBench repositories. The 94 eligible count is after all exclusions.
- The cache is retrospective and the archive snapshots are normalized. Oversized source files, gitlinks and ignored directories are omitted. The archive transport is not a Git checkout and does not claim a connected Git pin.
- Labels and conflict paths were joined only after the score file was sealed. Only development rows were used. No sealed or training label was read.

## Parity and provenance

Before scoring, a disposable private Git fixture was scored with the native PR #4 `PinnedIndex` and with the private archive adapter. Scores, ranked paths, symbols and score kind matched exactly. The first comparison also included native `base_commit`/`base_tree` fields; the archive transport does not claim those, and the scoring-field comparison passed. The fixture commit and tar hash are in the private parity record.

Candidate: PR #4 head `b657c681f01c4c20bda61cc258966600879c7264`, `top_k=5`. Protocol SHA-256 `6e4e4176...`; selection SHA-256 `47c4d667...`; sealed score file SHA-256 `286d902f...`; evaluation SHA-256 `a2fbf390...`; parity SHA-256 `e9d739ca...`. The private manifest records every file hash.

## Exact commands

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -B data/private/research/hybrid-prototype-offline-dev/parity_fixture.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -B data/private/research/hybrid-prototype-offline-dev/run_offline_dev.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -B data/private/research/hybrid-prototype-offline-dev/join_offline_dev.py
```

The archive adapter and loader are under the same private directory. The PR #7 sealed repository names were read once through the GitHub file API at the immutable head; no sealed labels or split file were read. No fresh bulk download was made for this comparison.

## Limits

- Twelve conflicts are too few for stable AP or AUC. The intervals are wide and the point estimates are close to chance.
- Observed paths are conflict paths from the cohort table, not complete changed-file footprints. Recall is reported only on the 12 conflict rows.
- The normalized archive footprint omits oversized files, gitlinks and ignored directories, so recall and ranking are lower bounds relative to a full checkout.
- The cached issues and snapshots are retrospective. This is not a pre-dispatch, untouched-data or natural-prevalence result.
- No model was trained, no sealed label was accessed, and no source, root Git, PR or project code change was made. A disposable private parity fixture commit is the only commit. The path-only control differs from the hybrid only by the symbol bonus and symbol cache.
- Deployment is not supported. A larger untouched evaluation would need a different hypothesis or a revised candidate; this null does not justify one for the current symbol boost.
