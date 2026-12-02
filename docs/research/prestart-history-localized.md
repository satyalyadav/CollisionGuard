# Sparse history-localized edit suggestions: development result

Research note, 2 December 2026. Status: frozen development-only follow-up on the canonical sealed development IDs. A cheap low-dimensional scorer with sparse history path suggestions did not improve on the same scorer without history, and it did not beat the strongest fixed baseline. The hypothesis is not supported on this cohort. No sealed test was read or scored.

## Question and design

The failed 262k-feature text model was not tuned. This is a separate test of whether paths suggested by pre-issue repository history help a cheap scorer.

For each strict pair, both issues were created before the earlier PR. The anchor is the already-held first-parent commit from the trusted local clone. History and tree are cut at the newest first-parent commit no later than the earlier issue creation, found with `git rev-list --first-parent --before=<issue cut> --max-count=1 <anchor>`. Only nonmerge first-parent commits at or before that cutoff are read. No current branch, later commit, network request, file content, patch or merge outcome is used.

Commit subjects are retrieved against each issue text with word 1-2 TF-IDF cosine. The top eight positive matches contribute their touched paths with weight `cosine / (1 + rank)`, and each task's path vector is L2 normalized. The pair features are shared top paths, weighted overlap, Jaccard, best shared rank, path counts and explicit both, one and no-history indicators. A fixed char path TF-IDF ranker over the cutoff tree supplies the lexical overlap control. Task cosine is fitted inside each fold on the training texts only.

## Cohort and folds

- 90 strict development pairs in 89 repositories, 15 conflicts, prevalence 0.167.
- All 90 clones, anchors, pre-issue cutoff commits and cutoff trees were present. No pair was dropped.
- History suggestions cover both sides for 88 pairs and one side for 2. No pair has zero history, and one task on each side has no retrieved path. The no-history fallback is retained in the feature vector and reported.
- Five `StratifiedGroupKFold` folds, shuffle seed 0, grouped by repository and tied by repeated task title. Each fold has 18 test pairs, 3 conflicts, 72 training pairs and 12 training conflicts. Every candidate sees the same folds.
- Labels were used only to balance fold positives. Enrollment was fixed from the development IDs and issue timing, before any score.

The fold-prior diagnostic in the prior report is resolved here. Equal-positive stratified folds make training prevalence 12/72 in every fold, so the constant fold-prior score has pooled AUC 0.500 and within-fold AUC 0.500. The earlier pooled AUC 0.372 came from cross-fold score-scale shifts under unequal fold priors, not from a weak constant baseline.

## Pooled result

| Candidate | AP | 95% repo interval | AP minus prevalence (95%) | AUC | Top-20% conflicts | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Task cosine | 0.220 | 0.127 to 0.399 | +0.053 (-0.002 to +0.212) | 0.593 | 5.0 of 15 | 0.278 | 0.333 |
| History overlap (fixed) | 0.197 | 0.112 to 0.387 | +0.030 (-0.017 to +0.191) | 0.531 | 3.0 of 15 | 0.167 | 0.200 |
| Fixed lexical+history blend | 0.194 | 0.108 to 0.385 | +0.028 (-0.023 to +0.195) | 0.508 | 3.0 of 15 | 0.167 | 0.200 |
| Lexical overlap (fixed) | 0.173 | 0.104 to 0.313 | +0.006 (-0.013 to +0.132) | 0.456 | 2.4 of 15 | 0.132 | 0.159 |
| Constant fold prevalence | 0.167 | 0.099 to 0.247 | +0.000 (0.000 to 0.000) | 0.500 | 3.0 of 15 | 0.167 | 0.200 |
| Lexical logistic | 0.145 | 0.087 to 0.265 | -0.022 (-0.052 to +0.070) | 0.388 | 2.0 of 15 | 0.111 | 0.133 |
| v0.2 architecture, dev refit | 0.141 | 0.082 to 0.287 | -0.025 (-0.056 to +0.101) | 0.355 | 2.0 of 15 | 0.111 | 0.133 |
| History logistic (primary) | 0.139 | 0.082 to 0.252 | -0.027 (-0.056 to +0.059) | 0.356 | 3.0 of 15 | 0.167 | 0.200 |

The strongest baseline by pooled AP is task cosine at 0.220. The history logistic is 0.080 AP below it, with a paired repository interval of -0.217 to -0.011. Against the matched lexical logistic, which has the same four-feature form without history, the history logistic is 0.006 AP lower, interval -0.036 to +0.018. That is a null, not a gain.

The fixed history overlap is above constant, but its AP-minus-prevalence interval includes zero. The fixed blend does not add over its parts. The v0.2 refit is below constant.

## Within-fold matched result

Scores from different folds are not on one scale, so the pooled table alone can mislead. Within each fold I recomputed AP, AUC and AP minus that fold's prevalence, then averaged the five folds.

| Candidate | Mean AP | Mean AP minus fold prevalence | Mean AUC |
| --- | ---: | ---: | ---: |
| History overlap (fixed) | 0.338 | +0.172 | 0.538 |
| Task cosine | 0.318 | +0.151 | 0.573 |
| Fixed blend | 0.313 | +0.147 | 0.507 |
| Lexical overlap (fixed) | 0.280 | +0.113 | 0.464 |
| v0.2 architecture, dev refit | 0.236 | +0.069 | 0.373 |
| Lexical logistic | 0.228 | +0.061 | 0.462 |
| History logistic (primary) | 0.199 | +0.033 | 0.373 |
| Constant fold prevalence | 0.167 | +0.000 | 0.500 |

Within-fold paired AP differences:

| Comparison | Mean AP difference | Folds favoring first | Folds |
| --- | ---: | ---: | ---: |
| History logistic minus lexical logistic | -0.028 | 1 of 5 | 5 |
| History logistic minus task cosine | -0.118 | 0 of 5 | 5 |
| History overlap minus task cosine | +0.021 | 2 of 5 | 5 |
| Fixed blend minus task cosine | -0.004 | 2 of 5 | 5 |

The primary is worse within folds as well as pooled. The fixed history overlap has the highest within-fold mean, but the advantage over task cosine is 0.021 AP, only two of five folds favor it, and the pooled ranking reverses. One fold contributes most of the positive mean. This is not a reproducible gain.

## Coverage and no-history fallback

- 90 of 90 pairs had a clone, anchor, cutoff commit and cutoff tree.
- 88 pairs had history suggestions on both sides, 2 on one side, 0 on neither.
- One task on side A and one on side B had no retrieved path. Their rows stayed in the cohort with zero history features and an explicit indicator.
- Median cutoff tree size was 773 paths; median collected history was 300 nonmerge first-parent commits. Collection stopped at 300 commits per repository.

## Efficiency and controls

Collection used one process and one BLAS thread: 182.9 s for 90 repositories, per-repository median 0.52 s, 95th percentile 6.52 s, maximum 29.5 s. Evaluation fit times were 0.013 s for the history logistic, 0.015 s for the lexical logistic, 0.260 s for text encoders and 7.33 s for all five v0.2 refits. Peak RSS was 180 MB. API spend was zero.

The collection ran after the earlier history ablation finished at 00:36 UTC. No other heavy job was running; I checked before starting. The checkpoint is private and numeric-only.

## Interpretation

Sparse history path suggestions carry some within-fold signal in the fixed overlap score, but the signal is not stable across folds and does not survive pooled ranking. The trained history scorer is below the same scorer without history. The lexical and text controls remain stronger. On 15 conflicts this cannot separate a small effect from noise, and no promotion follows.

The earlier no-history versus plus-history result on the full natural cohort was also negative (paired AP -0.017). This stricter, issue-timing-aligned follow-up adds path-level retrieval rather than aggregate history rates, and reaches the same conclusion.

## Final descriptive coefficients

The primary form is a standardized four-feature logistic with C=0.1, fitted on all 90 development rows for description only: lexical overlap -0.058, history weighted overlap +0.046, history-both indicator +0.176, task cosine +0.098, intercept -0.013. The positive history coefficient is small and the cross-validated comparison is negative. No artifact is promoted.

## Provenance

- Protocol `prestart-history-localized-dev-1`, SHA-256 `d820603fc263c0725030941ec9af7fbca582f0e9ce2ed47ef392227b4885a13e`.
- History manifest SHA-256 `8ad06f528de09f4e2869e9837d4c269cdcea955c1aba2352fba03d30687c4b93`.
- Private table body SHA-256 `80b93e885be6c4252e47ec38f3cda07e2fe9a2820e88f765886f3e6a91441b19`.
- Private checkpoint SHA-256 `1ada344fc28ef99eaa9d3ddeddb4057a2958d6ed20043bdca148f631baf9b432`.
- Script SHA-256 `565aa6bb2d8a25ce6bd51b0f7f2703b0f68ebc90195f4d4ebd81dd46625d6cff`.
- 147 sealed test IDs were excluded before validation; no sealed label or score was read.

## Exact commands

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  /home/satyal/cse-572/Project/.venv/bin/python \
  scripts/experiment_prestart_history.py preflight

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  /home/satyal/cse-572/Project/.venv/bin/python \
  scripts/experiment_prestart_history.py collect

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  /home/satyal/cse-572/Project/.venv/bin/python \
  scripts/experiment_prestart_history.py evaluate \
  --out data/natural-cohort-2026-11/prestart-history-localized-experiment.json
```

The focused tests are 8 and pass with `python -m unittest tests.test_prestart_history -v`. The full repository suite passes 486 tests with one skip. The private checkpoint is `/home/satyal/collisionguard-private/history-localized-dev/checkpoint.jsonl`; it is not committed.

## Limits

- Fifteen conflicts in 90 pairs. Fold AP values range widely and the intervals are wide.
- History is commit subjects and touched paths only. Rename, large-commit and monorepo effects are not modelled.
- The 300-commit cap and top-eight retrieval are fixed bounds, not tuned values.
- The cutoff avoids future commits, but a commit date is not proof that the tree content was unchanged at issue creation.
- Clones are retrospective and may include partial clone filters; path listings came from the anchor repository, not a fresh download.
- Text cosine is computed from issue text, which may have changed after creation.
- The result is development evidence only. No sealed score, no deployment artifact and no sample reranking.
