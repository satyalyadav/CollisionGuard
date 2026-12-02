# CollisionGuard pre-start learned model card, development v1

## Model

A class-balanced L2 logistic regression, C=0.1, over two input blocks:

- A hashed word 1-2 gram TF-IDF representation of the two linked issue texts, combined symmetrically as sum, element-wise product and absolute difference. The hash has 262,144 buckets. No vocabulary is stored.
- Twenty-two dense localization features from a fixed lexical ranker over a base snapshot: shared top-1, top-3 and top-5 paths, weighted top-5 overlap, top-5 and candidate Jaccard, best shared rank, shared directories, explicit path mentions, localization confidence and margin, and text and path interactions.

The output is an uncalibrated conflict probability for triage, a percentile against out-of-fold development scores, a low, elevated or high band, and the shared top-5 paths.

Artifact: `models/collisionguard-prestart-dev-v1.joblib`, SHA-256 `365c3ca820c883f6a869e3e64a12ef1ec77df648333ae3bf0bc1515aa05baca9`, 374,482 bytes. Sidecar: `models/collisionguard-prestart-dev-v1.json`. The artifact stores 12 coarse score quantiles, not the individual out-of-fold scores. It is a joblib/pickle file, so load only artifacts from a trusted source and verify the SHA-256 first.

## Status

Development baseline, not recommended for use. On 90 development pairs with 15 conflicts, the model reaches average precision 0.148 (95 percent repository interval 0.086 to 0.283) and ROC AUC 0.399, against prevalence 0.167. A fixed path-overlap score without fitting reaches AP 0.291. The learned model is 0.143 AP below that comparator, with a paired interval of -0.338 to +0.030. The fixed +0.03 AP and 25-conflict gates were predeclared and then superseded during the run. A modest reproducible improvement would have been eligible; this result is negative on the matched estimates, not on a stopping threshold. See the [result note](../research/prestart-learned-model.md).

## Intended use

Ranking pairs of task descriptions by textual merge-conflict risk before coding, for a scheduler or a reviewer. The intended output is a review order, not a decision.

Not intended for automatic approval, blocking, safety certification, semantic compatibility, test outcomes, or agent performance evaluation.

## Inputs

- Two task descriptions written before coding. The development run used linked issue titles and bodies.
- A base repository snapshot, as a directory or a verified tar archive. The model ranks source files from the snapshot with a fixed lexical ranker. It never reads changed paths, diffs, merge outcomes or post-start PR titles.
- No agent identity, repository metadata or labels are required for the primary artifact.

## Training data and result

- 90 retrospective pairs in 90 repositories, 15 conflicts, prevalence 0.167.
- 526 canonical development pair IDs were available. 333 had a ready snapshot, 144 had both issue texts and distinct tasks, and 90 met both conditions.
- Five repository-grouped folds, seed 0, with repeated task titles purged across train and test. Text transforms, scalers and models were fit on training folds only.
- The cohort has 15 conflicts, below the 25-conflict size that was predeclared and then superseded.
- At a 20 percent serialization budget the model captures 2 of 15 conflicts, precision 0.111 and recall 0.133. The fixed path-overlap score captures 4 of 15.

## Inference cost

- One CPU process, one BLAS thread.
- Warm end-to-end p95 0.092 s from an already indexed base, including localization, text similarity and scoring. The 0.5 s bound was met.
- Precomputed-feature scoring p95 0.0044 s. This is not end-to-end latency.
- Cold p95 11.9 s including archive hash, extraction and indexing in a 20-row sample.
- Peak training RSS 312 MB. No API calls.

## Privacy

The artifact stores numeric IDF values, coefficients, a scaler, 12 coarse score quantiles and aggregate metadata. It stores no task text, pair IDs, repository names, changed paths, labels or individual out-of-fold scores. A privacy check over every development record found no task text or identifier in the artifact bytes. The earlier full artifact is retained only in the private local research branch and is not for sharing.

## Commands

```sh
python scripts/prestart_learned_experiment.py smoke
python scripts/prestart_learned_experiment.py score \
  --model models/collisionguard-prestart-dev-v1.joblib \
  --text-a task-a.txt --text-b task-b.txt --repo /path/to/base
```

Use `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` and the locked environment. Training and the development experiment read private inputs from the research machine only; see the result note for exact commands.

## Limits

- Retrospective co-active PR pairs, not tasks dispatched from one queue.
- Linked issue text may have changed after issue creation.
- Normalized snapshots omit oversized files, gitlinks and ignored directories.
- Fifteen conflicts are too few for stable AP or a promotion claim.
- The model is a negative development result and is not a product candidate.
