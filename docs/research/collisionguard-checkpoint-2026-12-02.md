# CollisionGuard interim evidence checkpoint

Checkpoint date: 2026-12-02. This note reconciles prior aggregate results at local main `7571caa7`. No experiment or test was run to prepare it.

## Status

The repository baseline includes the scheduling simulation PR #8 merge `2b07da83`, frozen-development guards `7ef455928`, and the repository-history ablation `e2cd09ccb`. The local fixture gate recorded 68 passing fixture-only tests in `collisionguard-fixture-gate-7571caa.ZQ9WEn.log`. GitHub has no CI result for this merge. These checks establish code and fixture behavior only; they say nothing about prediction quality.

No learned or historical feature expansion has shown a reproducible gain over its strongest fixed comparator. No deployment-readiness claim follows.

## How to read the scores

Average precision (AP) is reported beside conflict prevalence because a constant score has AP equal to prevalence. AP uses the non-interpolated definition and is reported separately from trapezoidal PR-AUC. The five-fold reports also include a fold-prevalence diagnostic; its pooled AP can differ from raw cohort prevalence when fold rates differ. The 95% intervals resample whole repositories to account for pairs grouped by repository. Paired AP intervals compare candidates on the same cohort and also resample repositories. An interval that includes zero does not establish a gain.

The cohorts differ in eligibility and features. Scores are comparable only within each study and cohort.

## Aggregate results

### Broad repository history

History was usable for 497 of 507 development product pairs across 457 repositories, with 113 conflicts and prevalence 0.227. The v0.2-style model without history had AP 0.394 (95% repository interval 0.318 to 0.485); adding history had AP 0.376 (0.302 to 0.468). At the tie-aware top-20% budget, precision/recall were 0.430/0.381 without history and 0.410/0.363 with history. The paired AP change was -0.017 (95% interval -0.045 to +0.005). The AP point estimates are 0.167 and 0.149 above prevalence, respectively, but history lowered AP versus the matched no-history model.

This is retrospective evidence. Its PR-title features were written after coding began. The evaluator excluded the 145 sealed rows in the history table.

### Reconstructed text and localization models

The main cohort has 90 archive-backed pairs in 90 repositories, including 15 conflicts, with prevalence 0.167. It required a ready snapshot and two distinct issue texts; 239 development IDs lacked both issue titles, 193 lacked a ready snapshot, and 4 had identical task text. The table reports repository-bootstrap intervals. Top-20% values are precision/recall.

| Candidate | AP (95% interval) | AP minus prevalence (95% interval) | Top-20% precision / recall |
| --- | ---: | ---: | ---: |
| Primary text-plus-path logistic | 0.148 (0.086 to 0.283) | -0.018 (-0.048 to +0.094) | 0.111 / 0.133 |
| Fixed top-five path overlap | 0.291 (0.126 to 0.506) | +0.124 (-0.004 to +0.329) | 0.222 / 0.267 |
| Fixed lexical TF-IDF cosine | 0.232 (0.129 to 0.438) | +0.066 (-0.002 to +0.257) | 0.278 / 0.333 |
| Fixed lexical/path blend | 0.266 (0.128 to 0.454) | +0.100 (+0.003 to +0.268) | 0.167 / 0.200 |
| Matched dense path logistic | 0.148 (0.086 to 0.289) | -0.018 (-0.049 to +0.097) | 0.111 / 0.133 |
| Dense semantic-plus-path logistic | 0.144 (0.084 to 0.279) | -0.023 (-0.051 to +0.085) | 0.111 / 0.133 |

The primary learned model minus fixed path-overlap AP was -0.143 (paired 95% interval -0.338 to +0.030). It captured 2 of 15 conflicts at top 20%, versus 4 for path overlap, 5 for lexical cosine, and 3 for the blend. Adding semantic cosine to the matched dense model changed AP by -0.0044 (paired interval -0.0183 to +0.0009); both captured 2 of 15 conflicts at top 20%.

The 60-pair, 9-conflict strict issue-timing subset is a sensitivity cohort. It is separate from the natural holdout. Here, strict means both issues were created before the earlier PR; this timing proxy does not prove either task was unstarted. The first learned model had AP 0.157 and AUC 0.410 there. In the semantic run, semantic-plus-path AP was 0.152 versus 0.153 for the matched dense model, a paired difference of -0.0018 (95% interval -0.0090 to +0.0061). Both captured 1 of 9 conflicts at top 20%. The learned-model and semantic reports use the same main and strict cohort definitions.

### Sparse pre-issue history suggestions

This study used its own 90-pair strict development cohort in 89 repositories, with 15 conflicts and prevalence 0.167. The history logistic had AP 0.139 (95% repository interval 0.082 to 0.252), AUC 0.356, and AP minus prevalence -0.027 (-0.056 to +0.059). At top 20%, it captured 3 of 15 conflicts (precision 0.167, recall 0.200). Task-text cosine, the strongest fixed comparator by pooled AP, had AP 0.220 (0.127 to 0.399) and top-20% precision/recall 0.278/0.333. History logistic minus task cosine AP was -0.080 (paired interval -0.217 to -0.011). Against the matched lexical logistic without history, the difference was -0.006 (-0.036 to +0.018).

Fixed history overlap was above prevalence by point estimate, but its AP-minus-prevalence interval included zero and its pooled AP was below task cosine. This cohort is separate from the 60-pair strict sensitivity subset above.

### Shortlist preflight and exact-start slice

The fixed-shortlist localization preflight retained 85 pairs in 84 repositories after excluding five pairs without changed paths. There were 15 conflicts, prevalence 0.176. Mean shortlist coverage was 0.410; an oracle ranking within the shortlist reached 0.407 top-five recall and 0.210 precision. The fixed shortlist reached 0.243 recall and 0.108 precision. Only 0.608 of training tasks had any shortlist positive. All three frozen gates failed: coverage below 0.60, oracle recall below 0.50, and positive-task share below 0.70. No reranker, pair model, AP, or top-20% pair score was produced.

In the separate exact-start slice, all 10 pairs were clean. The planner's nonzero-risk rule raised four false alarms. With no positive pair, this slice records readiness only; AP and recall cannot be estimated.

Comparators include constant prevalence, lexical or task-text cosine, top-five path overlap, fixed lexical/path blends, fixed history overlap, and matched logistic models with and without history. These comparisons measure ranking on recorded pairs and contain no live dispatch outcomes.

## Runtime scope

The first trained model's cold p95, 11.9 seconds, came from a 20-pair sample and includes archive hashing, extraction, and indexing. Its warm end-to-end p95 was 0.092 seconds on an already indexed base. The precomputed-feature scoring p95 of 0.0044 seconds covers scoring with precomputed features.

The semantic run's fresh-index p95 was 3.985 seconds on a 20-pair strict-subset timing sample, with a 13.410-second maximum. It includes archive hashing, extraction, indexing, feature generation, and both dense scores. Warm end-to-end p95 on already indexed snapshots was 0.202 seconds. The operating-system file cache may have been warm during fresh-index timing. These are separate local measurements with different scopes.

## Holdout and prospective boundaries

The formal natural holdout remains unopened by the canonical scoring runs and has no reported result here. A reviewer once exercised the cached all-cohort simulation and discarded its output. The v0.2 historical feature design had also seen the eventual holdout rows before the freeze. Keep those prior exposures on record; neither the cached output nor the v0.2 design supports an untouched confirmatory claim.

Two provisional prospective pairs remain readiness records only. This checkpoint contains no dispatch-time capture, co-active interval, replay outcome, or prediction score for them. Metadata scouting preflight succeeded: 10,748 candidate tasks were disjoint from the natural cohort, and six sample trees were verified. The 96-task private acquisition and planner work remain pending.

## Safe local inference

The sanitized learned artifact is available at source revision `139e50928` as `models/collisionguard-prestart-dev-v1.joblib`, SHA-256 `365c3ca820c883f6a869e3e64a12ef1ec77df648333ae3bf0bc1515aa05baca9`. It stores fitted weights and coarse score quantiles. It contains no task text, pair IDs, repository names, labels, or per-example out-of-fold scores. Use the code and artifact from that revision. Run the inference command from the standalone safe research checkout at `139e50928` with the project's locked environment; the script and artifact are not present on main. Scoring reads the model, two supplied task-text files, and a local base checkout; it invokes no training-data loader:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python scripts/prestart_learned_experiment.py score \
  --model models/collisionguard-prestart-dev-v1.joblib \
  --text-a task-a.txt --text-b task-b.txt --repo /path/to/base
```

The artifact is a joblib file. Load it only from a trusted source and verify the SHA-256 before use.

## Sources and limits

- Current repository and fixture gate: local main `7571caa7`; fixture log `collisionguard-fixture-gate-7571caa.ZQ9WEn.log`.
- Broad history aggregate: [repository-history experiment](history-experiment.md) and [development aggregate](../../data/natural-cohort-2026-11/history-experiment-dev.json).
- Safe trained artifact and first learned-model report: `139e50928:docs/research/prestart-learned-model.md`. An earlier artifact revision contained per-example out-of-fold scores and remains excluded.
- Semantic development report: `6219b01:docs/research/semantic-prestart-pilot-results.md`; protocol linked to results at `17471f1c2:docs/research/semantic-prestart-pilot-protocol.md`.
- Sparse history result: `d5b71871d:docs/research/prestart-history-localized.md`. Shortlist preflight: `8d237f4d5:docs/research/aux-path-reranker.md`.
- Exact-start aggregate: private phase 2 handoff, aggregate section only. No row data, task text, labels, or identifiers are reproduced here.
- Prospective enrollment protocol: [prospective enrollment](prospective-enrollment.md). The two-pair readiness count is reported without pair details.

These studies have few positive pairs, wide intervals, and selected retrospective cohorts. The broad history model also uses post-start titles. None establishes a population base rate, a causal scheduling benefit, or deployment readiness.
