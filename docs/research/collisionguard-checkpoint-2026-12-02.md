# CollisionGuard interim evidence checkpoint

Checkpoint date: 2026-12-02 (evening revision adds the SweRankEmbed benchmark,
the external retrieval check and the common-base oracle diagnostic). This note
reconciles prior aggregate results at local main `7571caa7`. The 2 December
experiments below ran on worktree branch `t3/swerank-embed-conflict-predictor`
(local main `629cac944` merged with origin/main through PR #9 and the prior
whole-tree-ranker branch `9d2883413`). No experiment or test was run to prepare
the earlier sections.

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

## SweRankEmbed benchmark, oracle diagnostic and external check (overnight 2026-12-02)

Agenda items 1 and 2 of the new direction were run to completion on the worktree branch `t3/swerank-embed-conflict-predictor` (merges of origin/main e6f1e098 and prior branch 9d28834).

**Model verification.** SweRankEmbed-Small (NOT SweRankLLM) verified on its model card: 137M-param bi-encoder (nomic_bert, bf16), CC-BY-NC-4.0 (noncommercial; local research use), trained on issue-localization data from public Python repositories. Pinned at revision `745d2a06103a66d3cfa600aa52fc0d3523010daa` with remote modeling code from Snowflake `snowflake-arctic-embed-m-long` at `92d97331f1f4`; `models/SweRankEmbed-Small-745d2a06-pin.json` records the remote-code provenance hashes and a `local_dir_sha256` manifest over every file actually loaded, verified by the runner at start (an earlier pin version carried two stale pre-rewrite top-level hashes; the correction is noted in the pin itself and the audit trail). The remote code was reviewed before execution (no network, exec or subprocess tokens) and the loaded `.py` files are byte-identical to the pinned remote-code blobs. Weights stay in a gitignored local directory; transformers pinned to 4.55.4 in the worktree venv because the modeling file needs `get_extended_attention_mask`.

**Dev-cohort benchmark** ([results](swerank-embed-dev-results.md), protocol SHA-256 `c938b911fc2503379b543cb2b6d82155ccb54bf87f05e8851c85083907d95542`, committed before any label-joined run). Canonical strict 60-pair cohort, 9 conflicts, pinned inputs verified, zero fit/check overlap, sealed IDs never materialized. A regression guard reproduced the post-gate fixed and learned AP exactly before any embed metric was read. Embeddings for all 98,262 files across the 60 pinned tars were computed once (1382 s GPU, 150 MB fp16 cache).

| Comparator | AP (95% CI) | ROC AUC (95% CI) | Top-20% hits of 12 |
| --- | ---: | ---: | ---: |
| SweRankEmbed top-5 overlap | 0.237 (0.083 to 0.524) | 0.566 (0.365 to 0.777) | 2.20 |
| Fixed lexical | 0.176 (0.081 to 0.397) | 0.446 (0.274 to 0.656) | 2.00 |
| Learned 62-fit | 0.204 (0.085 to 0.450) | 0.532 (0.315 to 0.748) | 2.55 |
| Blend embed+lexical | 0.208 (0.076 to 0.484) | 0.497 (0.283 to 0.721) | 2.00 |

Paired embed-minus-fixed AP is +0.061 (-0.035 to +0.235); AUC is +0.121 (0.009 to 0.264), the only interval excluding zero. With 9 conflicts this is not a demonstrated downstream gain. The retrieval readout is stronger: against actual changed paths restricted to the pinned pre-coding tree (105 usable task sides, 15 sides with no in-tree target recorded as attrition), recall@5 is 0.376 (0.299 to 0.459) for the encoder versus 0.208 (0.145 to 0.275) fixed lexical and 0.152 (0.094 to 0.212) learned; paired embed-minus-fixed +0.168 (0.107 to 0.236), bootstrap share 1.000. Warm per-pair latency p50 0.462 s / p95 4.141 s / max 8.742 s for the encoder plus both query embeddings, comparator-only p50 0.252 s / p95 3.603 s, cold inventory 16.4 s total, peak RSS 1,904,056 KB, 0.83 GB VRAM.

**External retrieval check** (protocol `swerank-embed-external-check-1`, SHA-256 `99ea041b...`). The retained 31 external check rows (31 repository-disjoint Python repos from the preexisting SWE-rebench stage; the 62 fit rows were never refit and no threshold or prompt was tuned) scored zero-shot on pinned pre-coding trees whose contents were verified by git tree OID: zero attrition, 31/31 usable. Recall@5: embed 0.617 (0.501 to 0.729), learned 0.495 (0.384 to 0.613), fixed 0.363 (0.236 to 0.496); paired embed-minus-fixed +0.254 (0.143 to 0.379), share 1.000; learned full-depth recall@10 0.708 (0.593 to 0.814) and recall@20 0.853 (0.765 to 0.930) after a re-run that fixed the learned ranking depth (the first run truncated it at 5, leaving @10/@20 equal to @5; recall@5 and all embed and fixed values reproduced bit-identically). Exposure caveat: SweRankEmbed's Python training data may overlap these public repos and is not checkable, so this is development evidence with recorded exposure risk, not a clean external benchmark.

**Common-base oracle diagnostic** ([results](oracle-file-overlap-dev-results.md), protocol SHA-256 `7640597d7a3748db0d6a6a45b7aa433981990adcf29f890160479f712b724920`). On 53 of the 60 pairs (7 dropped for empty changed-file sides), perfect knowledge of both tasks' actual changed-path sets reaches only AP 0.230 / AUC 0.543 (Jaccard) and operation-type or churn-weighted variants do no better (both-modify 0.205/0.563, add-add 0.170/0.489, churn 0.241/0.543); the zero-shot encoder matches or exceeds every oracle variant on the same rows (0.252/0.564). The ceiling readout explains it: only 4 of 9 conflicts share any changed path while 15 of 44 clean pairs do, and the operation mixture on shared paths is nearly identical across labels (clean pairs: 20 modified-modified and 1 added-added; conflict pairs: 6 modified-modified and none added-added). Localization is not the binding constraint on this cohort; shared-file-overlap signals saturate, so the next hypothesis must carry different signal (dependency or import coupling, co-change history, task-text relations) rather than a better ranker of the same signal. The label audit correction below qualifies this reading: the five zero-shared cases are not independent task-task conflicts.

**Label audit correction (2 December 2026).** A post-hoc audit replayed all
60 final-head labels on their exact recorded bases. 59/60 reproduce; all 51
source-clean labels replay clean; 8/9 source conflicts reproduce with the same
paths and types. The exception is C3: the source label is from July-2026 heads,
but both PRs were force-pushed on 2026-08-04, and the current heads replay
clean. Treating C3 as clean for the current-head artifact gives 60 pairs and 8
conflicts. Corrected: embed AP/AUC 0.226/0.540, fixed 0.167/0.466, learned
0.199/0.540. Paired embed-minus-fixed AUC is +0.073 (-0.019 to +0.202); the
original +0.121 (0.009 to 0.264) no longer excludes zero. The oracle's 4-of-9
"any shared path" count is not a conflict-path count: only 2 of 9 conflicts
have the actual conflict path in both task diffs, and only 1 of 9 is a
verified independent task-task conflict. The five zero-shared conflicts are
not evidence that localization fails; three are task-versus-non-task-branch-
state conflicts, one is a rename/path-migration case with no common base, and
one is C3. Retrieval is unchanged. See
[strict-cohort-label-audit-2026-12-02.md](strict-cohort-label-audit-2026-12-02.md).

Both studies are exploratory development evidence with nine-conflict
support, not confirmatory results and not a gate. The sealed holdout stays
sealed; the 64/32 quarantined stage stays excluded; no solver or API call was
made. Per-row files stay private under the private root, mode 0600: dev
scores `swerank-embed-dev-scores.json` SHA-256
`3d274a41e6b526400aa74f041323b491e06bc4a38cc858bc81ba0bb925eca7dc` (re-run
2026-12-02 after a guard fix; all scores identical, only per-pair timing
fields changed) and oracle rows `oracle-file-overlap-dev-rows.json` SHA-256
`d7d9ba5fc6cacbcfa27a9bbc3cc10aded2e2b8c3c8e1a9c1cf4fc00de420b081`; the
committed result JSONs carry aggregates only and were checked for row
identifiers. The dev benchmark and oracle ran fully offline after the pinned
model download; the external check fetches its 31 pinned repositories
shallowly over the network by design (48 s, recorded in its result JSON) with
all model inference local. One BLAS thread, seeds fixed (20261206), fixture
tests 14 passing.
