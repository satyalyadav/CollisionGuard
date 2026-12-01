# Next evidence for CollisionGuard

Research note, 30 November 2026. Status: source review and experiment design. I did not train a model, generate a merge label, or read the private task table. Counts marked "I counted" come from the pinned public revisions in the verification section. Other dataset numbers come from the pinned cards or the cited papers.

## Decision

The next useful evidence is not another constructed cohort. Three experiments are worth running, in this order.

1. Test predicted edit locations on 999 same-base pairs from separate pull requests in SWE-rebench. The set covers 321 repositories, and only one of those repositories appears in the natural cohort. This is the cheapest credible external test of the location feature.
2. Measure how often two independent runs of the same task conflict. The SWE-rebench OpenHands trajectories provide 3,515 tasks with at least two resolved patches. This is a control for execution variance, not a predictor.
3. Run a prospective two-agent pilot on 50 pairs sampled without forcing overlap. This is the only design that measures the pre-dispatch base rate, but 50 pairs support a prevalence estimate, not a model comparison.

The first two use public data and need no new model calls. None of the three establishes a model gain yet.

## What this note adds

The prior notes already cover TAITIr, Cassandra, MergeGym, Owhadi-Kareshk, Crystal, AgenticFlict, ParallACT and CooperBench. This note does not re-review those papers. It adds three sources and a data audit: STALE, SWE-rebench same-base pairs, the SWE-rebench OpenHands runs, and current license and repository-overlap checks.

Within the sources checked, I found no study that predicts pairwise textual merge conflicts from pre-start task text and repository information on repository-disjoint data. The closest new evaluation, STALE, measures semantic interference after a clean textual merge. That is a different target. This is a bounded search, not proof that no such study exists.

## The current evidence boundary

The project's constructed ten-pair check reached average precision 0.948, but the construction and task text both named the target module and test file. The score cannot be separated from the construction. On 666 natural co-active pairs, PR titles gave AUC 0.524. On the 652 pairs with complete path data, the path-only overlap score gave AUC 0.553 and the actual-path oracle gave AUC 0.673. The fixed blend gained 0.014 AP with a paired interval of -0.014 to +0.047. On the 165-pair strict-issue subset, overlap was below 0.5 and the blend did not improve on text. These are retrospective results, and the constructed score does not transfer. See the [natural cohort results](../pilot/natural-cohort-results.md) and the [project summary](../../README.md).

That boundary matters for experiment choice. A new test must use different repositories, independent patches, and labels this project did not design. It must also separate predicted locations from actual changed paths, and text similarity from location overlap.

## What the new sources report

### STALE, semantic interference after clean merges

The paper reports 447 mined pairs from merged pull requests: 417 from Django, 11 from SymPy, 12 from xarray and 7 from seaborn. Each pair was checked to apply and merge without a textual conflict on a shared base commit, and each side's tests were checked to fail before the fix and pass after it. Among 834 runs on the 417 Django pairs, only one run showed interference after the grading procedure was corrected. The constructed tier is different: 36 tasks that apply scripted interface changes to real Django helpers produced interference in 105 of 108 blind runs, 97 percent, and an oracle message recovered 89 of 108. The authors state that the constructed failure rates do not estimate how often the problem occurs in practice. [Paper](https://arxiv.org/abs/2609.25396), [benchmark repository](https://github.com/illinoisdata/STALE-bench/tree/f7bc831e4eff08b9652acd893553824636ae3985).

In my reading, this is the strongest new warning about label sources. Reviewed pull requests are usually made compatible before merge, so they are a poor source of textual-conflict positives. The mined tier is textually clean by construction, so it cannot supply positive examples for a textual-conflict classifier. The constructed tier is authored to break, so its 97 percent rate is not a base rate. The repository has no LICENSE file at the pinned commit, so I would not import or redistribute its instances without permission. Its Django, SymPy, xarray and seaborn repositories also appear in SWE-bench or SWE-rebench, so it is not repository-disjoint from those sources.

### SWE-rebench same-base pairs

SWE-rebench is an automated pipeline that extracts real GitHub issue and pull-request tasks with a base commit, a gold patch, a test patch and an issue statement. The paper reports more than 21,000 Python tasks. The pinned test split has 21,336 tasks in 3,468 repositories. The dataset card declares CC BY 4.0, and each task carries a `license_name`. [Paper](https://arxiv.org/abs/2505.20411), [dataset revision](https://huggingface.co/datasets/nebius/SWE-rebench/tree/89cdfbab4ab1bd8f5a658bb212d1b63624f4f881).

I grouped tasks by exact `(repo, base_commit)`. The test split contains 999 pairs in 799 base groups across 321 repositories. Of those pairs, 756 share at least one changed path, 265 share exactly one, and 491 share two or more. The other 243 pairs have no shared changed path. The median gap between the two tasks' creation dates is 0.9 days, the 90th percentile is 21 days, and 78.8 percent are within seven days. Only one of the 321 repositories appears in the natural cohort's 616 repositories, `skypilot-org/skypilot`. Across all 3,468 SWE-rebench repositories, 13 overlap the natural cohort. These overlap counts use exact repository names; forks and aliases are not reconciled.

This is the best external validation pool I found. The patches come from separate pull requests, the base is exact, and the repository overlap with our cohort is small. The limits are equally important. The issue statement is not the agent's original prompt. The patches are pull-request patches, not agent outputs. A shared base does not prove the two tasks were concurrent, because the creation dates can be weeks apart. A path-disjoint pair is usually clean, but file deletion, rename and directory cases still need replay.

### SWE-bench

SWE-bench is the older Python issue-resolution benchmark. The test split has 2,294 tasks in 12 repositories. I grouped it the same way: 132 same-base pairs in 112 base groups across 9 repositories, and only 15 pairs share a changed path. The train split has 5,079 same-base pairs in 2,137 groups across 30 repositories, but the patch overlap there is unmeasured. SWE-bench Verified has only one same-base pair. [Paper](https://arxiv.org/abs/2310.06770), [dataset revision](https://huggingface.co/datasets/princeton-nlp/SWE-bench/tree/e48e2bd1e9fecd5bbd641e9414ac59da9f2e69f6).

The Hugging Face card shows no license field. The benchmark code repository is MIT, but the task text and patches come from repositories with their own licenses. Treat this as usable for an internal pipeline check after review, not as a redistributable dataset. Seven of the 12 SWE-bench repositories also appear in SWE-rebench, so the two are not independent of each other.

### SWE-rebench OpenHands runs

The trajectory dataset contains 67,074 runs over 6,306 tasks from one model and one harness, Qwen3-Coder-480B-A35B-Instruct with OpenHands v0.54.0. The card declares CC BY 4.0. I counted 3,515 tasks with at least two nonempty patches marked resolved, covering 1,384 repositories. Those tasks support 163,326 same-task run pairs. Six of the 1,384 repositories overlap the natural cohort. [Dataset revision](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories/tree/35455389ab51bf5e2306bfd436ef72d0f98bf882).

The first user message preserves the original prompt. In one checked run it contains the repository path, the issue text and the instruction to implement the change. The schema exposes no run start timestamp, so the runs are independent executions but not proven concurrent. The `resolved` flag is test-based, and the sample is selected for tasks with repeated successes.

On the eight tasks with the most resolved runs, I found 3,350 same-task pairs. Of those, 3,331 share at least one changed path and 19 have no shared path. This is a file-overlap count, not a conflict rate. In this sample, independent solutions to the same task usually touch the same files, so task text alone cannot separate them.

### AgenticFlict and the constructed benchmarks

AgenticFlict reports 142,652 agent pull requests from 59,412 repositories, 107,026 processed through deterministic merge simulation, more than 29,000 conflicting pull requests and a 27.67 percent conflict rate, with 336,000 fine-grained conflict regions. It is CC BY 4.0 on Zenodo and is derived from AIDev. It is a PR-level dataset, not a pair dataset, and it is not independent of the natural cohort. [Paper](https://arxiv.org/abs/2604.03551), [Zenodo record](https://doi.org/10.5281/zenodo.19396916).

I did not find a ParallACT repository in the checked lists for SWE-bench, SWE-rebench or STALE. These sources are separate from the controlled cohort. AgenticFlict is the exception, because it is built from AIDev and shares the natural cohort's population.

CooperBench is explicit about constructed overlap. Its dataset README says: "Gold patches for two different features are not meant to be merged. They were carved out of the same PR and edit the same files, so `git merge` of `feature1.patch` and `feature2.patch` conflicts for 499 of the 652 pairs." It calls that the coordination challenge, not a defect. [README at pinned commit](https://github.com/cooperbench/CooperBench/blob/63b9d44d9f39a02fccf5bf0052db48a917a011fd/dataset/README.md). The repository has no license file. ParallACT likewise constructs complementary and contradictory task pairs; the contradictory tier deliberately requires incompatible edits to the same code. Its coordination results are not conflict-prediction results. [Paper](https://arxiv.org/abs/2611.00314).

Two controlled multi-agent systems are relevant but do not supply labels. CAID runs isolated workers in git worktrees and merges completed work with test checks, and reports task-score gains on Commit0-Lite and PaperBench. STORM replaces isolation with a shared workspace and rejects writes that conflict with observed state, and reports a score gain over a git-worktree baseline on Commit0-Lite. Neither paper reports a released pairwise conflict-label set, and both evaluate task success rather than pre-start conflict forecasting. [CAID](https://arxiv.org/abs/2603.21489), [STORM](https://arxiv.org/abs/2605.20563).

## What the literature says about intended edit locations

Most merge-conflict forecasting uses observed branch activity. Crystal speculatively merges changes that already exist. Owhadi-Kareshk and colleagues use nine Git feature sets from both branches. MergeGym's T2 uses authored files and merge-base-to-head history. These are post-change or post-open models. The pre-coding part is the location prediction, not the conflict label. See the [prior-work note](prior-work-and-novelty.md) for the full comparison.

The idea of predicting a task's file footprint before coding is established. It is not established that this footprint predicts textual conflict well on new repositories. Across these sources, four location signals appear: files a developer declares, files inferred from acceptance tests, files retrieved from task text, and symbols one task writes while the other reads. The first three are file-level. The last is finer-grained and remains a hypothesis.

TAITIr derives a task interface from Cucumber acceptance tests and flags pairs with intersecting predicted files. The authors report precision 0.59, recall 0.98 and a 96.70 percent flag rate at a threshold of one common file on 990 tasks from 19 Rails projects. The label is actual shared changed files, not a Git textual conflict, and the tests were final versions, not a strict pre-coding snapshot. [Rocha and Borba, 2023](https://pauloborba.cin.ufpe.br/publication/2023using_acceptance_tests_to_predict_merge_conflict_risk/2023-Rocha-Using%20acceptance%20tests%20to%20predict%20merge%20conflict%20risk_1%20copy.pdf).

Cassandra schedules tasks using developer-declared files, inferred dependencies and task dependencies. The authors report avoiding a majority of conflicts in four open-source projects under retrospective scenarios. It does not test task-text prediction of Git conflict labels before both tasks begin. [Kasi and Sarma, 2013](https://web.engr.oregonstate.edu/~sarmaa/wp-content/uploads/2020/08/2486788.2486884.pdf).

MergeGym's T1 predicts whether two pull requests will share an authored file from PR-opening text. On a repository-held-out test of 5,387 pairs from 229 repositories, it reports AUROC 0.644 for TF-IDF cosine, 0.704 for a zero-shot LLM and 0.740 for the fusion model. The target is file overlap, not a textual conflict. Its T2 lineage model uses authored files and post-change history and reports AUROC 0.882 and AP 0.661 on an enriched 497-pair test with 117 conflicts. This is already reviewed in the [prior-work note](prior-work-and-novelty.md). [Paper](https://arxiv.org/abs/2610.04779).

None of TAITIr, Cassandra or MergeGym T1 reports a repository-held-out textual-conflict result from pre-start inputs. That is the gap the proposed experiment would test.

Code localization is not solved either. MULocBench has 1,100 issues from 46 Python projects and reports that even the best file-level method reaches only 32.5 percent Acc@5 and 24.4 percent F1 on its full set, with all file-level Acc@5 values below 40 percent. LocAgent reports up to 92.7 percent file-level accuracy on its own benchmark. The contrast suggests that localization scores depend on the issue distribution and on whether the issue text names the target. [MULocBench](https://arxiv.org/abs/2509.25242), [LocAgent](https://arxiv.org/abs/2503.09089).

That leakage is measurable in SWE-rebench. Among the 1,691 tasks that belong to the 999 same-base pairs, 439 issue texts, 26 percent, contain the basename of a changed file, 330 contain a full changed path, and 1,139 contain some path component. Any location feature built from raw issue text must report a path-masked variant. Otherwise it may be reading the answer.

STALE also defines a directional read-write feature: a pair is coupled when task A writes a symbol that task B reads, written as `W_A ∩ R_B > 0`. The benchmark includes a read-write analysis, but its README says that analysis was computed on the uncorrected metric and is not used for a paper claim. Treat symbol coupling as a hypothesis, not evidence. [STALE repository](https://github.com/illinoisdata/STALE-bench/tree/f7bc831e4eff08b9652acd893553824636ae3985).

The current bar is low. On the natural cohort, title text reached AUC 0.524 on 666 pairs. On the 652 path-complete pairs, the actual changed-path oracle reached 0.673 and predicted path overlap reached 0.553. MergeGym reports 79 of 167 conflicts in its lineage set with disjoint authored file sets, so even a perfect file-footprint predictor would not separate those. A new location feature has to beat the text baseline before it earns a place in the product.

## What generalizes, and what does not

| Evidence | Reported result | Limit |
| --- | --- | --- |
| Owhadi-Kareshk et al., 2019 | Conflict-class F1 0.57 to 0.68 and safe-class F1 0.95 to 0.97 on 267,657 merge scenarios from 744 repositories in seven languages. | Evaluation uses 10-fold cross-validation over merge scenarios. It does not report repository-held-out generalization. [Paper](https://arxiv.org/abs/1907.06274) |
| RPredictor, 2023 | 63 percent F-score within project and 46 percent across projects on 74,861 conflicts. | This predicts the resolution strategy after a conflict exists, not conflict occurrence. [Paper](https://people.cs.vt.edu/nm8247/publications/waad-jss-2023.pdf) |
| Conflict difficulty, 2020 | Within-project AUC 0.85 and median cross-project AUC 0.60. | This predicts how hard a conflict is to resolve, not whether one occurs. [Paper](https://web.engr.oregonstate.edu/~sarmaa/wp-content/uploads/2020/08/paper15.pdf) |
| MergeGym, 2026 | T1 repository-held-out AUROC 0.644 to 0.740 for shared-file prediction; T2 AUROC 0.882 and AP 0.661 with post-change features. | T1 is file overlap, not conflict. T2 is not a pre-start model. [Paper](https://arxiv.org/abs/2610.04779) |
| CollisionGuard natural cohort | Title AUC 0.524 on 666 pairs; predicted-overlap AUC 0.553 and actual-path oracle AUC 0.673 on 652 path-complete pairs. | Retrospective, co-active selection, 23.0 percent prevalence in the full 673-pair cohort and 22.1 percent in the 652-pair path set. [Results](../pilot/natural-cohort-results.md) |
| STALE mined tier | One semantic interference in 417 Django pairs after correction. | All pairs merge textually clean by construction; semantic target, not textual. [Paper](https://arxiv.org/abs/2609.25396) |

The pattern in these sources is consistent: the cross-project results degrade, and file overlap alone is weak. No source in this review shows a pre-start pairwise conflict model that generalizes across repositories. The proposed experiments would test that claim, not assume it.

## Pair populations and authored collisions

| Population | Independence | Outcomes authored? | Examples |
| --- | --- | --- | --- |
| Different tasks, same base | Separate PR authors, often close in time | No | SWE-rebench, SWE-bench |
| Same task, different runs | Separate agent executions, identical prompt | No | SWE-rebench OpenHands runs |
| Different tasks, reviewed and merged | Separate PR authors, made compatible by review | No, but filtered | STALE mined tier |
| Co-active open agent PRs | Separate agents, pre-review | No, but selected | CollisionGuard natural cohort |
| Constructed complementary or contradictory pairs | Separate tasks written for the benchmark | Yes | CooperBench, ParallACT |
| Constructed interface-breaking tasks | Scripted breaking change plus agent patch | Yes | STALE constructed tier |
| Constructed same-module tasks | Two tasks written to touch the same module and test | Yes | Fresh cohort, five of five conflicted |

This table is my organization of the sources, not a claim from any one paper. It makes the main point: the high conflict rates in these benchmarks come from the constructed rows. The natural rows have lower and more variable rates. A benchmark cannot answer the base-rate question if its pairs were written to collide.

The checked sets have very different composition. The counts below are file overlap and base sharing, not conflict labels, except where noted.

| Set | Units checked | Share a path | No shared path | Textual conflict labels |
| --- | --- | --- | --- | --- |
| SWE-bench test | 132 pairs | 15 | 117 | Not replayed |
| SWE-rebench test | 999 pairs | 756 | 243 | Not replayed |
| Same-task sample | 3,350 pairs | 3,331 | 19 | Not replayed |
| STALE mined Django | 417 pairs | All, by mining | 0 | 0 textual; 1 run with semantic interference |
| CooperBench | 652 pairs | All, by construction | 0 | 499 constructed conflicts |
| AgenticFlict | 107,026 PRs | Not applicable | Not applicable | 29,000-plus PR-level conflicts |

## Ranked experiments

The rankings, thresholds and sample sizes below are proposals, not reported findings.

### 1. External test on SWE-rebench same-base pairs

Question: does a predicted edit-location feature add ranking value over text on independent tasks from repositories outside the natural cohort?

Why this set: 999 pairs, 321 repositories, 756 pairs with at least one shared changed path, 243 without, and one repository overlap with the natural cohort. Exclude that one repository and 320 remain. The patches come from separate pull requests, and the base commit is exact. The outcomes were not designed by this project. This differs from the prepared source-retrieval run in the [scale-up plan](scale-up-experiment.md), which reuses the natural cohort and needs staged snapshots.

Labels: replay the two gold code patches at the exact base with a pinned Git version. Use `git merge-tree --write-tree` or an isolated three-way merge. Exclude test patches from the code merge. Record patch-apply failures as unavailable. Do not call a path-disjoint pair clean without a replay check, because deletion and rename cases can still conflict.

A minimal replay for one pair, with Git 2.43.0 pinned, is:

```sh
git clone --filter=blob:none --no-checkout https://github.com/<repo> repo
git -C repo fetch --depth=1 origin <base_sha>
git -C repo checkout --detach <base_sha>
git -C repo switch -c a
git -C repo apply --index /path/a.patch
git -C repo commit -m a
git -C repo switch -c b <base_sha>
git -C repo apply --index /path/b.patch
git -C repo commit -m b
git -C repo merge-tree --write-tree a b
```

Exit 0 is clean, exit 1 with a conflict report is a conflict, and any other result is unavailable.

Smallest pull: the two test parquet files, 245 MB, from the pinned revision. Select a fixed pilot of 60 pairs by seed, 30 with a shared path and 30 without, stratified by repository. Clone only the repositories those pairs use. Replay those 60 pairs. This checks the pipeline and the path-disjoint assumption. The full 999-pair run is the validation study.

Features: issue text only. Rank files from the base tree with a fixed BM25 or TF-IDF retrieval baseline, keep the top five, and score the pair by Jaccard overlap. Add a path-masked variant that removes explicit paths and file-like tokens from the issue text. Add a symbol-level variant only after the file-level result is known. Actual changed paths are an oracle diagnostic, never an input.

Metrics: repository-grouped five-fold cross-validation over the 321 repositories, with whole repositories in one fold. Keep all pairs that share a task or base commit in the same fold. Report average precision as the primary metric, ROC AUC, prevalence, precision and recall at the top 10 and 20 percent, and a paired repository-bootstrap interval for predicted overlap minus text. Report the prevalence-weighted result and a case-control result separately, because 756 of 999 pairs share a path and the conflict rate is unknown.

Smallest decision rule: if predicted overlap does not beat text on repository-held-out folds, stop adding location features to the product and report the null. If it does, replicate on the natural cohort before changing the model card.

Limits: the issue text is not the agent prompt. The patches come from pull requests, not agent outputs. A shared base does not prove concurrent dispatch. The 245 MB download and the repository clones should run one worker at a time on this machine.

### 2. Same-task execution-variance control

Question: how often do two independent runs of the same task produce a textual conflict, and what does that imply for a text-only scheduler?

This is a control, not a predictor. Two patches for the same task have identical task text, so a pair-level text model gives them the same score. If such pairs conflict often, task-text ranking cannot protect against duplicates. The operational response would be deduplication or serialization, not a better text model.

Data: 3,515 tasks with at least two resolved nonempty patches, 163,326 possible pairs, from 1,384 repositories. Six repositories overlap the natural cohort. Exclude those six. The prompt is preserved as the first user message, and the base commit comes from the SWE-rebench task catalog. [Trajectory revision](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories/tree/35455389ab51bf5e2306bfd436ef72d0f98bf882).

Smallest pull: select 50 tasks with at least two resolved patches, fetch two patches per task, and join the `base_commit` from SWE-rebench. That is 100 patch strings and 50 task records, not the 2 GB trajectory file. First verify that both patches apply to the catalog base and that the first user prompt matches the task, then replay 100 same-task pairs. Reject mismatches instead of repairing them.

Report: conflict rate with an exact binomial interval, file-overlap rate, and symbol-overlap rate. Compare the rate with 100 different-task same-base pairs from the experiment 1 pair set. Do not fit a model.

The eight-task check already shows why this control matters: 3,331 of 3,350 pairs share a changed path. The conflict rate is still unmeasured. If it is high, the natural cohort's 23 percent is not a ceiling for duplicates. If it is low, execution variance is not the main source of conflict.

Limits: one model and one harness. The runs have no start timestamp, so they are independent executions, not proven concurrent. The sample is selected for repeated successes. Patches may include test edits. The `resolved` flag depends on the benchmark tests.

### 3. Prospective no-forced-overlap pilot

Question: what conflict rate and qualification rate does the operational setting produce when two tasks are sampled independently, with no instruction to share files?

Design: 25 repositories outside SWE-bench, SWE-rebench, ParallACT, CooperBench and the natural cohort. For each repository, select two tasks independently from its issue backlog without inspecting their eventual patches. Choose tasks that can start from the same frozen commit, or record and reject pairs without a verified common base. Freeze both prompts, the base commit and the tree hash before dispatch. Run two agents concurrently in isolated worktrees with no partner information. Capture prompts, model and harness versions, start and end times, separate outputs and failures. Replay the outputs with the same fixed Git procedure.

Sample: 50 pairs. At the natural cohort's 23 percent prevalence and full qualification, that is about 11 or 12 conflicts, with a 95 percent Wilson interval of roughly 14 to 36 percent. This is enough to estimate prevalence and qualification, not to compare models. A model comparison needs about 100 conflicts in the test set, which the [scale-up plan](scale-up-experiment.md) estimates at roughly 1,500 to 1,900 attempts at current prevalence and qualification.

Smallest pull: 25 repository snapshots at the frozen base plus the selected issue text. No new dataset download. Use `git clone --filter=blob:none` and archive the exact commit, or stage a tarball with a recorded SHA-256.

Decision rule: use the result to calibrate the product prior and plan the sample size. Do not tune a model on these 50 pairs and do not claim a scheduling benefit.

Limits: expensive, small, and still not a causal estimate of rescheduling. The agents may behave differently when observed. The prompts are selected from a backlog, which is not a random sample of all work.

## Why not the other sources

| Source | Verdict for this project |
| --- | --- |
| STALE mined tier | Cannot supply textual-conflict positives. All pairs merge cleanly by construction, and only one semantic interference appeared in 417 Django pairs. No license at the pinned commit. Use only as a negative control after permission. |
| STALE constructed tier | Authored interface breaks, 105 of 108 blind runs interfered. Useful for studying semantic coordination, not for prevalence or textual-conflict validation. |
| AgenticFlict | PR-level conflicts, not pairwise. Derived from AIDev, so it is not independent of the natural cohort. |
| CooperBench | Constructed complementary features. 499 of 652 gold patch pairs conflict by construction, so it cannot estimate a natural base rate. |
| ParallACT | Constructed complementary and contradictory tasks. Useful for coordination conditions, not natural prevalence. |
| Multi-SWE-bench | 1,632 tasks in seven languages, but the Python subset has 500 tasks and one same-base pair. Too sparse without scanning every language. |
| SWE-smith | 59,136 synthetic bug-injection tasks, but the public schema has no base commit. The image tag is not a substitute for a verified base. |
| MergeGym | Already reviewed. Its lineage model uses post-change features, and its test set is enriched. |
| SWE-bench | 132 same-base pairs, 15 with a shared path. Use as a pipeline smoke, not as the validation set. |

## Verification and reproducibility

### Pinned sources

| Source | Revision | Access and license | Scoped sample |
| --- | --- | --- | --- |
| SWE-bench | `e48e2bd1e9fecd5bbd641e9414ac59da9f2e69f6` | Public. Card has no license field; code repository MIT; patches remain under repository licenses. | 2,294 test tasks; 132 same-base pairs; 15 with a shared path. |
| SWE-rebench | `89cdfbab4ab1bd8f5a658bb212d1b63624f4f881` | Public. CC BY 4.0; per-task `license_name`; 21 of 1,691 scoped instances have no license value. | 21,336 test tasks; 999 same-base pairs; 321 repositories. |
| SWE-rebench OpenHands | `35455389ab51bf5e2306bfd436ef72d0f98bf882` | Public. CC BY 4.0. | 67,074 runs; 6,306 tasks; 3,515 tasks with at least two resolved patches. |
| STALE-bench | `f7bc831e4eff08b9652acd893553824636ae3985` | Public repository; no LICENSE file. | 447 mined pairs; 36 constructed tasks; 23 control pairs. |
| AgenticFlict | Zenodo v2, DOI `10.5281/zenodo.19396916` | Public. CC BY 4.0; GitHub code MIT. | 107,026 processed PRs; 29,000-plus conflicts; PR-level. |
| CooperBench | `63b9d44d9f39a02fccf5bf0052db48a917a011fd` | Public repository; no LICENSE file; trajectory card reports MIT. | 652 feature pairs; 499 constructed conflicts. |

I checked the sample base commits for `iterative/dvc`, `numba/numba` and `conan-io/conan` through the GitHub API and all three resolved. That is a spot check, not a guarantee that every base commit remains reachable.

### Counts and SQL

The pair counts come from this query over the SWE-rebench test parquet files. It groups by exact repository and base commit, then intersects changed paths extracted from each patch.

```sql
WITH base AS (
  SELECT repo, base_commit, instance_id, patch, created_at
  FROM read_parquet([
    'https://huggingface.co/datasets/nebius/SWE-rebench/resolve/89cdfbab4ab1bd8f5a658bb212d1b63624f4f881/data/test-00000-of-00002.parquet',
    'https://huggingface.co/datasets/nebius/SWE-rebench/resolve/89cdfbab4ab1bd8f5a658bb212d1b63624f4f881/data/test-00001-of-00002.parquet'
  ])
),
g AS (
  SELECT repo, base_commit, count(*) AS n
  FROM base GROUP BY 1, 2 HAVING count(*) >= 2
),
t AS (SELECT b.* FROM base b JOIN g USING (repo, base_commit)),
p AS (
  SELECT a.instance_id AS ia, b.instance_id AS ib,
         len(list_intersect(
           regexp_extract_all(a.patch, 'diff --git a/([^ ]+) b/', 1),
           regexp_extract_all(b.patch, 'diff --git a/([^ ]+) b/', 1)
         )) AS shared
  FROM t a JOIN t b
    ON a.repo = b.repo AND a.base_commit = b.base_commit
   AND a.instance_id < b.instance_id
)
SELECT count(*) AS pairs,
       count(*) FILTER (WHERE shared > 0) AS overlap_pairs,
       count(*) FILTER (WHERE shared = 0) AS disjoint_pairs
FROM p;
```

The same-task counts come from the trajectory parquet. The query keeps nonempty patches, groups by `instance_id`, and counts tasks with at least two resolved runs.

```sql
WITH t AS (
  SELECT instance_id, model_patch, resolved
  FROM read_parquet(
    'https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories/resolve/35455389ab51bf5e2306bfd436ef72d0f98bf882/trajectories.parquet'
  )
  WHERE model_patch IS NOT NULL AND length(model_patch) > 0
),
g AS (
  SELECT instance_id, count(*) AS n,
         count(*) FILTER (WHERE resolved = 1) AS nr
  FROM t GROUP BY 1
)
SELECT count(*) AS tasks, sum(nr * (nr - 1) / 2) AS resolved_pairs
FROM g WHERE nr >= 2;
```

The count query took about ten seconds in my run with DuckDB set to a 1.2 GB memory limit. It streams column data and does not store the full trajectory file.

### Smallest data pulls

For experiment 1, the smallest practical pull is the two SWE-rebench test parquet files, 245 MB. The command is:

```sh
hf download nebius/SWE-rebench --repo-type dataset \
  --revision 89cdfbab4ab1bd8f5a658bb212d1b63624f4f881 \
  --include 'data/test-*' --local-dir /tmp/cg-swe-rebench
```

For experiment 2, do not download the 2 GB trajectory file. Use the query above with an `instance_id IN (...)` filter for 50 selected tasks, then fetch two patches per task. For experiment 3, the data pull is 25 repository snapshots at the frozen base commits plus the selected issue text.

### Resource budget

The public-data checks in this note used 12 MB for SWE-bench test, 31 MB for the Multi-SWE-bench Python subset, 371 KB for STALE's Django instances, and remote column reads for SWE-rebench and the trajectories. I did not download the full SWE-rebench or trajectory datasets. One DuckDB process with a 1.2 GB memory limit was enough.

The proposed replay runs should use one worker at a time. The local machine has 6.7 GiB of RAM and swap pressure, so parallel repository clones and merges would compete for memory. Measure scratch use on the 60-pair pilot before the full run. The full 999-pair run should wait for that measurement.

## Limits of this note

I did not replay any patch pair, so no conflict labels were generated. All pair counts describe file overlap or base sharing, not textual conflict. The SWE-rebench issue text is not an agent prompt, and the SWE-bench and SWE-rebench patches come from pull requests. The same-task runs are independent executions, not proven concurrent dispatch. STALE has no reuse license. The search was bounded to the sources cited here.

These experiments would produce evidence for or against the location feature. They do not establish a model gain, a scheduling benefit, or a population base rate before they are run.

## Open questions

1. Does path masking remove most of the apparent localization advantage on SWE-rebench?
2. Does symbol-level read-write coupling add over file overlap on the same pairs?
3. Does a conflict model trained on pull-request issue-fix patches transfer to agent pull-request titles?
4. How much of the natural cohort's conflict rate is execution variance rather than task-intent overlap?

The first two are answerable with experiment 1. The third needs a transfer test after experiment 1. The fourth needs experiment 2 and, eventually, experiment 3.
