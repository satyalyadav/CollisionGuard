# Planner conflict stress test: CooperBench gold-patch control

Research note, 1 December 2026 UTC. Scope: a small pre-coding conflict stress test for the frozen planner candidate. I did not run the planner, dispatch an agent, replay a merge, download a source archive, or write outside the private research directory and this note. Current validation labels remain unopened.

## Result

No released CooperBench condition supplies independent, unaware agent edits with separate first-solver patches. I froze a fallback instead: a curated gold-patch control of 10 pairs, one per repository and task, with 10 conflicts and 0 clean labels from the official report. It is a positive-only sensitivity control, not an independent agent-edit sample and not a specificity test.

| Item | Count |
| --- | ---: |
| CooperBench source pairs | 652 |
| Source tasks | 30 |
| Source features | 199 |
| Source repositories | 12 |
| Official gold conflicts | 499 |
| Official gold clean merges | 153 |
| Official gold errors | 0 |
| Previously inspected tasks excluded | 2 |
| Core-subset tasks excluded | 10 |
| Pairs removed by those task exclusions | 319 |
| Eligible pairs after exclusions | 333 |
| Eligible tasks after exclusions | 18 |
| Eligible repositories after exclusions | 10 |
| Frozen sample pairs | 10 |
| Frozen sample tasks | 10 |
| Frozen sample repositories | 10 |
| Frozen sample conflicts | 10 |
| Frozen sample clean merges | 0 |
| Natural cohort repository overlap | 0 of 616 |
| Natural cohort training repository overlap | 0 of 370 |

The sample is conflict-heavy because the exclusion rule was task-level. Excluding the 10 tasks that appear in the 10-pair `core` subset removed 303 pairs, including 107 clean pairs, not 10 pairs. The eligible pool is 288 conflicts and 45 clean pairs, or 86.5 percent conflict. The 10/10 sample is therefore expected from this pool and cannot estimate specificity or a natural conflict rate.

## Why the primary condition is unavailable

CooperBench has three released settings and a no-communication directory. None fits the requested condition.

- `solo` is one agent implementing every feature in a task. It produces one patch, not two separate first-solver patches. The official README says the agent handles both features sequentially.
- `coop` is two agents, each on one feature, with Redis messaging. The released trajectories contain post-start messages, so they are not an unaware condition.
- `coop_wo_comm` has separate patches and no inter-agent channel, but the earlier source audit found that the previously inspected `dspy_task/task8394` prompts already contain partner roles, a planning phase, shared-file instructions and named files. A directory named no-communication does not prove an unaware condition. That pair was inspected in the earlier source audit and is excluded here.
- The paper's solo condition is one agent, not two independent outputs. Running new solo calls per feature would require new agent dispatch, which this task forbids.

The gold feature patches are not agent outputs. They were carved from one pull request per task and 499 of 652 pairs conflict by construction. A control built from them can test whether the planner detects known constructed conflicts. It cannot test independent agent behavior, natural prevalence, or scheduling benefit.

## Frozen sample

The private protocol and manifest were written before any per-pair gold label was opened.

Source pin: `cooperbench/CooperBench` at `63b9d44d9f39a02fccf5bf0052db48a917a011fd`. The dataset card declares MIT. The repository has no LICENSE file. The 12 upstream repositories have their own terms, listed below.

Exclusions:

- `dottxt_ai_outlines_task` task 1371, replayed in the earlier CooperBench audit.
- `dspy_task` task 8394, the previously inspected no-communication pair.
- The 10 tasks that appear in the public `core` subset, as the closest small standard evaluation. The exact teammate sealed manifest was not available. This is a non-duplication boundary, not proof.
- Natural cohort repositories: 0 of 12 appear in the 616-repository cohort, and 0 in its 370 training repositories.

Selection rule, fixed in the private protocol:

1. One repository, one task, one feature pair.
2. Task order is the ascending SHA-256 of `planner-conflict-stress-test/2026-12-01/task/<repo>/<task_id>`.
3. Pair order is the ascending SHA-256 of `planner-conflict-stress-test/2026-12-01/pair/<repo>/<task_id>/<f1>_<f2>`.
4. Repository order is the ascending SHA-256 of `planner-conflict-stress-test/2026-12-01/repo/<repo>`.
5. No label, feature text, patch, changed path, planner output or repository code was used.

Private artifacts, mode 0600 under a mode 0700 directory:

| File | SHA-256 |
| --- | --- |
| `data/private/research/planner-conflict-stress-test/sample.json` | `5e913e340da89511622759a961db4b18eebf79bbfd90c2cc4fc1dfeca03c13ce` |
| `.../protocol.md` | `655a45b33f9e217877df5748da2b79c4fde97fa098491cdac79050fb035dc983` |
| `.../labels.json` | `0f5e29f685a464558a4e326f8b8d32e7edbfbc62308c895e6997345365e371aa` |
| `.../inputs.json` | `a2f7335fb0fecf1ccd5977a4ce622ad19c0e754cd7a29923bc27271a084a506f` |
| `.../base.json` | `ea234f8ff2020ff7869b56a80310f548a58a11bda24f348195132dbbbe128868` |

The exact sample rows, feature brief hashes, base commits and per-pair labels remain private. They are not copied into this note or any public data file.

## Labels and inputs

The label source is `dataset/gold_conflict_report.json` at the pinned revision, SHA-256 `747b27d0e80d6442d3a7b749da3b82370868ef873c54fe09a557289820c3821e`. The official `scripts/check_gold_conflicts.py` produces the labels by applying `feature1.patch` and `feature2.patch` to the task base and running a Git merge. Its summary is 652 pairs, 499 conflicts, 153 clean merges, 0 errors, 76.5 percent conflict, 240.2 seconds.

The frozen 10 pairs all matched the report: 10 conflicts, 0 clean, 0 null labels, 0 patch-apply failures. No label was missing.

Input verification used 40 raw files from the pinned CooperBench revision: two `feature.md` briefs, one `Dockerfile`, and one `setup.sh` per task. All 40 were present. The total returned bytes were 70,668, with a 256 KiB cap per file. The briefs were hashed and discarded; no brief text or patch text was stored in a public file.

The base is the `BASE_COMMIT` value in each task's `setup.sh`, cross-checked against the `git checkout` in its `Dockerfile`. All 10 bases are present, all match the Dockerfile checkout, and all resolve through the GitHub commit API. Eight tasks list only a base commit; two also list a separate `MERGE_COMMIT`, which is not used as the base. The official gold report's labels depend on the task base, so the base and merge commit are kept separate in the private record.

Upstream license metadata for the 10 sampled repositories:

| SPDX | Repositories |
| --- | ---: |
| MIT | 5 |
| Apache-2.0 | 2 |
| BSD-3-Clause | 2 |
| NOASSERTION | 1 |

GitHub reports NOASSERTION for one repository; its terms need a direct check. Treat all feature text and patches as private until the upstream terms are checked per repository. The dataset card's MIT declaration does not clear the upstream repository content.

## What the control can and cannot evaluate

It can evaluate whether the frozen planner assigns a higher risk tier or a nonempty shared path to 10 known constructed conflicts. If the planner misses any of these positives, that is a clear sensitivity failure. A pass on all 10 is necessary but not sufficient.

It cannot evaluate false positives, because the sample has no clean pairs. It cannot estimate a natural conflict rate, because the gold patches are constructed and 499 of 652 conflict. It cannot test independent agent edits, unaware-condition behavior, planner accuracy, calibration, or scheduling benefit. The all-positive class mix follows from the task-level `core` exclusion and the 76.5 percent source rate; it is not evidence about the planner.

The exact sealed evaluation remains separate. The sample excludes the two previously inspected CooperBench tasks and the 10 core tasks, but the teammate's sealed manifest was not available. No claim of complete non-overlap is made.

## Limits

- The control uses gold patches from one pull request per task, not independent agent outputs. It answers a detection question about constructed conflicts, not the project's primary unaware-agent question.
- The sample has 10 pairs in 10 repositories and no clean pairs. It is small and tests sensitivity only.
- The exclusion of whole core tasks removed 303 pairs, including 107 clean pairs. This was conservative and skewed the eligible pool to conflicts. A pair-level core exclusion, together with the 16 pairs in the two prior tasks, would leave 626 pairs; the frozen sample was not revised after labels were opened.
- The base commits are verified as resolvable and match the Dockerfiles. The original Docker build, full checkout tree and patch application were not independently replayed in this pass. The official report's labels are accepted as the primary label source.
- The upstream license for one sampled repository is NOASSERTION. Do not redistribute its feature text or patches.
- No planner forecast was run. No claim about the frozen planner's performance follows.

## Least-expensive next step

Run the existing frozen planner on the 20 exact feature briefs at their 10 pinned bases and compare its risk tiers with the 10 gold labels. This is 20 planner calls or equivalent local model calls, with no re-tuning and no new selection. If the planner misses any of the 10 known conflicts, stop and report a sensitivity failure. If it flags all 10, report that as a necessary positive-control result and do not call it accuracy.

A specificity check needs a separate pre-registered sample with clean pairs. Do not draw it from these labels. Use a new source or a new frozen protocol, and label it as a post-hoc control if any outcome has already been seen.

## Reproduction

The source and label files were read with GitHub CLI only:

```sh
gh api 'repos/cooperbench/CooperBench/git/trees/63b9d44d9f39a02fccf5bf0052db48a917a011fd?recursive=1'
gh api 'repos/cooperbench/CooperBench/contents/dataset/subsets/all.json?ref=63b9d44d9f39a02fccf5bf0052db48a917a011fd' \
  -H 'Accept: application/vnd.github.raw'
gh api 'repos/cooperbench/CooperBench/contents/dataset/gold_conflict_report.json?ref=63b9d44d9f39a02fccf5bf0052db48a917a011fd' \
  -H 'Accept: application/vnd.github.raw'
```

The freeze and input checks used two temporary scripts:

```sh
python3 /tmp/opencode/freeze_stress_test.py
python3 /tmp/opencode/fetch_stress_inputs.py
```

The Hugging Face CLI was used for metadata only, including the `CooperBench/trajectories` card and a file-listing attempt; no dataset file was downloaded. The GitHub reads were bounded to the tree, the subset JSON files, the gold report, 40 small raw files, 10 base-commit checks, 10 upstream repository metadata calls and one source-repository metadata call. No source archive, Docker image or patch was downloaded.

No planner call, agent dispatch, cluster job, merge replay, repository clone, Git administration, external write, subdelegation or change outside the private stress-test directory and this note was made.
