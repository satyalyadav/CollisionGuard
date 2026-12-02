# SWE-rebench locked-pair hunk feasibility (label-blind)

Research note, 30 November 2026. Scope: the 978 locked validation pairs. I read no merge label, ran no `git merge`, trained or adjusted no model, and selected no candidate. Counts are aggregate; no per-pair IDs, instance IDs, patch paths, or proxy IDs appear here. Only this note was written in the repository; the diagnostic scripts and aggregate JSON stayed under `/tmp/opencode`.

## Result

Two different counts answer the question, and they should not be conflated. The rows below overlap; they are separate measures, not a partition.

| Measure | Pairs | Share of 978 |
| --- | ---: | ---: |
| Non-identical base-coordinate interaction | 204 | 20.9% |
| ... in a nested or stacked pair | 181 | 18.5% |
| ... in a non-nested pair | 23 | 2.4% |
| Only identical edits at shared coordinates | 449 | 45.9% |
| No shared changed line | 294 | 30.1% |
| Byte-identical patches | 16 | 1.6% |
| Near-duplicate patches (changed-line Jaccard >= 0.95) | 42 | 4.3% |
| One-sided patch supersets (>=90% containment, >=1.2 size ratio) | 288 | 29.4% |
| Nested at >=90% containment at the same base coordinates | 610 | 62.4% |

The interaction measure uses exact base coordinates. A pair counts when both patches remove the same base line, insert different text at the same base gap, or collide on a path delete or create. Identical edits are excluded because they merge clean. Hunk context lines are never counted as edits.

The 204 are base-coordinate collisions that a same-base replay would present to Git. They are not labels. Of the 204, 181 sit in pairs where one patch's changed lines are at least 90% contained in the other at the same coordinates. Those pairs behave like stacked or duplicate pull requests: one patch already contains most of the other's changed lines, so the collision is an artifact of comparing both heads on the same base. They are not independent task pairs.

The estimate that excludes nested pairs is 23 pairs (2.4%). If the nesting threshold is tightened to 70%, the count is 13 pairs (1.3%) in 12 repositories. The 20% conclusion below does not change between 13 and 23.

## What the counts mean

The locked set is not a supply of independent conflict positives. Of 978 pairs:

- 610 have one patch's changed lines at least 90% contained in the other at the same base coordinates. Of those, 426 have only identical edits and 181 have a non-identical interaction. The remaining 3 have neither.
- 74 have partial containment below 90% but some shared changed content. Of those, 23 have a non-identical interaction, 23 have only identical edits, and 28 have neither.
- 294 share no changed line at all. This includes the 233 path-disjoint pairs. None interacts.

That partition is exhaustive: 610 + 74 + 294 = 978.

Path-level collisions are a small part of the total. 106 pairs have a delete, create, or rename collision on a shared path. 98 of those are the same delete on both sides and merge clean. Eight are non-identical, so rename and delete handling contributes 8 of the 204 interactions.

Same-line removals dominate the interaction signal: 596 pairs remove at least one common base line. Same-gap different insertions occur in 44 pairs. The categories overlap.

The pilot's result is consistent with this composition. Nineteen labeled pairs all merged clean, and the pilot restricted selection to singleton repositories. The locked remainder contains the multi-pair repositories, where nesting is concentrated. The zero-conflict pilot is not evidence that the remainder is conflict-free.

## Data and integrity

Inputs:

| Input | Identity |
| --- | --- |
| Task catalog | `nebius/SWE-rebench`, revision `89cdfbab4ab1bd8f5a658bb212d1b63624f4f881`, `test` split |
| Parquet 1 | `test-00000-of-00002.parquet`, 101,556,119 bytes, SHA-256 `39d4791f12cf5ee2a2e56d47eeef559642a800534ff053e1ae3acab0a0c87067` |
| Parquet 2 | `test-00001-of-00002.parquet`, 109,723,276 bytes, SHA-256 `c50af8bffbfe70fc3a89b2e47825f299bc04c1058318fe2263b7e4857f8193d7` |
| Frozen selection | `data/private/research/swe-rebench-external-pairs/selection.json`, canonical SHA-256 `4c325c6189a17098b49491ebdc0798ea9d803a251fd2c966c6549bbb81aec232` |
| Pair pool | `data/private/research/swe-rebench-external-pairs/pool.json`, pool SHA-256 `7d6515041940bc6f945ad2f93397f0947013f71704ff80b29598a99e0c93c303` |

The selection records `labels_consulted: false`. The locked list has 978 pairs. The 978 locked pairs form 778 same-base groups, with 1,956 task slots, 1,649 distinct tasks, and 300 repositories. Twelve pairs are license-incomplete. The strata are 745 path-overlap pairs and 233 path-disjoint pairs.

Checks performed in the same pass:

- All 21,336 parquet rows were scanned; both file hashes matched the pinned values.
- Each of the 1,649 distinct task patches matched the SHA-256 recorded in the pool.
- Each patch's `diff --git` path count matched the pool's `changed_paths_count`.
- Parsed shared-path status matched the pool on every pair.
- The 233 path-disjoint pairs produced zero interactions.
- The selected pair count, repository count, and strata matched the frozen summary.
- No problem-statement text, test-patch text, repository archive, or replay record was read. No validation outcome was opened.

## Method

The projection reads only `instance_id` and `patch` from the two parquet files, in 32-row batches. It keeps the 1,649 distinct task patches in the frozen pairs and discards everything else. Peak work is one batch plus the retained patches. It runs as one process with no network access.

For each patch file section, the parser records:

- the set of removed base line numbers and their text;
- each insertion gap, defined as the number of base lines before the insertion point, with the inserted text;
- delete, create, and rename flags.

A path counts as an interaction when the two sides share a removed base line, insert different text at the same gap, or have a non-identical delete, create, or rename collision. A path whose removed set and inserted text are identical on both sides is an identical edit, not an interaction. This is narrower than hunk-interval overlap: context lines are excluded, so two hunks that merely abut in the diff do not count.

Nesting is the fraction of the smaller patch's changed markers that appear in the larger patch at the same path, base line or gap, and text. This is a containment measure, not a Git ancestry test. A pair at or above 90% is called nested. The cause can be a stacked branch, a shared prerequisite commit, or cumulative patch extraction; this analysis does not distinguish them.

No Git merge was run. No merge label was read. The pilot's published aggregate is cited only as context.

## 20% flag budget and repository constraints

The budget is 20% of 978, or 196 pairs.

| Set | Positive pairs | Repositories | All pairs in those repositories |
| --- | ---: | ---: | ---: |
| All interaction proxies | 204 | 107 | 578 |
| Non-nested, < 90% containment | 23 | 20 | 168 |
| ... excluding the 100-pair repository | 20 | 19 | 68 |
| Non-nested, < 70% containment | 13 | 12 | 122 |

The repository clustering is the main constraint. Of the 23 non-nested positives, 18 repositories contribute one, one contributes two, and one contributes three. The repository with three positives is the 100-pair repository. Labeling all 20 positive repositories therefore costs 168 pairs: 100 from that one repository and 68 from the other 19. At the 196-pair budget, that leaves 28 labels for negatives.

At 196 labels, a flagger that must fill the budget and has perfect recall of the 23 independent positives would reach at most 23/196 = 11.7% precision. A random 20% draw would average about 4.6 positives. Neither supports a stable comparison.

The 181 nested interactions change the arithmetic. All 204 proxies sit in 107 repositories covering 578 pairs, or 59% of the pool and 2.95 times the budget. Whole-repository labeling cannot cover them at 20%. Pair-level labeling of the 204 could fit, but 181 of the positives would be stacked-PR replays.

A repository-held-out evaluation has at most 20 positive repositories. With 18 of them contributing one positive, a five-fold split would have roughly four positive repositories per fold, and some folds would have fewer. That is thin for a comparison that needs both classes in each held-out fold.

A full single 978-pair replay is mechanically unproven at this scale. The pilot replayed 20 small singleton pairs in 84.3 seconds cold and 46.4 seconds warm, with 8.1 MB of source archives. The validation remainder includes large multi-pair repositories; download volume, wall time, and failure rate were not measured. Even if the replay completes, 92% of the pairs are nested or non-overlapping, and only 23 pairs are independent interaction candidates.

**Verdict.** The locked 978 is not viable as a broad independent-pair external evaluation at a 20% flag budget. The budget is not the binding limit; the positive supply is. It can support a small, explicitly labeled audit of 20 to 23 non-nested interaction pairs: 23 labels at pair level, 68 labels if the 19 repositories outside the 100-pair repository are labeled whole, or 168 labels if every positive repository is admitted whole. It cannot support a claim about conflict-prediction performance across the remainder. A remedy requires a new pre-registered selection or freeze; choosing pairs from these proxy signals now would contaminate the held-out split.

## Public dataset check

The closest public source with true text-conflict positives and exact base and head commits is **AgenticFlict**, joined to **AIDev** for issue text.

Verified metadata, without downloading either dataset:

| Item | Value |
| --- | --- |
| AgenticFlict record | Zenodo DOI `10.5281/zenodo.19396916`, published 2026-05-11, CC BY 4.0 |
| Archive | `AgenticFlict.tar.gz`, 148,517,335 bytes |
| AgenticFlict counts | 107,026 processed PRs, 29,609 conflicting PRs, 27.67% conflict rate, 336,000-plus conflict regions |
| AgenticFlict fields | `pr_key`, `repo_full_name`, `pr_number`, `conflict_label`, `base_oid`, `head_oid`, `created_at`, `closed_at` |
| Code license | MIT for the `unlv-evol/AgenticFlict` repository |
| AIDev revision | `hao-li/AIDev` at `b8dc67df93e7c11f6f20c84129db7232eb1ec253`, CC BY 4.0 |
| AIDev issue tables | `related_issue` (`pr_id`, `issue_id`, `source`); `issue` (`id`, `number`, `title`, `body`, `user`, `state`, `created_at`, `closed_at`, `html_url`) |

The conflict labels are generated by deterministic Git merge simulation, and every row carries the base and head OIDs used. The issue tables supply issue text and timestamps, and `related_issue` maps PRs to issues. That covers true text-conflict positives, exact base/head, and issue text in one lineage.

The gap is the "prestart" clause. In a 100-row viewer sample of `related_issue`, every `source` value was `body`. The link was extracted from the PR body, which is written when the PR opens, after coding has started. The issue has its own `created_at`, so its text can be checked against the PR's `created_at`, but the association itself is not proven to exist before the task starts. The join is also not one key: AIDev's `pr_id` must be resolved through its pull-request table to repository and number, then matched to AgenticFlict's `pr_key`. And the unit is one PR against its base, not two co-active task heads. AgenticFlict is independent of SWE-rebench but derived from AIDev, so it is not independent of the AIDev natural cohort.

No public dataset found in this check satisfies all of: independent collection, true textual-conflict positives, exact base and head, and a proven pre-start issue link at the pair level. The alternatives I checked are resolution benchmarks without issue linkage: Merge-Bench (7,938 real conflict hunks, 1,439 repositories) and ConflictBench (180 curated Java scenarios). A NeurIPS 2026 poster, SWE-Git-Bench, reports 129 real merge commits with conflicts from SWE-bench-family pools, but I did not find a public artifact in this check, and its target is conflict resolution, not pre-start pair prediction.

## Limits

- These are proxies, not labels. A same-line, different-text edit usually conflicts, but the analysis does not prove it. The line-level measure is narrower than hunk-interval overlap because it excludes shared context lines, so it is a lower bound for interval-based interaction. Adjacent edits that Git might conflict on are counted separately (one pair) and not treated as interactions. Semantic conflicts and conflicts caused by test or build files are also invisible here.
- The nesting measure is identical changed-line containment, not branch ancestry. A pair can be nested because both patches include a shared commit or because one patch is a subset of the other. The cause is not established.
- The 610 nested count depends on the 90% threshold. The independent estimate is 13 at 70% and 23 at 90%. The budget conclusion is the same.
- The parser treats a rename as a delete plus a create. Patches rarely carry rename metadata, so the eight non-identical path collisions are a lower bound.
- Binary files are counted only at path level.
- Pairs are not independent observations. 1,649 distinct tasks fill 1,956 slots; a task can appear in several pairs from the same base group. A base group of five tasks yields ten pairs. The budget analysis treats pairs as units; a task-level or repository-level split would be stricter.
- Repository size, clone cost, and download volume were not measured. The 20% analysis counts pairs, not bytes or time. The 100-pair repository is a clear example of why pair counts alone can understate cost.
- Twelve pairs lack a license value on at least one side. One of them is a nested interaction proxy. Do not redistribute patch text from those pairs.
- The pilot's published aggregate was used only as context. I did not open its private replay records or any validation merge outcome.
- The public dataset check is metadata-only. No dataset files were downloaded; the Hugging Face viewer returned only small first-row samples. No per-record timing check was run.

## Reproduction

The parquet files were already at the pilot path. No new download was made in this session.

```sh
sha256sum /tmp/opencode/cg-swe-rebench/data/test-*.parquet
# 39d4791f12cf5ee2a2e56d47eeef559642a800534ff053e1ae3acab0a0c87067  test-00000-of-00002.parquet
# c50af8bffbfe70fc3a89b2e47825f299bc04c1058318fe2263b7e4857f8193d7  test-00001-of-00002.parquet

uv run --no-project --with pyarrow==21.0.0 \
  python /tmp/opencode/final_aggregate.py
```

The script reads the frozen `selection.json` and `pool.json`, streams the two parquet files with a two-column projection, and writes aggregate counts to `/tmp/opencode/hunk-feasibility.json`. It publishes no per-pair record. The containment and whole-repository cost cross-checks were produced by `/tmp/opencode/crosstab.py`, `/tmp/opencode/budget_correct.py`, and `/tmp/opencode/repo_map.py` with the same `uv run --no-project --with pyarrow==21.0.0` prefix. All are temporary diagnostic files; only this note is retained in the repository.

Dataset metadata checks used only HTTP metadata endpoints:

```sh
curl -sL https://zenodo.org/api/records/19396916
curl -sL https://huggingface.co/api/datasets/hao-li/AIDev
curl -sL 'https://datasets-server.huggingface.co/first-rows?dataset=hao-li/AIDev&config=related_issue&split=train'
curl -sL 'https://datasets-server.huggingface.co/first-rows?dataset=hao-li/AIDev&config=issue&split=train'
```

No `hf download`, `git merge`, repository clone, model call, or training run was used. GitHub reads were limited to repository metadata and the AgenticFlict README.

## What this does not do

- It does not label any validation pair.
- It does not estimate a true conflict rate. The 204 and 23 are base-coordinate interaction proxies.
- It does not select a pilot, a training set, or a test subset from the locked remainder.
- It does not tune a predictor or change a model on these signals.
- It does not touch the SWE-rebench `filtered` split or any non-test data.
- It does not establish a public pair-level dataset that meets every collection criterion.

The frozen selection remains unchanged. Any later evaluation that uses the 978 must keep the pair-to-repository and pair-to-base-group relationships intact, report the nested and license-incomplete cases in the denominator, and pre-declare any containment filter before reading labels.
