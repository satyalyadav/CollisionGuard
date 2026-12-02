# Strict pre-coding cohort label audit

Status, 2 December 2026: post-hoc audit of the 60-pair strict development
cohort. This note preserves the original results and reports a label-corrected
sensitivity beside them. It is not confirmatory, does not open the sealed
holdout, and does not change any predictor artifact. The public report uses
neutral case labels C1-C9; the private case map and as-run evidence are kept
in a private local directory and are not part of this repository.

## What to show

- The robust result is task-to-file retrieval: recall@5 0.376 for SweRankEmbed
  versus 0.208 fixed lexical and 0.152 learned, paired +0.168 (0.107 to 0.236),
  bootstrap share 1.000. The external check replicates it: 0.617 versus 0.363
  and 0.495, paired +0.254 (0.143 to 0.379).
- The downstream conflict result is not robust. The only interval that
  excluded zero in the original 60-pair, nine-conflict run was the encoder
  minus fixed AUC, +0.121 (0.009 to 0.264). One source conflict does not
  reproduce on the current PR heads. With that label corrected to clean
  (60 pairs, eight conflicts), the same difference is +0.073 (-0.019 to
  0.202). No interval excludes zero.
- The five-of-nine "zero shared changed paths" finding is a label-validity
  finding, not evidence that file localization fails. Three of the five are
  conflicts between one task's patch and changes present in the other head but
  outside its PR-view task diff; C4 is a rename/path-migration case with no
  common base; the fifth (C3) is the non-reproducing label. Only two of nine
  conflicts have the actual conflict path in both task diffs, and only one is
  a verified independent task-task conflict.
- Do not present the downstream overlap score as a demonstrated gain, and do
  not present the cohort as nine independent task-task conflicts.

## Cohort and provenance

The canonical strict subset has 60 pairs in 60 repositories: 51 clean and 9
conflict, prevalence 0.15. It is drawn from 526 development IDs; the 147 sealed
test IDs were never scored. The table, sealed manifest, prestart protocol and
stage manifest match their pinned hashes: table file
`f18c581b6dc905a4...`, prestart protocol self-hash `064cfaea...`, sealed
manifest `ac0cf887...`, stage manifest `bd19b42e...`.

Labels and conflict paths come from the CC-BY replication package
`rq3_merge_replay_full.csv`, whose merge labels are `git merge-tree` replays of
the PR final heads fetched in July 2026. Task text comes from AIDev. The
predictor snapshot is the newest first-parent commit at or before the earlier
PR creation time, staged as a normalized tar. Changed-file lists in
`repo-data.jsonl` are GitHub's PR-view diffs fetched in November 2026. The
label time, head time and changed-file time are therefore not guaranteed to
agree.

Two provenance checks matter:

- 39 of 60 pairs share the same recorded PR base; 21 do not. Using each PR's
  own branch point (`merge-base(PR base, PR head)`), 41 of 60 pairs have both
  branch points equal to the pair merge base; 19 do not. Among the nine
  conflicts, only C3 and C9 have both branch points at the pair base. The
  other seven involve a branch whose start is not the recorded pair base.
- Seven of 60 pairs had at least one force-push at some point. Only C3 has a
  force-push after the source's July-2026 snapshot: PR A on 2026-04-10 and
  2026-08-04, PR B on 2026-08-04. The other 59 current heads still reproduce
  their labels; no post-July force-push event was found for them.

These are cohort-validity facts, not claims about dependencies. They say that
a final-head merge is not the same experiment as two independent tasks starting
from one pinned snapshot.

## Final-head label replay (all 60)

Method: fetch each recorded base, PR A head and PR B head by exact SHA, then
run

```sh
git merge-tree --write-tree --merge-base=<pair_base> <head_a> <head_b>
```

Exit 0 is clean; exit 1 with `CONFLICT (...)` lines is a textual conflict; any
other result is an error. The explicit `--merge-base` avoids recomputing a base
from shallow history. No fetch or merge-tree error occurred.

Result: 59 of 60 labels reproduce. All 51 source-clean labels replay clean.
Eight of nine source-conflict labels replay as conflict with the same paths and
types:

| Case | Source | Replay | Conflict paths / types |
| --- | --- | --- | --- |
| C1 | conflict | conflict | 1 content |
| C2 | conflict | conflict | 1 content |
| C3 | conflict | **clean** | none |
| C4 | conflict | conflict | 4 content + 1 modify/delete |
| C5 | conflict | conflict | 1 content |
| C6 | conflict | conflict | 1 content |
| C7 | conflict | conflict | 2 content + 1 add/add |
| C8 | conflict | conflict | 4 add/add + 2 content |
| C9 | conflict | conflict | 1 content |

C3 is the only disagreement. Its source conflict path is present only in PR B's
task diff, not PR A's; PR A's task diff touches two other files. The current
heads replay clean. The source label is consistent with a July-2026 head state,
but both PRs were force-pushed on 2026-08-04, after that snapshot. The table
label and the November changed-file lists therefore describe different heads.
The original label is preserved; C3 is treated as clean only in the corrected
sensitivity below.

No other post-July force-push event was found, and the other 59 labels replay,
so this is one isolated temporal mismatch rather than a general stale-head
problem.

## The five conflicts with zero shared task paths

The five are C1, C3, C4, C5 and C7. "Zero shared" refers to the PR-view task
diffs in `repo-data.jsonl`, which are the task-authored changes. It does not
mean the conflict path is absent from the merge: the final-head merge also
contains commits present in a head but outside its PR-view task diff. The
effective diff of a head against the pair base includes those commits; the
PR-view diff does not.

| Case | Source conflict paths | Task files A/B | Any task share | Conflict path in both task diffs | Effective pair-base share | Task-only result | Reading |
| --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| C1 | 1 | 2 / 2 | 0 | no | 1 | clean at anchor | A task vs B non-task branch state |
| C3 | 1 | 2 / 2 | 0 | no | 0 | clean at common base | stale-head false positive |
| C4 | 5 | 7 / 2 | 0 | no | 3 | not applicable | old/new path migration, no common base |
| C5 | 1 | 5 / 18 | 0 | no | 1 | not applicable | A task vs B non-task branch state |
| C7 | 3 | 9 / 16 | 0 | no | 7 | not applicable | A task vs B non-task branch state |

For C1, C5 and C7 the conflict path is in one task's PR-view diff and in the
other head's effective diff, but not in the other task's PR-view diff. The
textual conflict is real, but it is between a task patch and branch state
outside the other task's PR-view diff. C4 is the rename-shaped exception: the
conflict set mixes old and new paths and no candidate base admits both task
patches. C3 has no effective share either, and replays clean; it is the
temporal mismatch described above.

C4 is the only rename-shaped case. Its five conflict paths include the old
`request_processor/openai_batch_request_processor.py` and the new
`request_processor/online/*_online_request_processor.py` names, with one
modify/delete. This is a real path migration, not case or directory
normalization. No case-only, directory/file or separator normalization
artifact was found in the nine cases.

The two other conflicts that do share a task file are not evidence for a
task-task conflict either:

- C2 shares `main.js` in both task diffs, but the actual conflict is
  `.gitignore`, which only A's task touches. The shared file merges clean.
- C8 shares one non-conflict source file; all six conflict paths are B's task
  files, which appear in A's head but not in A's task diff. The task-only merge
  is clean.

So the correct count is: 4 of 9 conflicts share *some* file in the two task
diffs, but only 2 of 9 (C6 and C9) share the *actual conflict path*. C2 and C8
are the two false positives in the "any shared file" ceiling readout.

## Task-only counterfactual

For each conflict, the exact GitHub PR `.diff` was applied to the stage anchor
and to each recorded PR base with `git apply --cached --3way`, committed with
`git commit-tree`, and merged with `git merge-tree --write-tree
--merge-base=<candidate_base>`. The diff path sets match the PR-view changed
file lists exactly for all 18 task sides, so these are the task-authored
patches, not effective pair-base diffs.

| Case | Candidate base with both patches applied | Result | Reading |
| --- | --- | --- | --- |
| C1 | stage anchor / PR A base | clean | task patches compatible |
| C2 | stage anchor | clean | task patches compatible |
| C3 | common PR base | clean | false positive |
| C4 | none | not applicable | one side's paths absent at the other's base |
| C5 | none | not applicable | one side's paths absent at the other's base |
| C6 | PR A base | clean | A's base is B's merge commit; sequential re-merge |
| C7 | none | not applicable | one side's paths absent at the other's base |
| C8 | PR B base | clean | task patches compatible |
| C9 | common base / anchor | **conflict** | one independent task-task conflict |

Counts: one verified independent task-task conflict (C9), five task-patch-
compatible cases (C1, C2, C3, C6, C8), and three cases with no candidate base
where both task patches apply (C4, C5, C7). C6 is compatible but not
independent: A's recorded base is B's merge commit, so the final-head replay
re-merges B into a branch that already contains B.

The three "not applicable" cases are apply/eligibility failures, not merge
conflicts. In each, one task's patch targets a path that does not exist at the
other task's base. They cannot be counted as task-task conflicts or as clean
task-task merges without inventing a common start.

## Corrected metrics

The only correction applied to the full 60-pair table is C3: conflict to clean.
The original result JSON is unchanged. Scores are the frozen per-pair scores
from `swerank-embed-dev-scores.json`; the corrected label vector changes one
row. Intervals are repository bootstrap, 2000 draws, seed 20261206.

| Comparator | Original AP (95% CI) | Original AUC (95% CI) | Corrected AP | Corrected AUC |
| --- | ---: | ---: | ---: | ---: |
| SweRankEmbed | 0.237 (0.083-0.524) | 0.566 (0.365-0.777) | 0.226 | 0.540 |
| Fixed lexical | 0.176 (0.081-0.397) | 0.446 (0.274-0.656) | 0.167 | 0.466 |
| Learned 62-fit | 0.204 (0.085-0.450) | 0.532 (0.315-0.748) | 0.199 | 0.540 |
| Blend | 0.208 (0.076-0.484) | 0.497 (0.283-0.721) | 0.201 | 0.480 |

Corrected cohort: 60 pairs, 60 repositories, 8 conflicts, prevalence 0.133.

| Paired difference | Original | Corrected |
| --- | ---: | ---: |
| Embed minus fixed AP | +0.061 (-0.035 to +0.235) | +0.059 (-0.042 to +0.247) |
| Embed minus fixed AUC | **+0.121 (0.009 to 0.264)** | +0.073 (-0.019 to 0.202) |
| Embed minus learned AP | +0.033 (-0.147 to +0.274) | +0.027 (-0.181 to +0.305) |
| Embed minus learned AUC | +0.035 (-0.178 to +0.238) | 0.000 (-0.219 to +0.212) |
| Blend minus fixed AP | +0.031 (-0.013 to +0.179) | +0.034 (-0.012 to +0.188) |

The original only interval excluding zero was the AUC difference against fixed
lexical. It no longer excludes zero after removing one non-reproducing label.
There is no downstream conflict-prediction gain in the corrected sensitivity.

Top-20% corrected: embed 2.10 of 12 (precision 0.175, recall 0.263), fixed 2.00
(0.167, 0.250), learned 2.55 (0.212, 0.318), blend 2.00 (0.167, 0.250).

### Oracle sensitivity

The oracle uses the same 53 rows after seven clean pairs with an empty
changed-file side are dropped. Original: 53 pairs, 9 conflicts, prevalence
0.170. Corrected: 53 pairs, 8 conflicts, prevalence 0.151.

| Score | Original AP / AUC | Corrected AP / AUC |
| --- | ---: | ---: |
| Oracle Jaccard | 0.230 / 0.543 | 0.228 / 0.574 |
| Oracle both-modify | 0.205 / 0.563 | 0.200 / 0.594 |
| Oracle add-add | 0.170 / 0.489 | 0.151 / 0.489 |
| Oracle churn-weighted | 0.241 / 0.543 | 0.241 / 0.574 |
| Embed (same rows) | 0.252 / 0.564 | 0.239 / 0.536 |
| Learned (same rows) | 0.236 / 0.540 | 0.231 / 0.546 |
| Fixed (same rows) | 0.204 / 0.439 | 0.194 / 0.461 |

Ceiling counts: 4 of 9 conflicts share some changed path with 15 of 44 clean
pairs; corrected, 4 of 8 conflicts and 15 of 45 clean. The stricter count is
2 of 9 conflicts (2 of 8 corrected) where the actual conflict path is in both
task diffs. The original statement that the encoder "matches or exceeds every
oracle variant" is not true on the corrected metrics: embed AUC 0.536 is below
Jaccard and churn 0.574, and embed AP 0.239 is marginally below churn 0.241.
All differences are imprecise. No oracle claim should be used as a ceiling on
task localization; the four "sharing" conflicts include two whose shared file
is not the conflict path.

### Retrieval and external check (unchanged)

Retrieval does not use conflict labels, so this correction does not change it.
There are 105 usable task sides and 15 sides with no in-tree target.

| Comparator | Recall@5 | Recall@10 | Recall@20 |
| --- | ---: | ---: | ---: |
| SweRankEmbed | 0.376 | 0.489 | 0.584 |
| Fixed lexical | 0.208 | 0.295 | 0.415 |
| Learned 62-fit | 0.152 | 0.205 | 0.296 |

Paired recall@5, embed minus fixed: +0.168 (0.107 to 0.236), bootstrap share
1.000. The external check has 31 tasks in 31 repositories, 3 missing files
counted as path-only targets, and zero attrition: embed 0.617, learned 0.495,
fixed 0.363; paired embed minus fixed +0.254 (0.143 to 0.379), share 1.000.
Learned full-depth recall@10 is 0.708 and @20 0.853. These are localization
results, not conflict-prediction results.

## Runtime and evaluation protocol

The dev score run used one process, one BLAS thread and a local CUDA GPU. Warm
per-pair p50/p95/max was 0.462 / 4.141 / 8.742 s for the encoder plus both query
embeddings; comparator-only p50/p95 was 0.252 / 3.603 s. Cold path inventory
was 16.425 s; wall time 143.86 s; peak RSS 1,904,056 KB. The one-time embedding
phase is recorded in the withheld local decision log as 1382 s for 98,262 files across 60
tars, with a 150 MB fp16 cache; that phase is not in the result JSON and was
not rerun in this audit. The external check recorded 48.5 s of shallow clones,
75.1 s wall and 1,615,752 KB peak RSS.

The evaluation protocol is the predeclared one: non-interpolated average
precision beside prevalence; repository-grouped percentile bootstrap with 2000
draws and seed 20261206; tie-aware top-20% expected positives; AP and AUC
reported separately. The 60 repositories are distinct, so repository grouping
is pair grouping. Scores were written before dev labels were attached. The
fixed and learned regression guard reproduces the post-gate checkpoint: fixed
AP 0.176 / AUC 0.446, learned AP 0.204 / AUC 0.532. No fit/check repository
overlap exists: 62 fit tasks, 31 check tasks, and zero development repositories
in either set. The sealed test IDs were never scored.

## Integrated versus research only

This published snapshot contains the audit report and aggregate JSON. The
local research branch's commit history and decision trail are withheld from
publication; the findings and the aggregate are unchanged. The benchmark and
audit are not merged into `main` and are not imported by the product CLI. The
product entry points use `features.py`, `files.py` and `model.py`; no SweRank
or oracle module is imported. The model weights are in the gitignored
`models/SweRankEmbed-Small-745d2a06/`; only the pin JSON is committed. The
pin's 13 local file hashes, including `model.safetensors` (273,474,944 bytes),
match the local directory, and the two remote-code files match the pinned
Snowflake revision. Per-row scores, oracle rows, PR diffs and the case map stay
private.

## Repository state at audit time

The audit ran on a clean local research worktree. Local main and the per-task
worktrees were left untouched. The private audited branch history, decision
trail and task outputs are not part of this snapshot. No private data,
credentials, model weights, caches or teammate changes are included.

## Reproduction

The as-run evidence is kept in a private local directory, not in this repository.
The key commands are:

```sh
# exact final-head replay, per pair
git init --bare /tmp/replay && cd /tmp/replay
for sha in <pair_base> <head_a> <head_b>; do
  git fetch --no-tags --depth=1 --filter=blob:none \
    https://github.com/<repo>.git "$sha"
done
git merge-tree --write-tree --merge-base=<pair_base> <head_a> <head_b>

# task-only patch merge, per side
git read-tree <candidate_base>
git apply --cached --3way <pr.diff>
git commit-tree "$(git write-tree)" -p <candidate_base> -m side
git merge-tree --write-tree --merge-base=<candidate_base> <side_a> <side_b>
```

Frozen artifacts:

- `data/natural-cohort-2026-11/swerank-embed-dev-protocol.json` (self-hash
  `c938b911...`)
- `data/natural-cohort-2026-11/swerank-embed-dev-result.json`
- `data/natural-cohort-2026-11/oracle-file-overlap-dev-protocol.json`
  (self-hash `7640597d...`)
- `data/natural-cohort-2026-11/oracle-file-overlap-dev-result.json`
- `data/natural-cohort-2026-11/swerank-embed-external-check-result.json`
- Private scores `swerank-embed-dev-scores.json` SHA-256 `3d274a41...`
- Private oracle rows `oracle-file-overlap-dev-rows.json` SHA-256 `d7d9ba5f...`

Focused tests: `pytest tests/test_swerank_embed_dev.py
tests/test_oracle_file_overlap.py tests/test_prestart_learned.py -q` gives 25
passed. The full suite passes: 553 passed, 1 skipped and 110 subtests passed in
128 s.

## Limits and uncertainty

- The source's July-2026 head SHAs are not in the CSV, so C3 cannot be replayed
  at the exact source heads. The force-push dates make a temporal mismatch the
  best-supported explanation; the exact July state is unrecoverable from the
  public record.
- The task-only counterfactual is diagnostic, not a deployable predictor. It
  uses historical PR diffs and is never an inference input.
- Three conflict cases have no common base where both task patches apply. They
  are neither clean nor conflicting under the task-only definition; they are
  ineligible. Do not impute them.
- One verified independent conflict is far too few for an accuracy claim. The
  corrected 60-pair AP/AUC is a label sensitivity, not a new benchmark.
- The original evidence and label remain in the source CSV and table. The
  correction is a sensitivity, not a silent replacement.
- The encoder is CC-BY-NC-4.0 and was trained on public Python issue-
  localization data; repository overlap with that training data is not
  exhaustively checkable. The cohort is 58/60 non-Python-dominant, which
  limits but does not eliminate the exposure.
- No claim about dependencies, imports or causality is made here. The finding
  is about which diff contains the conflicting text, not about why the text
  changed.
