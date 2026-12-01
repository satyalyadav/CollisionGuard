# Prospective enrollment slate

## Frozen protocol

Protocol v1.2 was frozen at 2026-12-01T01:25:21Z, before further candidate screening. Its SHA-256 is 90b0fb0c92f19bc52df3c25538d4c8c2bd07b471aad9d413dd206df9b2b67891, recorded in the private protocol and protocol.sha256. Version 1.2 supersedes v1.1 because the first two repository batches exposed some open PR descriptions in a projection. We invalidated those two repositories and removed PR records from the saved inventories.

The purpose is to enroll up to eight provisional pairs of real, open Python code issues for later dispatch. This capture is not itself dispatch-time evidence and does not prove co-activity. GitHub reads use gh only. There will be no clones, code inspection, changed-path inspection, forecasts, outcome/replay reads, or external writes.

### Fixed repository frame

The source frame is the first 200 results (two pages of 100) from GitHub repository search with query language:Python stars:100..10000 fork:false archived:false, sorted by stars descending. Search results and each page's capture time and filtered-response hash are saved privately. A repository is eligible only when metadata says it is public, Python, not a fork or archived, has a nonempty SPDX license identifier other than NOASSERTION, and has a default branch. Exclude every repository in the natural cohort repository set, not just its training subset. The exclusion input was derived from only the repo and split columns of data/natural-cohort-2026-11/hf/pairs.csv: 673 rows, 616 distinct repositories, 370 training repositories. The sorted full-repository and training-repository set hashes are recorded in the private protocol.

Eligible repositories are ranked by ascending SHA-256 of the UTF-8 string prospective-enrollment-2026-12-01/repo/<owner/name>. Query issues for the first 48 repositories in that fixed order, or all eligible repositories if fewer than 48. No later search expansion or substitutions are allowed. The inventory, excluded repositories, and exclusion reasons remain private.

### Issue screening and pair selection

For each selected repository, the fixed query returned at most 30 newest-created open records. GitHub's issues endpoint also returns PR records, so we removed all PR records from the saved screening inventories. Do not request or store labels. Exclude bodies over 20,000 characters. Record original response capture times and hashes plus sanitized projection hashes.

An eligible issue must be an ordinary, specific code-maintenance task with enough current issue text to identify a benign, bounded change and at least one testable acceptance signal. Exclude feature roadmaps, broad rewrites, security-sensitive work, duplicates/umbrellas, support questions, blank or unusable reports, issues assigned to a person, pull requests, and issues whose text directly identifies an existing PR. These judgments use only the captured issue text and metadata. If issue text alone is unclear, comments may be read only to establish solvability or acceptance criteria, at most 10 comments for that issue; capture their timestamp and hash. If comments expose an implementation or PR, exclude the issue.

For each repository, rank issue records by ascending SHA-256 of prospective-enrollment-2026-12-01/issue/<owner/name>#<issue-number>. Scan that order. A text-qualified issue explicitly requests a code behavior or maintenance change and includes at least one testable acceptance signal: a reproduction with expected behavior, an explicit expected-versus-actual statement, a desired observable result, or a stated test/regression expectation. Reject docs-only, support-only, security-sensitive, broad, blank, duplicate/umbrella, or too-unclear-to-test issues. Record each screened issue's decision and reason. Take the first qualifying issue, then the next qualifying issue whose requested behavior is textually distinct. This is the repository's sole pair. Check only those two issues' timeline projections for cross-referenced PRs; if either has a linked PR, that repository contributes no pair. Do not try another pair for that repository. Thus there can be at most one pair per repository. Select accepted pairs in repository hash order until eight are reached. If fewer than eight qualify, report the shortfall without expanding or relaxing the frame.

We excluded repository slots 1 and 2 because the initial display included PR descriptions, and invalidated their provisional pairs. Continue deterministically from repository slot 3 through slot 48, without adding repositories or replacing a failed pair within a repository. No selection step uses labels, code, changed paths, task overlap, suspected conflict, or any future change or outcome. "No known implementation or assigned PR" means the issue is currently open, unassigned, has no direct PR reference in its captured text/comments, and has no PR cross-reference in the captured timeline projection. This metadata-only check cannot prove that no unlinked implementation exists; report that limit.

For every selected issue, preserve exact current title and body, URL, number, creation/update times, capture time, response hash, the two or more acceptance signals supported by the text (or mark the issue ineligible if none), and plausible implementation options only when the text supports them. Record current repository default branch, immutable head commit SHA and tree SHA with individual capture times and hashes. These captures are close in time but not atomic; retain each timestamp rather than claiming a single simultaneous snapshot.

## Frozen selection results

The collection stopped at repository slot 32 after finding eight accepted pairs in eight distinct repositories. The pairs are disjoint from the natural cohort repository set. Their issue text and full metadata remain private.

| Slot | Repository | Issues |
| --- | --- | --- |
| 8 | `MrS0m30n3/youtube-dl-gui` | #538, #533 |
| 11 | `pwr-Solaar/Solaar` | #3367, #3353 |
| 12 | `guaguastandup/zotero-pdf2zh` | #396, #282 |
| 15 | `domlysz/BlenderGIS` | #1048, #1060 |
| 19 | `tubearchivist/tubearchivist` | #658, #306 |
| 21 | `Uberi/speech_recognition` | #853, #897 |
| 25 | `LmeSzinc/AzurLaneAutoScript` | #6193, #6153 |
| 32 | `lyhue1991/eat_tensorflow2_in_30_days` | #17, #50 |

The frozen private manifest is `data/private/research/prospective/enrollment-2026-12-01/manifest.json`. Its SHA-256 is `dd69938c18f266bb34c407130f6c0b7cb2cf10ffc194653405a27e3595e9d81d`. It contains the exact selected issue titles and bodies, per-call timestamps and response hashes, timeline projections, the comment snapshots needed for solvability checks, and each repository's default branch head commit and tree. Issue text remains private; repository license metadata does not license reproducing it.

The fixed search returned 200 repositories; 164 passed the repository filters, and 48 were queried for issues. Two repositories in the first 200 matched the natural cohort, both in its training split, and were excluded. The sanitized inventories contain 755 non-PR issue records; 538 PR records were redacted, and 10 oversized issue bodies were excluded. Of the 30 slots screened from 3 through 32, 8 yielded accepted pairs, 11 selected pairs were rejected for linked PRs, and 11 did not yield two eligible distinct issues.

Exact current default heads and trees were accessible and captured for all eight accepted repositories. These are enrollment-time bases, not dispatch-time snapshots. The issue, timeline, repository, and commit reads were separate non-atomic calls; the manifest keeps each call's timestamp and hash. No agent dispatch windows or co-activity have been recorded. The timeline check rules out only linked PR cross-references, not unlinked implementations.

Dispatch viability needs a fresh check for `youtube-dl-gui`: its captured default commit is dated 2018-10-11, and a 2021 comment on a noncandidate issue says the project was abandoned. The captured `eat_tensorflow2_in_30_days` default commit is dated 2022-09-22. Issue #17 includes a proposed TensorFlow API correction in its own text; no source implementation was inspected. Issue #6193 in AzurLaneAutoScript includes a temporary local workaround that its author says is not recommended for merging. Issue #897 in `speech_recognition` describes model-weight licenses in its text; those claims were not independently verified. Recheck these details before dispatch.

The audit trail records these procedure deviations. The first two repository projections exposed PR descriptions; we invalidated both slots and redacted PR records from saved inventories. In slots 13–16 and 32, we displayed bounded issue summaries beyond the stopping rank before all dispositions. In slots 14 and 15, we also displayed later issue bodies. We kept the fixed rank scan and first-two-qualifier rule, and did not use later-ranked issues to select pairs. Slot 25's first pass omitted rank-1 issue #6164 and selected nothing. It made no timeline calls. We corrected the error before selecting #6193 and #6153.

## Operator steps for dispatch-time snapshots

Before assigning either task, repeat the checks below with fresh captures. If an issue is closed, assigned, materially changed, or has a linked PR, do not dispatch it; enroll a new issue through a separately frozen protocol.

For a valid dispatch, capture a fresh issue projection and timeline for both issues with `gh api`, recording each call's UTC start/end and SHA-256. The issue projection should include only number, title, body, state, assignees, creation/update times, comment count, and URL. Do not request labels. Read comments only if the issue text is no longer enough to establish solvability or acceptance criteria. Confirm both issues remain open and unassigned and neither has a direct PR reference or timeline PR cross-reference; if either issue materially changed, closed, became assigned, or gained a PR, do not dispatch it.

Capture the repository's current default branch with `gh api repos/OWNER/REPO`, then fetch that branch's commit and tree with `gh api repos/OWNER/REPO/commits/BRANCH`. Record each response's UTC start/end and SHA-256. Use that same immutable commit for both tasks. Create one temporary shared snapshot with `gh repo clone OWNER/REPO PATH -- --filter=blob:none --no-checkout`, then run `git -C PATH fetch --depth=1 origin COMMIT_SHA` and `git -C PATH checkout --detach COMMIT_SHA`. Verify `git -C PATH rev-parse HEAD` equals `COMMIT_SHA` and `git -C PATH rev-parse 'HEAD^{tree}'` equals the recorded tree. If the exact commit cannot be fetched, stop rather than substitute another head. Preserve the dispatch issue projections, hashes, and base metadata beside the snapshot.

Use each issue's captured text as its provisional brief. Start the two agents against the same snapshot and record each exact UTC start and end. A pair has a co-active interval only when `max(start_1, start_2) < min(end_1, end_2)`; record that interval explicitly. These later steps establish real co-active windows and dispatch-time inputs, which this enrollment manifest does not claim to provide.
