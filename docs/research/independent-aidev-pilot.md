# Independent AIDev candidate pilot

Checked 30 November 2026, Arizona time. This note records a metadata sample for possible merge forecasts made before coding. The source files and selected PR identifiers remain private.

## Result

I froze 30 pairs from 30 repositories. Each pair has two distinct PRs whose AIDev open periods overlap, the same current GitHub base branch name, and two distinct AIDev issues linked through the PR bodies. Both issues were created before the earlier PR. All 60 selected PR rows have a nonempty AIDev agent field. The source values are `Claude_Code`, `Copilot`, and `OpenAI_Codex`. I read that field only after freezing the slate, to check source provenance.

This candidate list does not meet the project's evidence rules for forecasts made before coding. GitHub issue text matched the AIDev snapshot for all 210 issue records checked, but only 16 pairs have one issue whose current wording and complete recorded edit history place that wording before the first PR. No pair has both issue texts verified before the first PR. The AIDev issue-link table has no link timestamp, so none of the 30 has a verified pre-PR task-to-issue association. The [frozen manifest](../../data/private/research/independent-aidev-pilot/run-2026-11-30/candidate-slate.json) has SHA-256 `f84ba1e4e63eb863d9e80dbb09bbf7c26a5d7fc0bf475dfd943bc9d327ef6026`.

Current PR heads are accessible for all 30 pairs. They are the heads returned by GitHub when queried, not the heads at PR opening or at original agent-run completion. No exact contemporaneous output heads or common pre-start snapshots were recovered. I did not fetch Git objects or run merge replays.

## Selection and counts

The source is AIDev revision `b8dc67df93e7c11f6f20c84129db7232eb1ec253`. Hugging Face CLI metadata confirmed that revision. The three cached Parquet files matched the previously recorded SHA-256 hashes; their total size was 438,300,931 bytes. This pass made no source download. The pinned [AIDev dataset README](https://huggingface.co/datasets/hao-li/AIDev/blob/b8dc67df93e7c11f6f20c84129db7232eb1ec253/README.md) documents the release.

| Stage | Count |
| --- | ---: |
| AIDev PR rows | 361,296 |
| PRs with exactly one distinct linked issue | 59,107 |
| Pairs passing the metadata rules before repository de-duplication | 210,952 |
| Repositories after choosing one pair per repository | 1,809 |
| Repositories in the natural benchmark excluded | 616 |
| Metadata shortlist checked through GitHub | 120 |
| Shortlist repositories resolved | 119 |
| Shortlist pairs with the same current base branch name and current heads | 115 |
| Of those, pairs with the same current base SHA | 21 |
| Body-linked pairs with both issue records created before the earlier PR | 105 |
| Frozen candidate pairs | 30 |

The natural benchmark exclusion read only the `repo` column from its 673-row CSV. It did not read conflict labels, changed paths, replay outputs, or PR-agent values. AIDev rows were filtered for one linked issue per PR, different issue IDs, the same repository, nonempty current issue text, overlapping half-open PR periods, and issue creation before the earlier PR. Open periods used `created_at` through `closed_at`, clipped at 31 March 2026. The PR, issue, and link schemas were read from the pinned local Parquet files. The PR table has no base branch or head SHA fields, and `related_issue` has only `pr_id`, `issue_id`, and `source`.

From the first 120 leads, each from a different repository, I queried current GitHub target branch names, base OIDs, and head OIDs with `gh api graphql`. I ranked candidates first by the number of linked issue texts verified available before the earlier PR, then by equal current base SHA, issue lead time, and a stable pair hash. Seventeen selected pairs share the same current base SHA. The other 13 share the same target branch name but have different current base OIDs.

The 105 checked pairs had 210 issue records. GitHub reported the same issue creation timestamps and current title/body hashes as AIDev for all 210. Sixteen pairs had one issue with a complete recorded edit history showing that its current wording existed before the first PR. For the other 89 pairs, neither issue met that check. GitHub's `includesCreatedEdit` and `userContentEdits` fields expose creation-edit and edit-time information; the selection does not treat an incomplete history or a current snapshot alone as proof of historical wording. See the [GitHub issue schema](https://docs.github.com/en/graphql/reference/issues#issue), the [UserContentEdit schema](https://docs.github.com/en/graphql/reference/users#usercontentedit), and the recorded [issue history](../../data/private/research/independent-aidev-pilot/run-2026-11-30/issue-history.json).

## Limits and next evidence

The overlapping PR windows are a retrospective activity proxy. They do not establish that two agents were coding at the same time. A body link recorded by AIDev does not show when the link was added. Current issue text and PR descriptions do not establish what instructions the agents received.

GitHub's GraphQL `headRefOid` and `baseRefOid` identify the refs returned for the PR at query time. They do not recover an earlier PR head or an original run output. The [AIDev v5 source notes](../pilot/execution-notes.md) also record that `pr_commits` has no commit timestamps and that `pr_timeline` can contain commit events with null timestamps. These candidates therefore have current PR heads, not exact contemporaneous heads.

To make a strict pair usable, the source would need a timestamped record of each original task instruction and issue association, a dispatch or run record that bounds each start, a common checkout SHA captured before both starts, and a completion record with each first-run output head SHA. The two heads would need to descend from that common SHA. Current PR refs, issue creation times, and commit author dates do not supply those facts. The existing [pilot protocol](../pilot/protocol.md) defines the project's evidence gate.

## Access and reproducibility

The first batched GraphQL read failed because GitHub could not resolve `owasp-blt/blt`. One fallback used `gh api repos` to resolve repository names and queried the remaining PR metadata in batches of 30. That recovered 119 repositories; `owasp-blt/blt` remained unavailable and is not in the frozen slate. The [access error](../../data/private/research/independent-aidev-pilot/run-2026-11-30/github-read-error.json), [PR metadata](../../data/private/research/independent-aidev-pilot/run-2026-11-30/pr-metadata.json), and [AIDev agent metadata check after selection](../../data/private/research/independent-aidev-pilot/run-2026-11-30/agent-validation.json) retain the evidence.

Reproduction uses the scripts and run records under [the private run directory](../../data/private/research/independent-aidev-pilot/run-2026-11-30/). The source metadata was checked with `hf datasets info hao-li/AIDev --revision b8dc67df93e7c11f6f20c84129db7232eb1ec253 --expand sha,siblings,cardData --format json`. DuckDB used one thread and a 768 MB memory cap for the local metadata query, with a ten-minute timeout. The issue-history queries used GitHub CLI in bounded batches. The scripts did not read conflict labels or changed paths, fetch repository objects, replay merges, or change external state. The run's [decision log](../../data/private/research/independent-aidev-pilot/run-2026-11-30/decisions.tsv) records the source pin, recovery, corrected ranking expression, and freeze decision.
