# Planner reranking ablation protocol

> Historical protocol only. It was never run. No planner, LLM judge or
> external-model component is part of CollisionGuard inference. It is archived
> for provenance and must not be restarted without a new scope decision.
Research note, 1 December 2026 UTC. Status: frozen before any model call. Execution status: not started. No sample file, shortlist, model call, score file, or evaluation exists. This is one exploratory development round. It compares a lexical file-retrieval overlap score with a model reranking overlap score on the same matched development rows. It is not a conflict predictor and does not use sealed evaluation data.

## Preflight state at stop

The inputs were checked without reading labels, changed paths, conflict paths, or sealed material.

- The frozen offline development selection has 60 pairs in 60 repositories. All 60 instance IDs are in the canonical 652-pair product table.
- The hash rule at the top of this note selects 30 pairs in 30 repositories. All 30 archive snapshots exist, totaling 230,993,920 bytes. All 60 task-text hashes match the selection record.
- The ASU OpenAI-compatible endpoint answered a model-listing request, and `deepseek-v4-1-flash` is listed. The existing `VOYAGER_KEY` environment variable was present. No chat completion was sent.
- No label field, conflict path, changed path, or sealed label was read. No model task call, shortlist, fit, or evaluation was run.

The only blocker is the stop instruction. The remaining phases were not started: private sample record, lexical shortlists, 60 planner calls, score freeze, support gate, evaluation, and the v0.2 refit gate.

## Question

Does a fixed, bounded model rerank of lexical candidate paths produce a better pair-overlap signal for conflict outcomes than the lexical ranking alone? A second question asks whether one or two planner overlap features add to a v0.2 development refit in the same repository-grouped folds. Both questions are secondary to the main project. A null or infeasible result is a valid outcome.

## Fixed data

The source is the frozen 60-pair offline development selection in `data/private/research/hybrid-prototype-offline-dev/selection.json`, created on 1 December 2026 before this protocol. It contains one pair per repository, 60 repositories, verified normalized archive snapshots, and task-text hashes. It excludes the public sealed repository list, the two prior live pilots, and 22 curated or controlled repositories. All 60 instance IDs must appear in the canonical 652-pair product table. The cohort table file hash must match the selection record.

A new hash-based subset selects the planner rows:

```text
digest = SHA-256("planner-rerank-ablation/2026-12-01\n" + instance_id)
order = ascending digest, then ascending instance_id
sample = first 30 rows
```

The sample uses instance IDs only. It does not use labels, conflict paths, changed paths, scores, repository names, or any outcome. If the subset has fewer than 27 rows with both task texts and both nonempty shortlists, stop and report a coverage blocker. Do not substitute rows.

## Task text and shortlist

Task text is the linked issue title and body for each side, joined by one newline and stripped, capped at 20,000 characters. The exact text must match the hash already stored in the selection record. A missing or mismatched text is a coverage failure.

The shortlist comes from the fixed lexical ranker in `scripts/source_snapshot_experiment.py`: task tokens against file content, path terms, and declarations, with weights 0.60, 0.25, and 0.15, positive scores only, sorted by descending score then ascending path, capped at 20. The shortlist is derived only from the pinned archive snapshot and the task text. It does not read labels, changed paths, or conflict paths.

The prompt presents candidates in ascending Unicode path order, not lexical rank order, and omits lexical scores. The lexical baseline uses the top five candidates from the same ranking. The planner chooses at most five paths from the shortlist.

## Fixed prompt

The exact prompt is stored as `prompt.txt` beside the private protocol record and its SHA-256 is recorded before the first call. It is:

```text
You are reranking repository files for one coding task before any coding starts. Use only the task brief and the candidate paths below. Do not use tools, do not access the network, do not inspect another task, and do not use any outcome, patch, label, or repository content beyond the candidate paths. If the brief does not support a choice, abstain.

Choose at most 5 distinct candidate paths that the task is most likely to edit. Use paths exactly as listed. Do not invent paths.

Return exactly one compact JSON object with no markdown and no prose, in one of these forms:
{"schema":"collisionguard-planner-rerank-v1","task_id":"<<TASK_ID>>","status":"RERANK","selected":["path/to/file"]}
{"schema":"collisionguard-planner-rerank-v1","task_id":"<<TASK_ID>>","status":"ABSTAIN","selected":[]}

Task ID: <<TASK_ID>>

Task brief begins
<<TASK_BRIEF>>
Task brief ends

Candidate paths begin
<<CANDIDATES>>
Candidate paths end
```

Each call contains one task and one shortlist. It does not contain the other task, the other shortlist, any label, any changed or conflict path, any patch, any source blob, or any credential.

## Model and run

The model is one fixed ASU model, `deepseek-v4-1-flash`, called through the already-authorized local ASU OpenAI-compatible adapter. The endpoint is `https://openai.rc.asu.edu/v1/chat/completions`. The key comes from the existing `VOYAGER_KEY` environment variable. No key is written to a file, printed, or committed.

Settings are fixed: temperature 0, top_p 1, at most 320 output tokens, reasoning effort `none`, no tools, no streaming. Requests run sequentially on one local worker. The prompt runs have no tools and no network access beyond the chat completion.

Budget: 30 pairs times two tasks is 60 planned task calls. At most four additional task calls may retry transport errors, 429 responses, or 5xx responses. The hard cap is 64 task calls. The hard deadline is 1,800 seconds from the first task call. A 120-second per-call timeout applies. No model substitution, no prompt repair, and no retry after malformed model output. Malformed output is recorded as an abstention.

A strict parser accepts exactly the four keys in the schema, the requested task ID, status `RERANK` with one to five distinct paths all present in that task's shortlist, or status `ABSTAIN` with an empty array. Any other output is invalid and becomes an abstention. A transport failure or deadline expiry also becomes an abstention for scoring, with the failure recorded.

## Overlap scores

For a task set `S`, use the first five distinct paths. Abstention, invalid output, or a missing call gives the empty set.

- `overlap_at_5` is the number of common paths in the two top-five sets, from 0 to 5. This is the primary score.
- `jaccard_at_5` is the common count divided by the union size, or 0 when both sets are empty.
- `min_overlap_at_5` is the common count divided by the smaller nonempty set size, or 0 when either set is empty.

The lexical method uses the lexical top five. The planner method uses the model's selected paths, capped at five. Both scores are fixed before any label is read.

## Outcomes and evaluation

The conflict outcome is the frozen pair label in the private cohort table. Labels and conflict paths are joined only after the score file is hashed and frozen.

Report average precision, ROC AUC, prevalence, and AP minus prevalence for both methods. Report the paired repository bootstrap difference, planner minus lexical, for AP and AUC, with 2,000 resamples, seed 20261201, and no row-level resampling across repositories. Report precision, conflict capture, and the number of clean pairs delayed at the top 10 and 20 percent score bands, with tie-aware expected positives. Report within-stratum results where a stratum has both classes and at least three conflicts.

Localization is separate from the conflict outcome. On rows with nonempty observed conflict paths, report mean recall of the union of each method's top-five sets against those paths and the rate of at least one hit. This measures conflict-path localization, not complete changed-file localization, because the table stores conflict paths rather than full changed-path sets.

## Support and fit gates

The primary comparison requires at least five conflict rows and at least five clean rows in the matched planner sample. Below that, report counts, descriptive overlap, and a support failure. Do not present an AP claim.

The v0.2 development refit is eligible only when the matched sample has at least eight conflicts and every training fold contains both classes. It uses the canonical repository-grouped five-fold map, fixed v0.2 features from PR titles and repository metadata, the fixed class-balanced logistic regression with C=0.5, and the fixed 800-tree extremely randomized forest with one worker. The no-planner model and the plus-planner model use the same folds, same regularization, and same estimators. The plus model adds `overlap_at_5 / 5` and `jaccard_at_5`. If the gate fails, report the counts and mark the fit ineligible.

## Reporting and limits

The public result contains aggregate counts, metrics, intervals, latency, token usage, estimated cost, hashes, and gate outcomes only. It contains no pair IDs, repository names, task text, candidate paths, selections, predictions, labels per row, or private paths. Private artifacts stay under the ignored private research directory with mode 0600.

This is a retrospective development comparison. Issue text may have changed after the PR, the archive snapshot is normalized rather than a full Git checkout, and the sample is small and was used in an earlier lexical experiment. The result is exploratory and cannot support a product accuracy claim, a natural prevalence claim, or a sealed test.

The primary dispatch gate is also reported separately. The lexical method is local and per-pair free. The planner method uses one remote model call per task and therefore cannot satisfy a no-per-pair-API-spend gate, regardless of its speed. Its measured latency is reported so the gate comparison is explicit.
