# Prospective plan-overlap forecast

This is a research-only candidate for CollisionGuard. It combines two already-recorded, read-only planner outputs against one pinned repository commit. It does not dispatch planners or solvers, inspect outcome labels, fit a model, download data, or run repository code. The operator must finish the seal before sending either solver its instructions.

## Planner protocol

Use two isolated read-only planners. Give each the same pinned repository tree, the prompt below, and only its own task brief. Do not let either planner see the other brief or output. The prompt is the same for both tasks apart from the task ID, pinned IDs, and brief.

```text
You are a read-only repository planner. Before any coding starts, inspect only the repository tree pinned below and the one task brief included below. Predict the repository-relative file paths this task is likely to edit. For each path, name up to 12 symbols that already exist at the pinned base and that the task is likely to change. A path likely to be added should have an empty symbols list. Do not predict the other task, assess overlap, assign confidence, give reasons, or include prose. You may abstain if the brief and pinned tree do not support a useful prediction. Do not edit files, run repository scripts or tests, access network resources, or inspect other task briefs, private evidence, patches, or outcome labels.

Return exactly one compact UTF-8 JSON object with this schema and key order:
{"schema":"collisionguard-plan-v1","task_id":"TASK_ID","base_commit":"FULL_COMMIT_ID","base_tree":"FULL_TREE_ID","status":"PREDICTIONS","predictions":[{"path":"src/module.py","symbols":["Module.method"]}]}

Use status PREDICTIONS with one to 20 entries, or status ABSTAIN with an empty predictions array. Each entry must have exactly path and symbols. Use at most 12 distinct symbols per path. Names must be dotted ASCII identifiers relative to the file, such as Module.method, with no module prefix. Sort paths and symbols in ascending Unicode order. Do not add confidence, rationale, timestamps, markdown, or extra keys. The operator will validate this contract.

Task ID: TASK_ID
Pinned base commit: FULL_COMMIT_ID
Pinned base tree: FULL_TREE_ID

Task brief begins
TASK_BRIEF
Task brief ends
```

Replace the four uppercase placeholders with the exact values for that planner. The script hashes the rendered prompt it constructs from the recorded brief, task ID, and pinned IDs. Preserve the exact prompt sent to the planner in the dispatch record as well. The hashes and operator attestation do not prove which prompt the planner actually received.

The only allowed abstention is `{"schema":"collisionguard-plan-v1","task_id":"TASK_ID","base_commit":"FULL_COMMIT_ID","base_tree":"FULL_TREE_ID","status":"ABSTAIN","predictions":[]}` with the corresponding task and base IDs. Abstention remains a valid record and receives the lowest overlap tier when it has no shared paths.

Paths must be literal canonical repository-relative POSIX paths. The combiner rejects absolute paths, `.` and `..` segments, repeated slashes, backslashes, control characters, non-NFC text, duplicates, unsorted entries, extra fields, and non-compact JSON. It accepts at most 20 paths per planner and 12 symbols per path. It rejects planner outputs that name a different task or base commit.

## Frozen score

The combiner reads Git objects for the supplied full commit ID. It does not read the current checkout's file contents. It records the pinned tree ID and a hash of the raw `git ls-tree -rz` inventory. A path that exists in that tree is marked `EXISTS_AT_BASE`; a missing path stays in the plan as `PLANNED_ADDITION`.

For existing Python `.py` and `.pyi` blobs up to 2 MiB, the combiner parses the pinned blob with Python's AST and marks each named symbol `DEFINED_AT_BASE` or `NOT_FOUND_IN_BASE_AST`. It marks other languages, oversized files, parse failures, and non-regular files as unverified. This is narrow declaration evidence, not a semantic check. The combiner never follows a path from the checkout to look for a symbol.

Risk order is fixed and has no fitted weights:

1. `COMMON_EXISTING_PATH_AND_SYMBOL`: both planners name the same path and symbol, and the symbol is defined in the pinned Python tree.
2. `COMMON_FILE`: both planners name at least one path, but have no verified common path and symbol.
3. `NO_PREDICTED_OVERLAP`: they name no common path. This includes either planner abstaining.

Within a tier, more common predicted paths ranks higher. The output records the tier rank and tie-break count so an operator can rank records from multiple pairs with the same rule. Exact ties have equal risk. No confidence or calibration is implied.

The frozen baseline comparator is `exact_repository_path_substring_overlap_v1`. It records which pinned-tree path byte strings occur anywhere in each exact task brief, then counts common explicit path mentions. The sealed record contains each brief's exact bytes in base64, its SHA-256, the pinned tree inventory hash, the method ID, and the rule. This comparator is deliberately simple and may miss paraphrased paths or count a path embedded inside other text. It is an input baseline for later comparison, not an outcome evaluation.

## Seal before solver dispatch

Keep briefs and planner JSON files in a current-user-owned private directory with mode `0700`, and files with mode `0600` or stricter. Use a separate private output directory outside the source repository. The result contains the original planner output, task brief, and rendered prompt bytes in base64, their SHA-256 hashes, task ID hashes, base commit and tree IDs and hashes, planner wall times, the baseline comparison inputs, and the scored plans. It does not contain conflict labels or post-start files.

Illustrative command for one approved repository snapshot. Replace the placeholders with a full base commit, matching task IDs and briefs, and the recorded planner wall times. Keep the input and output files in private directories outside the source repository.

```sh
umask 077
PRIVATE="$HOME/.local/state/collisionguard/plan-overlap-example"
mkdir -m 700 -p "$PRIVATE"

python3 scripts/forecast_prospective_plan_overlap.py combine \
  --repo /path/to/repository \
  --base-commit FULL_BASE_COMMIT_SHA \
  --pair-id example-plan-pair-001 \
  --task-a-id example-task-a \
  --task-b-id example-task-b \
  --brief-a "$PRIVATE/task-a.md" \
  --brief-b "$PRIVATE/task-b.md" \
  --planner-a "$PRIVATE/planner-a.json" \
  --planner-b "$PRIVATE/planner-b.json" \
  --wall-time-a-seconds 12.5 \
  --wall-time-b-seconds 9.25 \
  --out "$PRIVATE/sealed-result.json" \
  --confirm-solvers-not-started
```

The command fails if the attestation is absent, task/base IDs disagree, an input is malformed, the output already exists, or the input/output paths are not private and outside the repository. It writes a complete mode-`0600` result through an atomic no-overwrite commit. Keep the result and inputs private. Give solver instructions only after the command succeeds. The attestation is an operator statement; the script cannot prove dispatch chronology or planner isolation.

The two wall-time values are operator-recorded elapsed seconds for the separate planner runs. They are not measured by the script or verified against a process log. Preserve the dispatch and completion timestamps if timing is part of a report.

## Limits and focal check

This is an uncalibrated ranking candidate, not a probability estimate or evidence of accuracy. A shared path or declaration does not establish that two edits will conflict. The rule has not been tuned against labels. A workflow smoke on one pair does not evaluate accuracy.

The script uses only the Python standard library and read-only Git queries against the pinned commit. It never invokes repository scripts, tests, model providers, or network downloads. Run the focused fixture check with:

```sh
python3 -m unittest discover -s tests -p test_forecast_prospective_plan_overlap.py -v
```

The fixtures check verified exact path-and-symbol overlap, the weaker common-file tier, abstention and no-overlap ordering, planned additions, exclusion of checkout changes after the pinned commit, malformed and oversized planner records, immutable input preservation, explicit-path baseline inputs, wall times, and refusal to overwrite a sealed result.
