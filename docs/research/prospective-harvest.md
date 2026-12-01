# Local prospective-pair harvest

This small recorder freezes one pair before dispatch, captures each completed output as a worktree head or private patch, then runs an isolated Git merge after both outputs exist. It does not launch agents, fetch repositories, run project code, or write into source worktrees during replay. The recorder supports private collection and feasibility checks; it does not define a full evaluation protocol.

## Use a private event ledger

The JSONL ledger is append-only and must live outside the source repository. Its `freeze` row stores the exact task briefs, hashes, planning cutoff, pinned base commit and tree, and the agent choices. Before launch, `record-start` captures each assigned worktree at that exact clean commit and tree, including a check for ignored files. Each `record-head` command adds one immutable completed-head row with its commit, tree, source path, completion time, and a hash of the completion evidence file. `replay` requires both start and head rows, rechecks their provenance and worktree cleanliness, then replays the heads twice in temporary repositories that read the recorded object stores as alternates.

The ledger contains task text, choices, and local paths. Keep the ledger, input files, and completion evidence outside the repository under a user-owned directory with mode `0700`; the ledger and lock file must have mode `0600`. The tool refuses a group- or world-readable ledger directory or file. Its stdout prints IDs and hashes, not task text or paths. Keep each source worktree and the completion evidence available until replay finishes.

## Patch-only capture

Use patch-only capture when both agents read one frozen checkout and return separate patch files. The `prepare-patch-slots` command records both output paths in one event before dispatch. Each path must be absent at setup, outside the source repository, and inside a private directory with mode `0700`. Pass each agent only its brief, the pinned source revision, and its own output path. Keep the patch files and completion records private.

After each task finishes, run `capture-patch` once with its task ID, completion time, completion-evidence file, and `--confirm-first-output`. Use owner-only files under private directories. The command copies the patch bytes to a content-addressed file beside the ledger under `<ledger>.patches/`, with mode `0600`, and appends the patch hash, byte count, path, completion-evidence hash, and timestamp. It records an unavailable or empty patch as its own capture status. A later capture cannot replace the first row. Replay uses the captured patch copy, but it rechecks the completion-evidence file, so keep that file available. The timestamp and operator attestation do not prove first-completion semantics by themselves; keep the dispatch and completion records that support them.

`replay-patches` verifies that the frozen source still has the captured clean HEAD, tree, object store, and Git version. It creates a temporary Git repository that reads the frozen object store, then applies each captured patch to a separate temporary index based on the frozen commit. Patch application writes no files into the seed or another checkout. The tool creates temporary commits from the resulting trees, replays their merge twice, and records changed paths, line overlap, conflict paths, and hashes of Git output. The ledger does not contain raw patch text, and stdout does not print patch or completion-evidence contents.

`CLEAN` and `TEXT_CONFLICT` are the only patch replay labels. Unavailable, empty, invalid, and identical applyable patch bytes produce `PATCH_UNAVAILABLE`, `PATCH_EMPTY`, `PATCH_INVALID`, and `PATCH_DUPLICATE` statuses with a null label. `PATCH_INVALID` also covers a nonempty patch that applies without changing the frozen tree. Git failures, non-text conflicts, and non-repeatable results remain separate statuses.

Example commands for a pair already frozen in the ledger:

```sh
umask 077
PRIVATE="$HOME/.local/state/collisionguard/prospective"
mkdir -m 700 -p "$PRIVATE"

python3 scripts/harvest_prospective_pairs.py prepare-patch-slots \
  --ledger "$PRIVATE/events.jsonl" \
  --pair-id repository-issue-pair-001 \
  --patch-a-file "$PRIVATE/task-a.patch" \
  --patch-b-file "$PRIVATE/task-b.patch" \
  --confirm-neither-started

# Dispatch each agent only after both patch slots have been recorded.
# Capture each first completed patch and its private completion record.
python3 scripts/harvest_prospective_pairs.py capture-patch \
  --ledger "$PRIVATE/events.jsonl" \
  --pair-id repository-issue-pair-001 --task-id issue-123 \
  --completed-at 2026-12-01T18:42:00Z \
  --completion-evidence "$PRIVATE/issue-123-completion.json" \
  --confirm-first-output

python3 scripts/harvest_prospective_pairs.py capture-patch \
  --ledger "$PRIVATE/events.jsonl" \
  --pair-id repository-issue-pair-001 --task-id issue-456 \
  --completed-at 2026-12-01T18:51:00Z \
  --completion-evidence "$PRIVATE/issue-456-completion.json" \
  --confirm-first-output

python3 scripts/harvest_prospective_pairs.py replay-patches \
  --ledger "$PRIVATE/events.jsonl" \
  --pair-id repository-issue-pair-001 --timeout-seconds 60

python3 -m unittest -q tests.test_harvest_prospective_pairs
```

The freeze and patch-slot commands require `--confirm-neither-started`; worktree start and patch capture use their own confirmation flags. These are operator attestations. A timestamp and hash do not independently prove that a prompt was frozen before a run, that an output was the first completed one, or that an agent did not see its partner's task. Preserve the original dispatch/completion records and record their location in the private workflow. The operator must give each agent only its own brief and choose either separate detached worktrees or pre-recorded private patch slots.

## Labels

The primary `label` is `CLEAN` or `TEXT_CONFLICT` only after both heads pass provenance checks and two isolated merge runs produce identical results. The merge uses Git's `ort` strategy, disables user/system Git configuration and hooks, and does not commit the merge result. A Git-reported conflict with no conflict-marker region is `NON_TEXT_CONFLICT` and remains unlabelled. A failed Git command is `GIT_ERROR`. Missing or inconsistent provenance, identical outputs, or nondeterministic repeats are `UNQUALIFIED`. These states remain separate in the event ledger.

Secondary diagnostics are proxies. `file_overlap` is the intersection of paths changed from the frozen base with rename detection disabled. `code_overlap` filters that intersection by the script's source-code extension allowlist. `line_overlap` compares zero-context Git hunk ranges in base-line coordinates on shared paths; same insertion anchors count as overlap. These diagnostics do not establish a merge conflict, semantic interference, or predictor quality. The marker scan recognizes standard Git `<<<<<<<`, `=======`, and `>>>>>>>` groups in UTF-8 regular files. Binary, delete/modify, and other conflict forms stay outside the textual label unless a marker group is present. Marker-like content already in an unusual file can confuse this check.

Git version, command results, output hashes, changed paths, and repeated merge records stay in the private ledger. The script requires the replay Git version to match the version recorded at freeze, but does not mandate one specific release. For a study, pin Git across pairs and preserve the tool's SHA-256. The line-label path count, captured Git output, file-marker scan, and command timeout are bounded; an unavailable secondary line label does not convert a qualified merge label.

## Candidate plans

1. **Recorder fixture check.** The focused tests exercise capture and replay against temporary repositories. This checks recorder behavior only; it is not a new sample or evidence for a metric.

2. **Prospective ordinary-task pilot.** Select a public repository and ordinary tasks using a written, outcome-blind sampling rule. Freeze the candidate frame, exact task IDs, and briefs before dispatch. Do not choose tasks based on expected path overlap or replay outcomes. Pin one base, record both starts before dispatch, capture each first completed output, and replay only after both outputs exist. Keep briefs, choices, dispatch records, and completion evidence in private directories outside the source repository. Treat the first pair as a feasibility check, not accuracy evidence.

## CLI example

Prepare the brief, choices, and completion evidence files inside a private inputs directory. Replace the example IDs, full base SHA, timestamps, and paths. Create two separate detached linked worktrees from the frozen repository before the start captures; create or assign them only through the authorized workflow for the later pilot.

```sh
umask 077
mkdir -m 700 -p "$HOME/.local/state/collisionguard/prospective"
BASE_COMMIT="$(git -C /path/to/repository rev-parse HEAD)"
PLANNING_CUTOFF="$(date -u +'%Y-%m-%dT%H:%M:%SZ')"

python3 scripts/harvest_prospective_pairs.py freeze \
  --ledger "$HOME/.local/state/collisionguard/prospective/events.jsonl" \
  --repo /path/to/repository \
  --pair-id repository-issue-pair-001 \
  --base-commit "$BASE_COMMIT" \
  --planning-cutoff "$PLANNING_CUTOFF" \
  --task-a-id issue-123 \
  --brief-a-file "$HOME/.local/state/collisionguard/prospective/issue-123.md" \
  --task-b-id issue-456 \
  --brief-b-file "$HOME/.local/state/collisionguard/prospective/issue-456.md" \
  --choices-file "$HOME/.local/state/collisionguard/prospective/choices.json" \
  --confirm-neither-started

# Run both start captures before either agent launches.
python3 scripts/harvest_prospective_pairs.py record-start \
  --ledger "$HOME/.local/state/collisionguard/prospective/events.jsonl" \
  --pair-id repository-issue-pair-001 --task-id issue-123 \
  --worktree /path/to/task-a-worktree --confirm-agent-not-started

python3 scripts/harvest_prospective_pairs.py record-start \
  --ledger "$HOME/.local/state/collisionguard/prospective/events.jsonl" \
  --pair-id repository-issue-pair-001 --task-id issue-456 \
  --worktree /path/to/task-b-worktree --confirm-agent-not-started

# Dispatch each agent only after both start captures are recorded.
python3 scripts/harvest_prospective_pairs.py record-head \
  --ledger "$HOME/.local/state/collisionguard/prospective/events.jsonl" \
  --pair-id repository-issue-pair-001 --task-id issue-123 \
  --worktree /path/to/task-a-worktree \
  --completed-at 2026-12-01T18:42:00Z \
  --completion-evidence "$HOME/.local/state/collisionguard/prospective/issue-123-completion.json"

python3 scripts/harvest_prospective_pairs.py record-head \
  --ledger "$HOME/.local/state/collisionguard/prospective/events.jsonl" \
  --pair-id repository-issue-pair-001 --task-id issue-456 \
  --worktree /path/to/task-b-worktree \
  --completed-at 2026-12-01T18:51:00Z \
  --completion-evidence "$HOME/.local/state/collisionguard/prospective/issue-456-completion.json"

python3 scripts/harvest_prospective_pairs.py replay \
  --ledger "$HOME/.local/state/collisionguard/prospective/events.jsonl" \
  --pair-id repository-issue-pair-001 --timeout-seconds 60
```

Repeated identical freeze, head, and replay operations reuse their existing records. A changed frozen plan or head is rejected; a different replay result is retained and makes the pair unqualified. The tool never rewrites earlier ledger rows.

## Limits

This local path proves object ancestry and repeatable replay from the recorded heads. It cannot prove task readiness, historical wording, agent isolation, or first-completion semantics without trustworthy dispatch records. It expects commits reachable in the supplied worktrees, clean completed worktrees, one non-merge output history per task, one shared base, and no changes to those worktrees before replay. It records a Git conflict as textual only when conflict-marker groups appear in at least one conflict path; marker-like text already present in unusual source files can still confuse that heuristic. Path, code, and line overlap are diagnostics, not labels for the primary prediction target.
