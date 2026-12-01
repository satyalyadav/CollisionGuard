# SWE-rebench external pair replay pilot

Research note, 30 November 2026. Status: bounded replay pilot and feasibility result. I did not train a model or evaluate a predictor. The selection was frozen before any merge label was read. Counts come from the pinned parquet files and the retained private run.

## Result

Twenty pairs were frozen, ten with a shared changed path and ten without. They cover twenty repositories. Nineteen pairs replayed against a verified base tree: nineteen clean merges and zero conflicts. One pair has no label because its base tree contains a submodule gitlink, and the pilot did not fetch or run submodule content. No pair was replaced after the failure.

A second independent replay reproduced all twenty statuses, labels, base trees, patch trees and merge output hashes. The first replay took 84.3 seconds and the verification replay took 46.4 seconds. Retained source archives total 8,084,783 bytes and retained patch files total 143,319 bytes.

The sample produced no conflict. It therefore does not exercise conflict labels on real pairs, and it does not estimate a conflict rate. The conflict classifier is covered by fixtures only. This is the main feasibility warning for the full 998-pair pool.

## Data and pool

The task catalog is `nebius/SWE-rebench` at revision `89cdfbab4ab1bd8f5a658bb212d1b63624f4f881`. The two test parquet files were downloaded with `hf download` at that revision, one worker, into a local cache. Their hashes match the Hugging Face download metadata.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `data/test-00000-of-00002.parquet` | 101,556,119 | `39d4791f12cf5ee2a2e56d47eeef559642a800534ff053e1ae3acab0a0c87067` |
| `data/test-00001-of-00002.parquet` | 109,723,276 | `c50af8bffbfe70fc3a89b2e47825f299bc04c1058318fe2263b7e4857f8193d7` |

The retained catalog metadata and the parquet rows agree on all 21,336 instance IDs, repositories and base commits. Grouping distinct tasks by exact repository and exact base commit reproduces the earlier counts.

| Pool fact | Count |
| --- | ---: |
| Catalog rows | 21,336 |
| Same-base groups | 799 |
| Unordered pairs | 999 |
| Repositories | 321 |
| Tasks in pairs | 1,691 |
| Pairs with a shared changed path | 756 |
| Pairs with exactly one shared path | 265 |
| Pairs with two or more shared paths | 491 |
| Path-disjoint pairs | 243 |

The natural cohort has 616 repositories. Exact repository-key matching, case-folded for comparison, found one overlap, `skypilot-org/skypilot`. Excluding it leaves 998 pairs in 320 repositories: 755 path-overlap pairs and 243 path-disjoint pairs. Twelve pairs lack a `license_name` on at least one side and remain flagged.

The selection pool was restricted to the 181 repositories that contribute exactly one pair. The pilot drew 20 of them. This keeps every multi-pair repository, and every pair that shares a task with another pair, inside the locked validation remainder. It is a selection rule, not a label rule.

## Selection

The seed is `20261130`. Every pair has a SHA-256 over the seed, the case-folded repository, the base commit and the two sorted instance IDs. Within each path stratum, candidates were sorted by that hash. The first ten that passed the license, singleton and preflight checks formed each set. A repository could appear only once.

Before the selection was written, `gh api` checked the repository size and resolved the base commit. Repositories above 250,000 KB were skipped at this preflight. One candidate, 426,911 KB, was skipped for size. This happened before freezing, so it is not a post-freeze replacement. The frozen selection is immutable. A second `select` call returned the same file and the same hash.

| Selection fact | Count |
| --- | ---: |
| Frozen pairs | 20 |
| Path-overlap pairs | 10 |
| Path-disjoint pairs | 10 |
| Repositories | 20 |
| Shared-path counts in the selected set | 0: 10, 1: 4, 2: 2, 3: 2, 5: 1, 10: 1 |
| Pairs held out only because their repository is in the pilot | 0 |
| Locked validation pairs | 978 |
| Locked validation repositories | 300 |
| Locked validation path-overlap pairs | 745 |
| Locked validation path-disjoint pairs | 233 |

The selection file is `data/private/research/swe-rebench-external-pairs/selection.json`. Its canonical SHA-256 is `4c325c6189a17098b49491ebdc0798ea9d803a251fd2c966c6549bbb81aec232`. The pool hash is `7d6515041940bc6f945ad2f93397f0947013f71704ff80b29598a99e0c93c303`.

## Replay method

The example recipe in the [next-model evidence note](next-model-evidence.md) used `git clone` and `git fetch` against GitHub. That route was not used. All GitHub reads go through `gh api`, and the temporary Git repository has no remote.

For each selected pair the replay does this:

1. Read the exact base commit with `gh api repos/<repo>/git/commits/<base>` and compare its tree with the tree recorded during selection.
2. Download `gh api repos/<repo>/tarball/<base>` with a 128 MiB cap.
3. Rebuild the commit tree from archive bytes in a disposable local Git object store. The rebuild uses `git hash-object -w --stdin-paths`, `git update-index -z --index-info` and `git write-tree`. It checks the tree against the GitHub commit tree.
4. If the archive differs because of an export substitution or a missing blob, read the expected tree with `gh api repos/<repo>/git/trees/<tree>?recursive=1` and fetch at most 32 raw blobs with `gh api` and the raw media type. Rebuild and check again.
5. For each code patch independently, reset the index to the verified tree and run `git apply --cached --check --binary`, then `git apply --cached --binary`. Test patches are not applied. No working tree is checked out.
6. Create one commit per patch with `git commit-tree` and run `git merge-tree --write-tree` twice. Two identical exit 0 results with a tree line are `clean`. Two identical exit 1 results with a tree line are `conflict`. A patch that does not apply is `patch_not_applicable`. A repeated result that differs is `unrepeatable`. Any other exit is unavailable. A tree mismatch is a provenance error.
7. Keep the base tree, patch hashes, applied tree hashes, merge output hashes, exit codes and repeat flag in the private result.

The pilot appends one line feed when a patch lacks a final newline, and only when the raw patch first fails its check. It records both hashes and a flag. No patch needed this normalization in the pilot.

The replay does not install, build, import or run fetched repository code. Hooks are disabled, the Git config is local to the disposable repository, and the archive is never checked out. Submodule content is not fetched. A base tree with a gitlink is rejected as a provenance error, which is what happened to one pair.

The caps are 250,000 KB for the GitHub repository size preflight, 128 MiB for a source archive, 64 MiB for one member, 512 MiB for decoded archive bytes, 60,000 tree entries and 32 repaired files. The run used one worker, a private lock, a checkpoint after every pair, a 3,000 second soft deadline inside a 3,300 second `timeout -k` wrapper, and a job log with owner, PID, start, deadline and safe stop. Free memory and free swap were checked before the run. No validator was running.

## Results

| Replay fact | Count |
| --- | ---: |
| Selected pairs | 20 |
| Pairs with a completed label | 19 |
| Clean | 19 |
| Conflict | 0 |
| Provenance errors | 1 |
| Patch application errors | 0 |
| Unrepeatable merges | 0 |
| Pairs with two identical merge outputs | 19 |
| Pairs with a verified base tree | 19 |
| Repaired archive files | 0 |
| Patches applied | 38 |
| Patches needing a final newline | 0 |
| Retained archive files | 20 |
| Retained patch files | 38 |
| Archive bytes | 8,084,783 |
| Patch bytes | 143,319 |
| First replay runtime | 84.348 seconds |
| Verification replay runtime | 46.44 seconds |
| Exact matches on the verification replay | 20 of 20 |

By stratum, the ten path-overlap pairs gave ten clean labels. The ten path-disjoint pairs gave nine clean labels and one provenance error.

The provenance error is one base tree with a gitlink entry. The archive omits submodule content, so the rebuilt tree cannot equal the commit tree. Fetching the submodule would not be needed to compare tree entries, but it would add a second source and a new execution risk. The pilot chose to leave the pair unlabeled instead of changing the standard after seeing the failure.

The verification replay reused the retained archive bytes and re-ran patch application and merge for every pair. All twenty statuses, labels, base trees, applied trees and merge output hashes matched. The comparison record is `data/private/research/swe-rebench-external-pairs/reproducibility.json`, SHA-256 `67dc111b21c3cce69ce020346693a94ab96b9474eab15d95e28f6cff286715d9`.

## Feasibility

The replay machinery is cheap at this scale. Twenty pairs took 84 seconds with a cold archive cache and 46 seconds with copied archives. The source archives were 8.1 MB because the pilot used small singleton repositories. The full pool contains large multi-pair repositories and 300 validation repositories. Its download volume and wall time were not measured, so the pilot does not support a full-run estimate.

The zero-conflict result is the central warning. Nineteen labeled same-base pull-request pairs all merged cleanly. The earlier note already warned that reviewed pull requests are usually made compatible before merge. This pilot is consistent with that warning but cannot estimate prevalence because the sample is small and was not drawn to estimate it. If the full 998-pair run is meant to supply textual-conflict positives, it needs a power check before the labels are read. A larger pilot drawn from the locked remainder would use validation labels and is therefore not allowed by this plan.

The submodule case needs a policy before a full run. The choices are to keep rejecting gitlink trees as unavailable, to rebuild gitlink entries from the GitHub tree API without fetching submodule content, or to treat repositories with submodules as out of scope. The first choice is what this pilot did. The second is technically possible but changes the evidence standard. The third is the simplest if the study only needs ordinary Python files.

The twelve license-incomplete pairs stay in the validation manifest but are marked. Do not redistribute their patch text. The pilot selected only pairs with a license on both sides.

The pool is not a concurrency cohort. A shared base commit does not prove the two tasks were dispatched at the same time. The issue statement is not an agent prompt, and the patches come from pull requests, not agent runs. The labels describe whether two released patch states merge relative to a declared tree.

## Locked validation remainder

The 978 remaining pairs are listed by ID in the private selection file. They have no labels. The pilot read no validation outcome. The following rules should hold when the remainder is used:

- Use the frozen selection file and its SHA-256. Do not recompute the split after seeing labels.
- Keep every pair from one repository, one base commit or one shared task in one split.
- Do not use the twenty pilot labels to tune a model or to choose features. They exist to check replay correctness.
- Report the 12 license-incomplete pairs and the submodule exclusions in the denominator.
- Run one worker at a time and keep a checkpoint and a job log.

The pilot does not establish that the 998-pair pool supports a conflict-prediction comparison. It establishes that the replay path works on 19 real pairs, that the selection is reproducible, and that one source-tree feature, a gitlink, needs an explicit policy.

## Reproducibility

Public aggregate files are in `data/swe-rebench-external-pairs/`: `selection-summary.json` and `summary.json`. Both contain counts and hashes only. The public summary contains no task text, patch text or per-pair labels.

Private run artifacts are in `data/private/research/swe-rebench-external-pairs/`:

- `pool.json` and `pool.sha256`: all 998 non-excluded pairs, task hashes and path counts.
- `selection.json`: the frozen pilot and the 978 locked validation pair IDs.
- `replay/`: one hashed result per selected pair.
- `archives/` and `patches/`: retained source archives and patch files.
- `replay-checkpoint.json`, `job.json` and `jobs.jsonl`: progress, owner, deadline and safe-stop record.
- `reproducibility.json`: the second-replay comparison.

The public summary at the time of writing has SHA-256 `97b6a8958c9de63c98f198aaf7e6a2011f5a2f7f34ad54037cdf1cc83254ecbd`. The selection summary has SHA-256 `d8d647f6b6ea51e5471396125c5dbe83dd7c64e81e0b5151985bb270674afc23`.

The commands used were:

```sh
hf download nebius/SWE-rebench --repo-type dataset \
  --revision 89cdfbab4ab1bd8f5a658bb212d1b63624f4f881 \
  --include 'data/test-*' --local-dir /tmp/opencode/cg-swe-rebench --max-workers 1

timeout -k 10s 900s uv run --no-project --with pyarrow==21.0.0 \
  python scripts/harvest_swe_rebench_pairs.py build-pool

timeout -k 10s 900s uv run --no-project --with pyarrow==21.0.0 \
  python scripts/harvest_swe_rebench_pairs.py select

timeout -k 10s 3300s uv run --no-project --with pyarrow==21.0.0 \
  python scripts/harvest_swe_rebench_pairs.py replay --deadline-seconds 3000

timeout -k 10s 1800s uv run --no-project --with pyarrow==21.0.0 \
  python scripts/harvest_swe_rebench_pairs.py verify --deadline-seconds 1500
```

The focused tests run offline with the standard library test runner:

```sh
.venv/bin/python -m unittest -q tests.test_harvest_swe_rebench_pairs
```

The tests cover pair grouping, exact base matching, natural-cohort exclusion, deterministic mixed selection, preflight skips, immutable selection, public aggregate stripping, archive tree rebuild, clean and conflicting local merges, patch application failure, merge classification, second-replay comparison and the `gh api` command shape. They make no network call.

## Limits

- Twenty pairs cannot estimate a prevalence or support a model comparison.
- Nineteen labeled pairs produced no conflict, so the real replay did not exercise the conflict branch.
- The pilot used small singleton repositories. The full pool has different sizes and repository structures.
- One pair was rejected for a gitlink. The full pool's submodule rate is unmeasured.
- The 12 license-incomplete pairs remain in validation and need a release policy.
- The issue text is not the agent prompt, the patches are pull-request patches, and a shared base does not prove concurrent dispatch.
- The validation remainder is unlabeled and untuned. Its later use must keep the frozen split.
- No improvement, model gain, scheduling benefit or population base rate is claimed.
