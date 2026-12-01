# Source snapshot staging pilot

Research date: 2026-11-29 (Arizona time). The pilot used the `source-snapshot-stage-v1` contract in `scripts/source_snapshot_experiment.py` and the `history-first-parent-anchor-v1` collector.

## Selection and cutoff

The documented 25-pair history output under `/tmp/opencode` was absent. The committed 20-pair history manifest had four pairs with both issue titles. I selected eight pairs from the full 652-pair manifest using these fixed rules:

1. Both issue titles are non-empty in the private cohort table.
2. The manifest has a language and at least 12 tree files.
3. Sort by tree file count, pair ID, then repository; take the first eight.

Their tree sizes were 12, 13, 23, 26, 26, 26, 29, and 33 files. The original issue text and per-pair identifiers stay in private inputs.

I generated fresh history records with `scripts/sol_history_pilot.py`. Each record used `earliest_pr_created_retrospective_proxy`: the earlier PR creation time. The collector selected the newest first-parent commit at or before that cutoff. All eight clones and anchors succeeded. The collection took 30.677 seconds and cloned 4,910,814 bytes. It had no collection errors or missing anchors.

## Staging method and evidence

For each anchor, the stager used `gh api` to check the full commit SHA, read the corresponding tree SHA, and fetch the recursive tree. It rejected a truncated tree or a response with a different object ID. It then requested the archive for the exact commit SHA. Each archive request had a 24 MiB response cap and a 45-second timeout. Each JSON API response had an 8 MiB cap and a 20-second timeout. The pilot ran sequentially under a 600-second process-tree deadline.

The stager checks archive paths before reading files. It rejects traversal, absolute paths, duplicate members, symlinks, special files, and repositories that exceed the offline reader's 100,000-file or 256 MiB expanded-size limits. It hashes each regular member against its pinned Git blob object using 64 KiB reads. A verified file over the reader's 512 KiB per-file limit is omitted from the normalized tar, while smaller files remain available to the reader. The stager checks the complete regular member set in the input archive against the non-truncated tree. The normalized tar can omit oversized files and is not a complete repository tree. The stager does not extract the downloaded archive to disk.

The original v1 result remains in `data/natural-cohort-2026-11/source-staging-pilot.json` as historical evidence. It stopped validation at the first oversized member in three archives, so it could not establish that those archives matched their pinned trees.

The revised result is `data/natural-cohort-2026-11/source-staging-pilot-v2.json`. Seven of eight input archives matched the full regular blob set in their non-truncated trees. Their 152 regular blobs matched by Git object ID. Two oversized files, totaling 1,633,374 bytes, were verified and omitted from the reader snapshots. Those seven normalized snapshots contain 150 files and total 1,290,240 bytes. No Gitlinks occurred in the seven accepted trees.

The eighth archive contained 18 regular members where the pinned tree listed 33 regular blobs. The stager rejected it because the input archive did not contain the full regular set. The aggregate records seven `ready` rows and one `staging_error` row. The v2 aggregate reports staging coverage only. It has no offline-reader result because the reader was not rerun against the revised snapshots.

## Result

Both public aggregates contain counts, hashes, and measured resource totals. They contain no repository names, pair IDs, issue text, or candidate paths. The v2 stage manifest and normalized snapshots are private under `data/private/research/natural-cohort-2026-11/` with file mode 0600 and cache directory mode 0700. The stager labels v2 provenance with `source-staging-verify-omit-oversized-v2`. It reused the five v1 snapshots whose saved provenance proved that every regular blob fit the reader limit; it fetched and checked the other three archives again.

The v2 aggregate reports five reused snapshots, 1,290,240 normalized snapshot bytes, 2,358,693 recorded archive response-body bytes, 16.05 archive seconds, and 42.493 summed row seconds. The byte and archive-time totals use saved provenance for reused snapshots and the new requests for the other three rows. They omit GitHub metadata JSON, HTTP headers, TLS, and transport overhead. Treat the byte total as a recorded per-pair count, not total network transfer. The summed row seconds include the saved timings for reused v1 rows, so they do not represent the v2 replay's wall time. The v1 aggregate's measurements remain historical and describe its earlier retries.

## Reproduction commands

The eight-row history input was `/tmp/opencode/source-staging-history-manifest.json`. This command reproduces its selection from the full manifest and private table:

```sh
python3 - <<'PY'
import json
from pathlib import Path

manifest = json.loads(Path("data/history-full-manifest.json").read_text())
table = json.loads(Path(
    "data/private/research/natural-cohort-2026-11/table.json").read_text())
by_id = {row["instance_id"]: row for row in table["pairs"]}
eligible = []
for row in manifest:
    pair = by_id.get(row["instance_id"])
    if not pair or not all(
            isinstance(pair.get(key), str) and pair[key].strip()
            for key in ("issue_title_a", "issue_title_b")):
        continue
    if (not row.get("language") or not isinstance(row.get("tree_files"), int)
            or row["tree_files"] < 12):
        continue
    eligible.append(row)
eligible.sort(key=lambda row: (
    row["tree_files"], row["instance_id"], row["repo"]))
chosen = eligible[:8]
path = Path("/tmp/opencode/source-staging-history-manifest.json")
path.write_text(json.dumps(chosen, indent=2) + "\n")
path.chmod(0o600)
PY
```

The history output and its private clone cache were `/tmp/opencode/source-staging-history.json` and `/tmp/opencode/source-staging-history-scratch/`.

```sh
umask 077
python3 scripts/sol_history_pilot.py \
  --manifest /tmp/opencode/source-staging-history-manifest.json \
  --out /tmp/opencode/source-staging-history.json \
  --scratch /tmp/opencode/source-staging-history-scratch \
  --workers 1 --clone-timeout 45 --compare-legacy
```

The bounded run used a 600-second process-tree deadline. Its log and job record are `/tmp/opencode/source-staging-history.log` and `/tmp/opencode/source-staging-history-job.json`.

The v2 archive stage used this command. The private manifest is written atomically after each pair, keyed by the history, source-manifest, and cohort-table hashes. It reuses a prior snapshot only when its checksum and verified provenance meet the current policy.

```sh
python3 scripts/stage_source_snapshots.py \
  --history /tmp/opencode/source-staging-history.json \
  --source-manifest /tmp/opencode/source-staging-history-manifest.json \
  --table data/private/research/natural-cohort-2026-11/table.json \
  --cache-dir data/private/research/natural-cohort-2026-11/source-staging-cache \
  --manifest-out data/private/research/natural-cohort-2026-11/source-staging-pilot-v2-stage.json \
  --prior-manifest data/private/research/natural-cohort-2026-11/source-staging-pilot-stage.json \
  --public-out data/natural-cohort-2026-11/source-staging-pilot-v2.json
```

The earlier offline-reader results describe the v1 input only. They are not included in the v2 aggregate because the reader was not rerun against the partial v2 snapshots.

The offline reader command used for the earlier v1 run was:

```sh
python3 scripts/source_snapshot_experiment.py \
  --manifest data/private/research/natural-cohort-2026-11/source-staging-pilot-stage.json \
  --table data/private/research/natural-cohort-2026-11/table.json \
  --output-dir /tmp/opencode/source-staging-offline \
  --shard-index 0 --shard-count 1
```

The stager log and final job record are `/tmp/opencode/source-staging-stage.log` and `/tmp/opencode/source-staging-stage-job.json`.

The focused tests ran with `python3 -m unittest tests.test_stage_source_snapshots -v`. They cover history-record fingerprints and cutoff checks, archive normalization, path traversal and blob mismatches, bounded reads and expanded-size caps, oversized-file verification and omission, compatible cache reuse, aggregate privacy, and offline output aggregation.

## Limits

The pilot measures source retrieval and contract behavior. Its eight deterministic pairs cannot estimate cohort completeness. The two verified oversized files are absent from normalized reader inputs, so downstream results cover only the retained files. One archive failed the full-set comparison and was not staged. Gitlinks were counted only when present; submodule contents are not fetched. The checks compare GitHub's archive response with the Git tree API response. They do not independently verify GitHub's archive service implementation or stage submodule contents.
