# ASU Sol scale-up plan

Research date: 29 November 2026. This plan uses the current cohort for a larger feature study, then collects new task records for a true pre-dispatch benchmark. It does not predict an accuracy gain.

## Stage 1: enrich the existing matched cohort

Run the full 652-pair, 598-repository cohort. The prepared full-history run is designed to collect eight anchored history measures and evaluate them against the fixed v0.2 model. Extend that run with one task-to-code retrieval family. At each pair's earlier-PR-created cut, index source symbols and file text from the pinned tree. For each task, rank candidate files and symbols from its text, then record pair-level overlap, shared package, and whether retrieved symbols are connected in the import graph. Exclude changed paths, conflict paths, labels, and any history after the cut. Keep the eight repository-history measures as a separate add-on family.

Compare three models on identical complete cases and the existing repository-grouped folds: baseline, baseline plus history, and baseline plus source retrieval. Freeze retrieval settings before scoring. Report average precision, paired repository-bootstrap changes and intervals, ROC AUC, and precision and recall at the top 10 and 20 percent. Report coverage and extraction failures. The current cohort has 144 conflicts among 652 scorable pairs, but several repositories contribute multiple pairs, so keep all pairs from a repository in one fold.

This is a retrospective feature study, not a pre-dispatch accuracy test. The cohort uses PR titles written after coding began; linked issue text is the closest available proxy, and issue bodies may have changed. The strict issue subset has only 28 conflicts among 182 pairs. Preserve it as a sensitivity analysis. Stage 2 must capture the actual prompt before either task starts.

Use 32 deterministic shards assigned by repository hash. Keep every pair from a repository in one shard. Store the source commit, tree hash, cut time, parser and retrieval versions, feature output, and status per repository. Write each shard to a temporary file, validate its checksum and row IDs, then rename it atomically. Resume only a shard whose manifest and configuration hashes match; retry failed repositories without replacing successful rows. Merge shards only when all expected pair IDs appear once. Keep source archives, checkpoints, and per-repository rows in private scratch; publish aggregate metrics and attrition counts.

### GitHub downloads and off-cluster staging

Yes, downloads can be prepared off-cluster in principle, but the current Sol script does not support that path. It checks `gh` authentication and GitHub egress, then clones repositories. For symbol extraction, stage an archive of each exact anchor tree. For the full history family, stage a bundle or mirror with the complete commit graph reachable from each anchor, including its earliest commit. A shallow archive cannot reproduce total-commit and repository-age features. Include a manifest of repository, commit SHA, tree SHA, byte count, and SHA-256 for every package; verify it on Sol before use. The compute job would need a local-bundle input path in place of its current `gh` checks and clone calls. The local records do not establish which ASU transfer route or storage location is approved, so confirm that route and quota before staging.

### Offline source retrieval extractor

[`scripts/source_snapshot_experiment.py`](../../scripts/source_snapshot_experiment.py) runs retrieval over local source snapshots and does not clone, fetch, or read labels or conflict paths. It verifies the cached private cohort table with the same canonical table digest as `build_natural_cohort.py`. Task text comes from each side's cached linked issue title and body. A pair without both issue titles gets `missing_issue_text`. This is a retrospective proxy; it does not establish that the issue text was unchanged before coding.

The staging manifest uses schema `source-snapshot-stage-v1`. Build its pair list from the 652 IDs in `data/natural-cohort-2026-11/file-predictor.json`, then join those IDs to the private table. Each row has `instance_id`, `repo`, `task_a_id` (`pr:<pr_a>`), `task_b_id` (`pr:<pr_b>`), and `stage_status`. Set `stage_status` to `ready`, `no_anchor`, `snapshot_missing`, or `staging_error`. Ready rows also need full `anchor_commit` and `tree_oid`, `snapshot_kind` (`tar` or `directory`), `snapshot_path`, and `snapshot_sha256`. A row for an unavailable anchor stays in the manifest with `stage_status: no_anchor`, so shard coverage includes failures. Use one row per pair, even when multiple pairs share the same repo and anchor. Paths may repeat when snapshots are identical. The staging host records the first-parent anchor at the earlier PR creation time, then records the anchor commit and its tree OID from that local repository. For a tar snapshot, create the archive from that exact commit and hash the finished archive with SHA-256. For a directory snapshot, get the digest with `python3 scripts/source_snapshot_experiment.py --hash-directory PATH`; it hashes sorted relative paths and file bytes while excluding `.git`, `.hg`, `.svn`, `node_modules`, virtual environments, `dist`, `build`, and `coverage`. The consumer verifies the artifact digest. The manifest's anchor and tree fields record staging provenance; a tar archive alone cannot prove which Git commit produced it.

The extractor reads a checked tar without unpacking it, rejects traversal paths, links, special files and duplicate names, and accepts only UTF-8 source files from a fixed extension list. It caps archives at 2 GiB, snapshots at 100,000 files and 256 MiB expanded data, and individual files at 512 KiB. Python names use AST when parsing succeeds; other files use lexical declaration matching. File, path and symbol token overlap gives a fixed ranked score. Output contains no issue text or labels. Keep it under a private directory; it does contain repository IDs and candidate paths. Writes are atomic and mode 0600. A shard resumes successful rows only when both the manifest and configuration hashes match; failed rows are retried.

The prepared `file-predictor.json` supplies the 652 evaluated pair IDs; `table.json` supplies repo names, PR IDs, issue text and the earlier PR creation time. It does not supply pinned anchor commits or source snapshots. The current local natural-cohort artifacts include no staged anchor archives or directories, so a real cohort run must wait for off-cluster staging. The committed tests use a tiny temporary source fixture and do not count as cohort evidence.

After staging, run one shard offline on Sol:

```sh
python3 scripts/source_snapshot_experiment.py \
  --manifest /scratch/private/source-stage/manifest.json \
  --table data/private/research/natural-cohort-2026-11/table.json \
  --output-dir /scratch/private/source-retrieval \
  --shard-index 0 --shard-count 32
```

Shard assignment is `SHA256(repo)[0:8] mod 32`, so all pairs for a repository remain together. The Slurm wrapper and comparative evaluator are described next; a real run still needs the staged snapshots and a Sol smoke pass.

### Source retrieval comparison run

The extractor keeps linked issue text by default. Add `--text-variant pr_title` to rank from PR titles only. That variant is retrospective because PR titles are written after coding starts. The variant is part of the shard configuration and payload, so do not resume or merge variants in one output directory. Run the issue variant as the linked-issue sensitivity analysis and the PR-title variant as the retrospective comparison. The v0.2 base features stay on PR titles as fixed; only the source retrieval query follows the selected variant. Both variants reuse one staged manifest and the same snapshots.

```sh
# one shard, local smoke
.venv/bin/python scripts/source_snapshot_experiment.py \
  --manifest /scratch/private/source-stage/manifest.json \
  --table data/private/research/natural-cohort-2026-11/table.json \
  --output-dir /scratch/private/source-retrieval-issue \
  --shard-index 0 --shard-count 32 --text-variant issue

# 32 shards, at most 8 at once
mkdir -p slurm/logs
CG_SOURCE_MANIFEST=/scratch/private/source-stage/manifest.json \
CG_SOURCE_OUTPUT=/scratch/private/source-retrieval-issue \
CG_TEXT_VARIANT=issue \
sbatch slurm/source-snapshot-array.sbatch

# PR-title retrospective variant, separate output directory
CG_SOURCE_MANIFEST=/scratch/private/source-stage/manifest.json \
CG_SOURCE_OUTPUT=/scratch/private/source-retrieval-pr-title \
CG_TEXT_VARIANT=pr_title \
sbatch slurm/source-snapshot-array.sbatch

# aggregate after every array task finishes
.venv/bin/python scripts/evaluate_source_snapshot_experiment.py \
  --shards /scratch/private/source-retrieval-issue \
  --text-variant issue --shard-count 32 \
  --out data/natural-cohort-2026-11/source-snapshot-experiment-issue.json

# PR-title aggregate, marked retrospective in the output
.venv/bin/python scripts/evaluate_source_snapshot_experiment.py \
  --shards /scratch/private/source-retrieval-pr-title \
  --text-variant pr_title --shard-count 32 \
  --out data/natural-cohort-2026-11/source-snapshot-experiment-pr-title.json
```

The array has 32 tasks with 8 running by default (`#SBATCH --array=0-31%8`); `sbatch --array=0-31%4` lowers concurrency. Each task has a 4-hour Slurm limit and a 3.5-hour `timeout`. Rerunning a task reuses the last complete shard file when the manifest, table, shard, and variant config hashes match; a task killed before its atomic write starts over. The evaluator rejects a missing or extra shard, a config or payload digest mismatch, a row outside its repository shard, a duplicate pair ID, or a row set that does not equal the 652 product IDs.

The evaluator fits fixed v0.2 and v0.2 plus five source-overlap measures and a shared-candidate indicator on the same complete-case rows and canonical repository-grouped folds. It writes aggregate metrics, attrition, fold sizes, and checksums only. Shard files contain pair IDs and candidate paths, so keep them private. Add `--history /scratch/$USER/cg-history-full/<run-id>/history-full.json` for an aligned history comparator on rows where both families are complete. That comparator does not replace the source comparison.

Missing for a full run: the staged manifest and the 652 pinned snapshots. This tree has the private table and product rows but no staged anchors. The local fixture test uses a temporary snapshot and does not count as cohort evidence. No Sol run has been made.

Test command: `.venv/bin/python -m unittest tests.test_source_snapshot_experiment tests.test_evaluate_source_snapshot_experiment -v` (one worker). Local result: 16 tests pass; this is a fixture smoke, not cohort evidence.

## Stage 2: collect a held-out benchmark with real prompts

The current natural cohort has merge labels and PR or issue text, but no verified paired record with both original coding prompts and checkout provenance. The reusable ParallACT material is a small conditional controlled source with unresolved coverage and reuse checks. Existing controlled pilots also cannot estimate conflict prevalence: the five-pair fresh pilot was designed so both tasks touched the same module and test file, and all five conflicted.

Collect a 50 to 100 pair operational pilot across distinct repositories. Before either task starts, freeze and hash both prompts and the shared starting commit and tree. Record dispatch time and agent settings at launch; retain each isolated output and final patch; compute the label with the fixed merge replay after both tasks finish. Sample ordinary concurrent tasks; do not write prompts to force shared files or synthetic conflicts. Use the pilot to measure qualification rate `q` and conflict prevalence `p`, then set the production collection cap and schedule.

For a model comparison, target at least 100 conflicts in a repository-held-out test set, with one pair per repository where possible. With a 30 percent test split, plan for `100 / (0.30 × p × q)` pair attempts. At the existing cohort's 22 percent prevalence and perfect qualification, that is about 1,500 attempts; at 80 percent qualification it is about 1,900. These are planning counts, not a power calculation. Recompute them from the pilot and a predeclared minimum effect size. If the required collection is infeasible, report the smaller study as exploratory rather than using purposive overlap to fill the conflict count.

More Sol CPUs can speed repository downloads, indexing, replay, and repeated evaluation. They cannot recover missing original prompts, create independent repositories, or supply enough naturally occurring conflicts. Stage 2 therefore needs prospective task collection and artifact retention, not a larger compute request alone.

## One large Sol job

After a 25-repository retrieval timing pilot and the existing history preflight pass, run one CPU job on the documented public queue: 8 hours, 16 cores, 64 GiB RAM, 8 repository workers, and at least 60 GiB scratch. The job should process all 32 shards, build anchor-time symbol indexes, reuse the anchored-history collector, and run the three fixed evaluations with one forest worker. Use a finite per-repository timeout and retain resumable, manifest-keyed checkpoints. If off-cluster staging is approved, read verified local bundles and archives without GitHub egress. The present Slurm script requests this resource shape for history collection, but has only been syntax-checked and preflight-tested locally, not run on Sol.

## Evidence

- Full cohort and limitations: [natural-cohort results](../pilot/natural-cohort-results.md:3-21, 74-88); [analysis summary](../../data/natural-cohort-2026-11/analysis.json:9-16).
- History experiment and 25-pair pilot: [history experiment](history-experiment.md:3-9, 27-47, 51-66, 112-129); [history feasibility record](../../data/natural-cohort-2026-11/history-feasibility.json:3-21, 62-107).
- Missing original prompts and source conditions: [data-source search](data-source-search.md:72-86); [source audit](data-source-audit.md:7-13, 32-37).
- Constructed pilot caveat: [fresh-cohort results](../pilot/fresh-cohort-results.md:7-17, 45-47).
