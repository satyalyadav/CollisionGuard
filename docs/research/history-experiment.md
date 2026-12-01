# Repository-history experiment

Research date: 2026-11-29. Status: prepared, not submitted to ASU Sol. The local 25-pair run is a labelled pipeline smoke, not evidence that history improves ranking.

## Decision question

Should the project spend one 8-hour, 8-worker public-queue job and roughly 60 GiB of scratch to collect anchored pre-cut history for the full 652-pair, 598-repository cohort?

The 25-pair pilot answers whether the collector works on a small mixed set. It does not answer whether history adds ranking value. The full run first collects the complete-case history rows, then runs the fixed evaluator in the same job. Adding history to the product is a separate decision that needs that full paired result.

## What the evaluator compares

The evaluator is [scripts/evaluate_history_experiment.py](../../scripts/evaluate_history_experiment.py). It joins the collector output to the 652 product cohort rows in [file-predictor.json](../../data/natural-cohort-2026-11/file-predictor.json) and keeps only complete cases.

A row is complete when all of these hold:

- the pair ID is unique in the history file;
- the collector schema is `history-first-parent-anchor-v1`;
- the pair fingerprint recomputes from the private table;
- the product row agrees on repository, label and tree size;
- the cut equals the earlier PR creation time;
- the clone succeeded and the first-parent anchor is present;
- all eight fixed history features are finite and valid.

Duplicate IDs reject every record for that ID. Fingerprint, join, cut, schema, clone, anchor and feature failures are counted in attrition. The output contains no pair IDs, repository names, task text, paths, or per-pair scores.

Both models use the same rows and the same canonical repository-grouped five-fold map from the product training pipeline:

- no-history is the v0.2-style model: PR titles, language, tree size, same-agent flag and agent pair, with the class-balanced logistic plus 800-tree ExtraTrees ensemble.
- plus-history appends the eight numeric features below to the same feature dictionary and refits the same estimators. The forest uses one worker.

The eight history features are fixed:

| Feature | Source | Transform |
| --- | --- | --- |
| `hist_log_commits_total` | commits reachable from the anchor | `log1p` |
| `hist_log_commits_90d` | commits in the 90 days before the cut | `log1p` |
| `hist_log_authors_90d` | distinct authors in 90 days | `log1p` |
| `hist_author_entropy_90d` | author distribution entropy in 90 days | identity |
| `hist_log_paths_90d` | distinct changed paths in 90 days | `log1p` |
| `hist_top_path_share_90d` | share of path changes in the top 20 paths | identity |
| `hist_log_merge_commits_90d` | merge commits in 90 days | `log1p` |
| `hist_log_repo_age_days` | age from first commit to the cut | `log1p` |

`top_paths` is never a feature. Changed files, labels, titles, bodies, repository names and raw path strings are not history features.

The primary output is the out-of-fold average precision (AP) and the paired repository bootstrap change, plus history minus no history. The run uses 1,000 repository resamples with seed `20261129` and reports tie-aware precision and recall at the top 10 and 20 percent. AP intervals for each model are also reported. The paired interval assumes the complete-case rows represent the comparison population.

## Local evidence

The corrected collector produced 25 of 25 clones and 24 of 25 first-parent anchors. One pair had no anchor before its cut. The anchored queries found 88 excess legacy commit counts across six pairs, both for total commits and for the 90-day window. The legacy query can include commits from branches merged after the cut; the first-parent anchor excludes them. The durable aggregate is [history-feasibility.json](../../data/natural-cohort-2026-11/history-feasibility.json).

The full manifest has 652 pairs across 598 repositories. The 25-pair pilot measured a median clone of 2.059 seconds, a 90th percentile of 5.434 seconds, and a maximum of 31.146 seconds. Query time had a median of 3.592 seconds, a 90th percentile of 67.42 seconds, and a maximum of 200.358 seconds. The feasibility summary projects 558 seconds lower, 795 seconds central, 7,376 seconds upper, and 23,322 seconds at the observed maximum for eight workers. Projected storage is 0.48 GB lower, 16.7 GB central, and 26.5 GB upper. These are scenario ranges from a non-random pilot, not confidence intervals.

## Labelled smoke result

The local evaluator run used `/tmp/opencode/history-pilot-25.out.json` and wrote `/tmp/opencode/history-experiment-smoke.json`. It selected 24 complete cases from 652 product rows: 24 repositories, 11 conflicts, prevalence 0.458. Attrition was 25 history records, zero duplicates, zero fingerprint, join, cut, schema, collection or feature failures, and one missing anchor. Coverage was 3.7 percent of the product cohort.

| Model | AP | AP 95% interval | AUC | Top 10% precision / recall | Top 20% precision / recall |
| --- | --- | --- | --- | --- | --- |
| v0.2 no history | 0.809 | 0.565 to 0.978 | 0.811 | 1.000 / 0.273 | 0.800 / 0.364 |
| v0.2 plus history | 0.692 | 0.430 to 0.962 | 0.734 | 0.333 / 0.091 | 0.600 / 0.273 |

The paired AP change for plus history minus no history was -0.117, with a 95 percent repository bootstrap interval of -0.248 to +0.009 over 24 repositories. Plus history scored better in 3.6 percent of resamples.

This is a negative point estimate on a 24-row sample. It does not show that history is harmful in the full cohort, and it does not show that history is useful. The title baseline is already strong on this small, non-random sample, the interval includes zero, and the fold composition is uneven. Treat the smoke as a check that the pipeline runs end to end and that attrition is accounted for.

## Reproduce the local evidence

The exact 25-pair run used a temporary manifest at `/tmp/opencode/history-pilot-25.json`, which combined the 20 committed pilot rows with five heavy-tail repositories. The command was:

```sh
.venv/bin/python scripts/sol_history_pilot.py \
  --manifest /tmp/opencode/history-pilot-25.json \
  --out /tmp/opencode/history-pilot-25.out.json \
  --scratch /tmp/opencode/cg-history-pilot \
  --workers 2 --clone-timeout 180 --compare-legacy
```

The run log was `/tmp/opencode/history-pilot-20261129T1430Z.log`.

The committed 20-pair manifest reproduces the collection method:

```sh
.venv/bin/python scripts/sol_history_pilot.py \
  --manifest data/history-pilot-manifest.json \
  --out /tmp/opencode/history-pilot-20.out.json \
  --scratch /tmp/opencode/cg-history-pilot \
  --workers 2 --clone-timeout 180 --compare-legacy \
  --public-out /tmp/opencode/history-pilot-20.public.json \
  --full-manifest data/history-full-manifest.json
```

Run the evaluator on the recorded 25-pair output:

```sh
.venv/bin/python scripts/evaluate_history_experiment.py \
  --history /tmp/opencode/history-pilot-25.out.json \
  --out /tmp/opencode/history-experiment-smoke.json
```

Run the focused tests:

```sh
.venv/bin/python -m unittest tests.test_evaluate_history_experiment -v
```

The tests cover duplicate and mismatched records, missing anchors, cut mismatches, feature validation, aggregate-only output, and the two-model pipeline on 10 fixture pairs.

## Cluster preflight

The job script is [slurm/history-full.sbatch](../../slurm/history-full.sbatch). It keeps the existing public-queue defaults: `class_cse57268549fall2026`, `class` queue, `public` partition, 8 hours, 16 cores, 64 GiB memory. It uses eight collector workers, one forest worker per model fit, and a 900-second clone timeout. After collection, the same job runs the fixed evaluator.

Before submitting, check all of these on the machine that will run the job:

```sh
mkdir -p logs
gh auth status
gh api rate_limit
df -h "$SCRATCH"
```

`gh` must be installed and authenticated for `github.com`. The collector uses `gh repo clone` for GitHub sources, so it follows the same CLI authentication as the preflight. The compute node must reach GitHub through the campus network or VPN, or through whatever egress the allocation provides. The script runs `gh auth status` and `gh api rate_limit` before collection, so a blocked node stops early. It also checks that the manifest still has 652 pairs and 598 repositories, and that scratch has at least 60 GiB free. The 60 GiB target is above twice the 26.5 GB upper storage projection.

A local preflight fixture with a stub `gh` passed the shell path, manifest check, and free-space check. That fixture did not contact GitHub and was not a Sol test. The script itself was only syntax-checked with `bash -n`.

The script writes private files under `$SCRATCH/cg-history-full/<uid>-<manifest hash>` with `umask 077` and mode 700 directories. The checkpoint, per-pair output and clones stay there. The shared tree receives only `data/natural-cohort-2026-11/history-full.json`, the collection aggregate, and `data/natural-cohort-2026-11/history-experiment.json`, the evaluation aggregate. Neither contains repository names or per-pair rows. There is no tar archive of private rows. Resubmitting the same manifest resumes from the checkpoint. A changed manifest creates a new private root.

Do not submit this script until the decision question above is answered and the preflight passes. The local smoke does not justify a cluster run on its own.

## Offline evaluation from an uploaded archive

Use [slurm/history-evaluate-offline.sbatch](../../slurm/history-evaluate-offline.sbatch) when the collector runs on a machine with GitHub access and the evaluation runs without GitHub sign-in or network access. It takes the uploaded archive as its one argument and calls the same fixed evaluator with its defaults.

Pack both files at the archive root:

```sh
sha256sum history-full.json > SHA256SUMS
tar -czf collisionguard-history-data.tar.gz history-full.json SHA256SUMS
```

After uploading the archive, run this from the repository root:

```sh
mkdir -p logs && sbatch slurm/history-evaluate-offline.sbatch /path/to/collisionguard-history-data.tar.gz
```

The runner needs `.venv/bin/python`, the private table, the product cohort, and 2 GiB free under `$SCRATCH`. The Slurm limits are two hours, two cores and 8 GiB. The evaluator runs under a 90-minute timeout with one thread. The runner writes the aggregate to `data/natural-cohort-2026-11/history-experiment.json`, the same path as the online job, and keeps an existing result unless `CG_OFFLINE_REPLACE=1` is set. Do not run it while the online job is still writing that path; the runner cannot coordinate with that job.

The runner rejects absolute paths, `..`, links, nested directories, duplicate members, and any member other than `history-full.json` and `SHA256SUMS` at the root. It extracts only those two files into a mode 700 scratch directory, verifies the SHA256SUMS entry, checks the collector schema and record list, and removes the directory on exit. It never calls `gh`, `git`, or the network and leaves [slurm/history-full.sbatch](../../slurm/history-full.sbatch) unchanged.

A missing or unexpected member, a checksum mismatch, or a stale collector schema stops the job before evaluation with the failing name or value. Repack such an archive at its root rather than changing the runner. A synthetic 40-pair archive passed the local validation and evaluator path; its features were generated, so it is not evidence about history.

## Risks and limits

The cut is the earlier PR creation time. It is a retrospective proxy for dispatch, not the task-ready timestamp. Coding can start before the PR opens, and PR titles are outcome-adjacent. History features are measured before the cut, but the target and the comparison still come from historical co-active pairs.

History is read from the repository as it exists now. A blobless, single-branch clone at run time is not an archived snapshot at the cut. Force pushes, deleted branches, rewritten commits, or a changed default branch can remove or alter pre-cut history. The first-parent anchor excludes branches merged after the cut, which fixes the legacy overcount, but it cannot recover history that is no longer reachable.

The pilot sample is not random. It includes 20 small pilot repositories and five heavy-tail repositories chosen to test clone cost. It cannot support a claim about the full cohort. The full run will also have missing anchors and clone failures; the evaluator reports them as attrition instead of dropping them silently.

The full-run time and storage ranges are projections from measured clones and queries. Network limits, per-clone caps, scratch quota, and queue behavior can change them. The script does not estimate them again at run time.

The evaluator uses the existing product cohort and the v0.2-style feature set. It does not change the production model, the product artifact, or any labels. A positive result would still be retrospective evidence, not a causal claim about scheduling.
