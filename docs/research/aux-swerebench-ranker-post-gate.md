# Post-gate exploratory downstream overlap check

Status, 2 December 2026: this is a post-gate exploratory check, not stage 2
and not confirmatory validation. The original external gate failed. This result
cannot reverse that gate.

> **Post-audit correction (2 December 2026).** A later audit found that one of
> the nine source conflict labels (C3) does not reproduce on the current PR
> heads: the label came from July-2026 heads and both PRs were force-pushed on
> 2026-08-04. With C3 corrected to clean, the same 60 pairs have eight
> conflicts: learned AP/AUC 0.199/0.540, fixed 0.167/0.466, paired
> learned-minus-fixed AP +0.032 (-0.176 to +0.248), AUC +0.073 (-0.185 to
> +0.347). Both intervals include zero. See
> [strict-cohort-label-audit-2026-12-02.md](strict-cohort-label-audit-2026-12-02.md).

## Design

The retained 62-fit external full-tree ranker coefficients and scalers were
applied unchanged. No retraining, tuning, blend or calibration was used. The
cohort is the canonical strict prestart development subset: both issue creation
times precede the earlier of the two PR creation times. It has 60 pairs in 60
repositories and 9 conflicts, prevalence 0.15. The sealed test side (147 IDs)
was never materialized.

The external 62 fit repositories and task IDs were checked against the
development cohort. No fit or check overlap was found, so no row was dropped.
Coverage is 1.0: all 60 strict pairs were scored.

The score is the intersection size of each task's top-five paths, from the same
pinned pre-coding snapshot. The learned score uses the frozen external ranker.
The fixed comparator uses the existing character path TF-IDF ranker on the same
snapshot and the same top-five budget. Higher overlap means higher conflict
risk.

## Result

| Measure | Learned | Fixed lexical | Paired learned minus fixed |
| --- | ---: | ---: | ---: |
| Average precision | 0.204 | 0.176 | +0.028 (95% -0.156 to +0.208) |
| ROC AUC | 0.532 | 0.446 | +0.086 (95% -0.147 to +0.331) |
| Top-20% expected positives | 2.55 of 12 | 2.00 of 12 | not tested |
| Top-20% precision | 0.212 | 0.167 | not tested |
| Top-20% recall | 0.283 | 0.222 | not tested |

The paired intervals resample the 60 repositories with 2,000 draws and seed
20261205. The learned score is ahead on both point estimates, and the bootstrap
share favoring it is 0.641 for AP and 0.777 for AUC. Both paired intervals
include zero, so the result is null or inconclusive, not a demonstrated gain.
Nine conflicts is below a confident-claim support gate.

The top-20% budget flags 12 pairs. Its hit counts are tie-aware expected
positives, not integer assignments.

## Runtime and coverage

| Measure | Learned | Fixed |
| --- | ---: | ---: |
| Per-pair p50 | 0.572 s | 0.150 s |
| Per-pair p95 | 7.82 s | 2.22 s |
| Per-pair max | 15.36 s | 6.00 s |

Path inventory took 14.3 seconds for all 60 snapshots. The run took 162.6
seconds wall time, used one process and one BLAS thread, and peaked at 289,968
KB RSS. The learned score pays for character retrieval, name retrieval, 18
feature constructions and scoring; the fixed comparator pays only for character
TF-IDF. Mean path inventory is 1,637.7 paths per snapshot, with a range of 26 to
17,314.

## Provenance

- Protocol: `data/natural-cohort-2026-11/aux-swerebench-ranker-post-gate-protocol.json`, SHA-256 `7470d7bd5c9822d497174f1b4662d07bf002ed7f6f3b57ede9e2046040d87ae1`
- Protocol self-hash: `715a49730f926e12863d02869789b511f8f9ebe27522570c2db9a7788098d742`
- Result: `data/natural-cohort-2026-11/aux-swerebench-ranker-post-gate-result.json`, SHA-256 `7c99c81193d21716af456fecacb62abd3e5b65c04e09b73d8262e4ee5f05e60e`
- Script: `scripts/experiment_aux_swerebench_post_gate.py`, SHA-256 `f3febecb5e883806f32427832b73aa6ab23f0b8f32d51a845a92e4f29540d0e0`
- Model source: `data/natural-cohort-2026-11/aux-swerebench-ranker-attrition-check.json`, SHA-256 `e486a5850a7b1e814f670d5a2a3bd03dd74b335dc305a1216ffc8de06413d112`
- Sealed manifest: `d1461ad2ddce4fddc3173dd3ded10b3ff9de9465c6ff5043e787ba33a5fd6a47`
- Private score file: `/home/satyal/cse-572/Project/data/private/research/natural-cohort-2026-11/post-gate-ranker-overlap-scores.json`, SHA-256 `273679cc2c89abbd00c5e5ccf9560703c022e5f8d00abd8590f05e04ae4e4dee`

The public result contains aggregate metrics, counts, latency and hashes only.
It contains no pair IDs, repository names, task text, paths or per-row scores.

## Command

```sh
cd /home/satyal/.t3/worktrees/Project/t3-finish-collisionguar-f5a648ffe59e8088
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  /home/satyal/cse-572/Project/.venv/bin/python \
  scripts/experiment_aux_swerebench_post_gate.py --authorize-run
```

## Limits

This is retrospective development evidence on 60 selected pairs with 9
conflicts. Timing is a proxy for pre-coding availability, not a dispatch
timestamp. The result does not establish a product, dispatch or scheduler
benefit. The 64/32 cap-violating stage and its result were not used. No solver
or API call was made.
