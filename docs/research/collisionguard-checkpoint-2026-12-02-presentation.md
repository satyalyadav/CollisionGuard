# CollisionGuard checkpoint for the 2026-12-02 presentation

## Retained result

One external development comparison was run on the frozen full-tree ranker.
The check split has 31 usable repository-distinct tasks out of 32 assigned. The
fit has 62 usable tasks out of 64 assigned. The three unusable rows failed
pinned base identity verification. They were not retried, replaced or imputed.

| Check measure | Learned full-tree | Fixed character TF-IDF | Paired delta |
| --- | ---: | ---: | ---: |
| All-reference recall at 5 | 0.493 | 0.357 | +0.136 (95% interval -0.015 to +0.288) |
| Conditional in-tree recall at 5 | 0.495 | 0.363 | +0.132 (95% interval -0.020 to +0.287) |
| Precision at 5 | 0.226 | 0.200 | not tested |
| Coverage | 0.986 | 0.986 | not tested |

The learned ranker won 11 of 31 check tasks on conditional recall. The frozen
stage-2 gate failed because the conditional-recall interval low is below zero.
Stage 2 was not run. There is no conflict-prediction gain, no deployment claim
and no population base-rate claim from this result.

Fit used 62 tasks and 2,976 differences. The run used one process and one BLAS
thread, took 9.25 seconds and peaked at 149,364 KB RSS. The fitted coefficients
and scalers are in the result JSON.

## What to show

- The point estimate favors the learned full-tree ranker on top-5 recall.
- The paired interval includes zero, so the result is not statistically
  established at the frozen gate.
- The experiment is external development evidence from reconstructed
  SWE-rebench reference changed paths, not independent dispatch.
- The fixed lexical comparator is the strongest same-budget baseline in this
  comparison.
- The bounded post-gate downstream check was null: AP 0.204 versus 0.176, with
  a paired interval of -0.156 to +0.208 on 60 pairs and 9 conflicts.

## Exact artifacts

| Item | Value |
| --- | --- |
| Base commit | `67c52e9626eaf5d14b7969b4fa30f06e654f7cb8` |
| Amendment commit | `f7c14a4e5` |
| Result commit | `116b34cbf` |
| Checkpoint commit | `d33888b1f` |
| Post-gate result commit | `d77b03a15` |
| Post-gate result SHA-256 | `7c99c81193d21716af456fecacb62abd3e5b65c04e09b73d8262e4ee5f05e60e` |
| Post-gate protocol SHA-256 | `7470d7bd5c9822d497174f1b4662d07bf002ed7f6f3b57ede9e2046040d87ae1` |
| Result JSON | `data/natural-cohort-2026-11/aux-swerebench-ranker-attrition-check.json` |
| Result JSON SHA-256 | `e486a5850a7b1e814f670d5a2a3bd03dd74b335dc305a1216ffc8de06413d112` |
| Acquisition manifest SHA-256 | `d98aa016f61d8ff8962b78ade1a5b8e06332d20cc43ab0f1277f0acf48489d42` |
| Derived manifest SHA-256 | `fbed03079f556e6a5517af925a8e8ae2ae6c0f274c4edaa3a6814ffe5adc911c` |
| Derived rows SHA-256 | `b3e2ce8518b0467e1b2fe8eb00d344c5757ce4199b962b48e1aed9929dbf4f92` |
| Protocol SHA-256 | `69036fe43d098b6ced45fde8c69e90ee790af2d71865197403600f02311353c5` |
| Selection SHA-256 | `ca970f888818b9627075c495f0c720659311abd62a5288be03e38e02cd66edd4` |

Focused tests: 13 pass. The full repository suite was not re-run for this
change.

## Post-gate exploratory check

One bounded downstream check applied the retained 62-fit coefficients
unchanged to the strict canonical development cohort: 60 pairs, 60
repositories, 9 conflicts, prevalence 0.15. The sealed test side was excluded,
there was no external fit or check overlap, and coverage was 1.0. No
retraining, tuning, blend or calibration was used.

| Measure | Learned | Fixed lexical | Paired learned minus fixed |
| --- | ---: | ---: | ---: |
| Average precision | 0.204 | 0.176 | +0.028 (95% -0.156 to +0.208) |
| ROC AUC | 0.532 | 0.446 | +0.086 (95% -0.147 to +0.331) |
| Top-20% expected positives | 2.55 of 12 | 2.00 of 12 | not tested |
| Top-20% precision | 0.212 | 0.167 | not tested |
| Top-20% recall | 0.283 | 0.222 | not tested |

> **Post-audit correction (2 December 2026).** One of the nine source
> conflicts (C3) does not replay on the current PR heads: the label came from
> July-2026 heads and both PRs were force-pushed on 2026-08-04. With C3
> corrected to clean, the same 60 pairs have eight conflicts: learned AP/AUC
> 0.199/0.540, fixed 0.167/0.466; paired learned-minus-fixed AP +0.032
> (-0.176 to +0.248), AUC +0.073 (-0.185 to +0.347). The original only
> interval excluding zero (embed-minus-fixed AUC +0.121, 0.009 to 0.264)
> becomes +0.073 (-0.019 to +0.202) and includes zero. The robust result is
> retrieval, not downstream conflict prediction. See
> [strict-cohort-label-audit-2026-12-02.md](strict-cohort-label-audit-2026-12-02.md).

The table above remains the original nine-conflict record. Both paired
intervals include zero, so this is null or inconclusive. Nine conflicts is
below a confident-claim support gate. The result is post-gate exploratory
evidence, not stage 2, not confirmatory validation and not a reversal of the
failed gate. Per-pair p50/p95 was 0.572/7.82 seconds for the
learned score and 0.150/2.22 seconds for the fixed score. The run took 162.6
seconds and peaked at 289,968 KB RSS. Details are in
[aux-swerebench-ranker-post-gate.md](aux-swerebench-ranker-post-gate.md).

## Excluded 64/32 stage

A later acquisition attempt wrote a 64/32 stage. Its own summary records 299
requests including prior against a planned cap of 200, an effective cap of 320,
and 3 renamed repositories. That is a unilateral cap extension and a
renamed-repository deviation. The stage and its frozen-runner result are
excluded. The result is preserved privately as `invalid-64-32-run-result.json`
with SHA-256
`e55a67bdd21640bffba0ace3f8df15ac20c3f37dea7f4a9cf55ba6e8b6ff3ee6`.
The excluded stage files are `stage-rows.jsonl` with SHA-256
`9d9b6c6a4b89cff927d55002294f4893475574746b640f2f906a27b19e92340a`,
`stage-manifest.json` with SHA-256
`c12af1eb90e246d947eba9ae98c0460a00f2c74a90512b61be2eb35dfdf2b026`,
and `acquire-summary.json` with SHA-256
`fa02c6042b0617a61fb5e6b9fbb10485718cb23623b5709d2909088868af201a`.
The decision is in
[aux-swerebench-ranker-amendment-addendum.md](aux-swerebench-ranker-amendment-addendum.md).

## Related handoff, read-only

PR #9 is open and mergeable at
`https://github.com/satyalyadav/CollisionGuard/pull/9`. Head
`0d22e18c10c62d72e4b90df966b7d69602cb73b4`, base `main`, 4 files, +724/-37,
no CI checks. It is the cached hybrid predictor change, not the whole-tree
ranker. The old coordinator's read-only verification reported 16/16 hybrid tests
passing and a 13.31x query-only speedup. Those PR tests were not re-run here.
The merge blockers it listed are a silent TF-IDF score change, default-on
multi-language and token behavior, token false positives, TypeScript and Go
extractor gaps, amortized benchmark framing, and a 64 MB batch risk. It is not
merged. The worktree is `/tmp/opencode/pr9-verify`, branch `pr9-verify`, clean
at `0d22e18c1`.

The planner reranking protocol is frozen but not started. It is committed at
`/home/satyal/.t3/worktrees/Project/t3-c0a8945e-ffcdad919b2a7ca1/docs/research/planner-rerank-ablation-protocol.md`,
SHA-256
`1f8a3cbb562135e7725a95ca6443f49b919103d11dfd79a13f72d5a503b612fe`.
The planner worktree is on branch `t3/planner-ablation-research` at
`344b9e01b`, one commit past the handed-off `b7744e434`, and is clean. The
protocol commit is `344b9e01b`. The 60-pair private selection is at
`/home/satyal/cse-572/Project/data/private/research/hybrid-prototype-offline-dev/selection.json`,
SHA-256
`47c4d6678486ae91cb2d5cf158df9faaa81d69be5015a6e64773c19e884b3868`.
No planner sample, prompt, model call, shortlist, score file or evaluation
exists.

Shared main is at `629cac944`, which is the `4fae81e65` checkpoint plus the
docs-only scope note `AGENTS.md`. It is ahead 5 of `origin/main`. Its only
dirty file is `.audit/hillclimb-2026-12-01.tsv` with 48 added rows; that file
was not touched. No push or merge was made. The root
[`AGENTS.md`](../../AGENTS.md) commit is `629cac944` and states the
authoritative pre-coding objective, allowed local non-generative inference,
evidence standards and planner-ablation exclusion. No CollisionGuard,
acquisition, planner, ranker or PR process is active.

## Deferred bounded directions

Neither direction was started. No compute or delegation was used.

- Common-base actual-edit-region oracle: this needs eligible development pairs
  that share a base and actual patches for both sides. The retained external
  stage has one task per repository, so it cannot supply same-base pairs. The
  natural development cohort would need a read-only patch-availability check
  first. An oracle is an upper bound, not a deployable predictor.
- Pretrained SWERank localization: this needs the model licence, a
  training-overlap check against the development and sealed repositories, and a
  latency and matched-lexical comparison. No model was downloaded, no inference
  was run and no custom training was attempted.

## Reproduce

```sh
cd /home/satyal/.t3/worktrees/Project/t3-finish-collisionguar-f5a648ffe59e8088
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  /home/satyal/cse-572/Project/.venv/bin/python -m unittest \
  tests.test_aux_swerebench_ranker tests.test_aux_swerebench_adapter
```

The adapter and run commands are in
[aux-swerebench-ranker.md](aux-swerebench-ranker.md). The predeclared attrition
rule is in [aux-swerebench-ranker-amendment.md](aux-swerebench-ranker-amendment.md).
