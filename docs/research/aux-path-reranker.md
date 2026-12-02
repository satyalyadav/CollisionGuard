# Fixed-shortlist auxiliary path reranker: preflight-blocked

Research note, 2 December 2026. Status: frozen development-only experiment. The localization preflight failed before fitting, so the reranker and pair stage were not run. This is a blocked hypothesis, not a model result. No sealed test was read or scored.

## Why this is a different test

The earlier learned-footprint experiment trained a sparse token-by-path logistic over full candidate trees with sampled negatives and was a null. This experiment fixes a 20-path inference shortlist before seeing any training target, then learns a dense pointwise reranker over 15 static retrieval and identifier signals with matched hard negatives. It does not fit token-by-path interactions and does not rank the full tree.

The shortlist is the union of the existing character path TF-IDF top 20, token path-overlap top 20 and explicitly named paths, ranked by a fixed formula and capped at 20. Candidate features include retrieval score and rank, path, basename and directory token overlap, an identifier match, an explicit-path match, depth, length, test-path indicator, a tree IDF overlap and a path token count. Touched paths are used only as training targets and evaluation labels, never as candidate features.

The cohort is canonical development IDs with both issues before the earlier PR. The tree is the anchored first-parent commit at or before the earlier issue creation. Changed paths come from `repo-data.jsonl`, filtered to development IDs before any changed path is read.

## Cohort and attrition

- 90 strict history-development rows were available. Five had no recorded changed paths on either side and were excluded from path supervision. 85 pairs in 84 repositories remained, with 15 conflicts and prevalence 0.176.
- 170 task sides entered the localization preflight. 153 had at least one recorded changed path present in the cutoff tree.
- 93 task sides had at least one touched path inside the fixed shortlist.
- The five dropped pairs had no changed paths on either side; no other pair was dropped.

## Localization preflight

The preflight measures the ceiling before any reranker is trained. Oracle top-5 assumes perfect ranking inside the fixed shortlist.

| Measure | Value |
| --- | ---: |
| Mean shortlist coverage of available touched paths | 0.410 |
| Oracle top-5 recall, perfect reranking of shortlist | 0.407 |
| Oracle top-5 precision | 0.210 |
| Fixed shortlist top-5 recall | 0.243 |
| Fixed shortlist top-5 precision | 0.108 |
| Training tasks with at least one shortlist positive | 0.608 |

Per-fold oracle top-5 recall ranges from 0.326 to 0.531 across the five repo/task-disjoint folds. Mean shortlist coverage ranges from 0.326 to 0.538. No fold clears the 0.60 coverage threshold.

The frozen stop rule required mean shortlist coverage at least 0.60, oracle top-5 recall at least 0.50 and at least 0.70 of training tasks with a shortlist positive. All three fail. The shortlist contains only 41 percent of the available touched paths, and even perfect reranking would reach only 41 percent top-5 recall. That is not enough localization to justify a pair-stage test, and a localization-only change would not be success in any case.

## What was not run

No reranker was fitted. No pair model, blend alpha, pair AP, matched OOF comparison or 20 percent flag tradeoff was produced. The blocked state is intentional. I did not switch to a different tree, expand the shortlist, or tune the threshold after seeing the preflight.

## Guard and provenance

- 526 canonical development IDs were available; 147 sealed test IDs were excluded. The test IDs were never materialized with changed paths.
- `repo-data.jsonl` was streamed and filtered to development IDs before extracting changed paths. 111 lines matched the 90 history rows, including 21 duplicate versions under the existing last-row-wins rule. No sealed row entered the cohort.
- No sealed split file was altered and no sealed score was produced.
- Protocol `aux-path-reranker-dev-1`, SHA-256 `6ff85ab414ddabc7efa9c33ad7a55394ffeebc6b83def5e854453492de22bf47`.
- Repo-data SHA-256 `a76f58df6c82d2b5f735b01074720c5b9c370dfcb47ef76024c1e7014d211879`.
- History manifest SHA-256 `8ad06f528de09f4e2869e9837d4c269cdcea955c1aba2352fba03d30687c4b93`.
- Script SHA-256 `0ba95a8e8552eb0be911497b6bf3867e4adf12f67e1844bf4041bae95ee6262d`.

## Resource use

The run used one process and one BLAS thread. Preflight took 29.0 s, peak RSS 314 MB, and no API spend. Shortlist construction took a median 50 ms per task, 95th percentile 0.69 s and maximum 1.98 s. The host load was 0.58 before the run and no embedding or history job was active. The finite log is at `/tmp/opencode/prestart-learned/aux-path.log`.

No external download, locked SWE-rebench outcome, per-task patch, or embedding dependency was used.

## Limits

- The cutoff tree contains only 77 percent of recorded changed paths on average; the remaining paths are unavailable even before shortlist ranking.
- Five strict pairs have no changed paths on either side, so path supervision cannot use them.
- Path labels are retrospective PR change paths, not a complete changed-file footprint.
- The preflight threshold is fixed at 0.60 coverage and 0.50 oracle top-5 recall; a different shortlist could clear it, but changing it after this observation would be tuning and was not done.
- Fifteen conflicts in 85 pairs is too small for a confident pair-level claim even if localization had passed.
- Development evidence only. No model artifact and no pair score were produced.

## Commands

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  /home/satyal/cse-572/Project/.venv/bin/python \
  scripts/experiment_aux_path_reranker.py run \
  --out data/natural-cohort-2026-11/aux-path-reranker-experiment.json
```

Focused tests: `python -m unittest tests.test_aux_path_reranker -v` (6 pass). The full repository suite passes 492 tests with one skip.

## Files

- `src/collisionguard/aux_path_reranker.py`: guard, cutoff reader reuse, fixed shortlist, dense features, preflight, stopped pair stage.
- `scripts/experiment_aux_path_reranker.py`: pinned-input verification, run and self-check commands.
- `tests/test_aux_path_reranker.py`: shortlist, localization ceiling, reranker fixture, sealed-ID loader guard and protocol digest.
- `data/natural-cohort-2026-11/aux-path-reranker-protocol.json`: frozen protocol.
- `data/natural-cohort-2026-11/aux-path-reranker-experiment.json`: aggregate blocked result.
