# Hybrid path/function prototype smoke

Research note, 1 December 2026. Status: bounded independent development smoke of the CollisionGuard PR #4 hybrid predictor at head `b657c681f01c4c20bda61cc258966600879c7264`. This is a research comparison, not a PR review, merge or teammate sealed test. Scores are uncalibrated ranking values, not probabilities. No accuracy claim follows.

## Result

The prototype handled both pinned Git snapshots. I built one index per repository and scored one pair twice with the documented default `top_k=5`. Scores and non-timing outputs were deterministic.

| Pilot | Risk score | Candidate common paths | Prior common paths | Observed common paths | Candidate file recall@5 (A / B) | Prior planner path recall (A / B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pluggy | 0.4286 | 3 | 0 | 0 | 1.00 / 0.00 | 1.00 / 0.50 |
| TubeArchivist | 0.0000 | 0 | 0 | 0 | 0.00 / 0.00 | 1.00 / 0.83 |

The prior forecasts were `NO_PREDICTED_OVERLAP` on both pilots, and the observed changed-file footprints were disjoint on both. The hybrid agreed with the prior and observed result on TubeArchivist. On Pluggy it predicted three shared positive paths while the prior forecast and observed footprints had none. That is a false overlap on this development case, not a conflict label.

The file-recall columns compare predicted paths with observed changed files. The prior planner predicted observed files better on the B side and on TubeArchivist. The hybrid reached 1.00 on Pluggy side A but 0.00 on side B. Two development pairs cannot establish whether this pattern generalizes.

## Timings and resources

| Measure | Pluggy | TubeArchivist |
| --- | ---: | ---: |
| Index, outer wall | 0.0866 s | 0.1885 s |
| First score, outer wall | 0.0227 s | 0.0573 s |
| Warm score, outer wall | 0.0154 s | 0.0521 s |
| Adapter-reported index | 0.0865 s | 0.1884 s |
| Adapter-reported first prediction | 0.0226 s | 0.0573 s |
| Adapter-reported warm prediction | 0.0154 s | 0.0521 s |

Peak process memory was 125,280 KiB. The run used one local process, no network model call, no package install, no child checkout and no source-repository code execution.

## Inputs and provenance

- PR read through T3 `pull_request_read`; title and head matched the requested PR and SHA. No review, comment, merge or other PR write was made.
- Overlay module `scripts/hybrid_file_predictor.py`: SHA-256 `d67ae736b754987949e931a05b5e87becf574e1c198897228ad29dfe03b87d33`, Git blob `12c38c3ae8547c8adace367ab6f5eafb226946ef`.
- Adapter `scripts/hybrid_predictor_adapter.py`: SHA-256 `b9a208c19b7424acc3b869a495c21d91e7e395c2abe635f72810ecfe6d827b06`, Git blob `6018fbd13ef03e272b917afe91e7acfd3f3ad0c6`.
- Required reviewed dependencies: `scripts/file_predictor.py` SHA-256 `50d20ad6...`; `scripts/forecast_prospective_plan_overlap.py` SHA-256 `11b52834...`.
- Pluggy seed: clean Git repository at commit `baa68a21ffe26127eefd4a30b45c42c3707c4a53`, tree `ef6ec9fa7aa9862564ae770a227ac3530d413f6e`.
- TubeArchivist seed: clean Git repository at commit `46570d8c8a3b84c11ccb5cd358cb49e0af68abea`, tree `f872ffb9e08fc8cd95b268f423b2feea3b7976f4`.
- Frozen protocol: SHA-256 `e834a3859195ed6d582db40c5834d082cde902ef1c8fad5b646a270c0b3a5434`. Frozen inputs: SHA-256 `e380887642e83204cfdf7016954eb22854b3f17cb25d55ef8ee674c4932ee263`.
- Sealed candidate scores: `data/private/research/hybrid-prototype-smoke/runs/scores.json`, SHA-256 `d2be2291ea45631f0dbc24befd43e263a3d2932c021d9ce8b4dac6babf18b564`.
- Comparison after score seal: `data/private/research/hybrid-prototype-smoke/runs/comparison.json`, SHA-256 `4ac8cfb289f1ee249929c643efdee28170889fe0c8cb5487c8100592d598d634`.

The two pilot briefs, prior forecast records and observed patch files were hashed before scoring. The prior forecast and observed footprints were read only after the score file was sealed.

## Excluded CooperBench case

The prior CooperBench staged tree has no `.git` directory and no commit object. The official interface requires a full pinned Git commit. Using it would require creating a synthetic Git pin, which would pretend a provenance fact. It was excluded. No code change or Git creation was made. The limited alternative is the two live Git-pinned pilots above.

## Commands

```sh
timeout -k 5s 600s .venv/bin/python -B data/private/research/hybrid-prototype-smoke/run_smoke.py
timeout -k 5s 60s .venv/bin/python -B data/private/research/hybrid-prototype-smoke/compare_smoke.py
```

PR files were fetched with `gh api` contents raw at the pinned head. No raw Git fetch, repository clone, install, source execution or network model call was used.

## Limits

- Two development pairs, one per repository. They cannot estimate accuracy, calibration or generalization.
- The hybrid is Python declaration-only, exact identifier matching at `top_k=5`; the score is Jaccard overlap, not a conflict probability.
- Prior forecasts and observed changed files are development records. No training table or sealed outcome was read.
- The candidate is compared on prior forecast paths and changed-file footprints, not on conflict labels.
- The smoke shows the interface works and the cost is small. It also shows one false overlap and weak file recall on one side. A larger untouched evaluation is warranted before any accuracy or deployment claim, with a pre-registered sample, fixed `top_k=5`, the same overlap rule and a path-only baseline. This smoke does not justify deployment.
- No source, root Git or PR changes, public artifact data, new third-party code, model calls, heavy jobs or delegation were used. The reviewed predictor's existing scikit-learn dependency was imported without an install. Earlier stress-test and path-control artifacts were not modified.
