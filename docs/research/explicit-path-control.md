# Exact explicit-path control on CooperBench gold patches

Research note, 1 December 2026. Status: bounded follow-up on the cheap exact explicit-path comparator. The comparator was weak on this sample: it warned on all eight selected pairs, so it did not separate clean from conflict pairs. No model call, source execution, threshold change, sealed-data test, heavy job, upstream write, root Git write or delegation was used.

## Result

The frozen comparator warns positive when the two exact task briefs both contain the exact UTF-8 bytes of at least one path from the verified pinned tree inventory. The rule is `exact_repository_path_substring_overlap_v1`, implemented by `_explicit_path_mentions` in `scripts/forecast_prospective_plan_overlap.py`. It was not tuned.

| Frozen outcome | Count |
| --- | ---: |
| Selected pairs | 8 |
| Warnings | 8 |
| True positives | 4 |
| False positives | 4 |
| True negatives | 0 |
| False negatives | 0 |
| Sensitivity | 1.00 (4 of 4) |
| Specificity | 0.00 (0 of 4) |
| Precision | 0.50 (4 of 8) |
| Accuracy | 0.50 (4 of 8) |

The comparator was an always-warn rule on this sample. It found every known conflict but also flagged every clean pair, so it has no demonstrated discrimination. This is a null result for the fast candidate, not support for adopting it. The earlier warning on the missed development case is consistent with an always-warn rule and is not evidence of detection accuracy.

## Selection and coverage

The target was up to 12 clean and 12 conflicts across distinct tasks and as many repositories as feasible, with labels used only for predetermined stratified sampling. The exclusions removed the entire 10-task prior stress sample, the 10 core-subset tasks, two earlier audited pilot tasks, and natural-cohort repositories. The union is 22 excluded tasks, leaving 8 eligible tasks. One pair was selected per task, balanced by label.

| Coverage item | Count |
| --- | ---: |
| Excluded tasks | 22 |
| Eligible tasks | 8 |
| Selected pairs | 8 |
| Distinct tasks | 8 |
| Repositories | 6 |
| Clean selected | 4 |
| Conflict selected | 4 |
| Target clean shortfall | 8 |
| Target conflict shortfall | 8 |
| Natural-cohort repository overlap | 0 of 616 |
| Natural-cohort training repository overlap | 0 of 370 |

The 12 plus 12 target cannot be met without relaxing exclusions or taking multiple pairs from the same task. Neither was done. The sample is label-enriched constructed gold-patch data, not a natural prevalence sample. The four clean and four conflict pairs give very wide uncertainty.

## Data and provenance

- Source: `cooperbench/CooperBench` at `63b9d44d9f39a02fccf5bf0052db48a917a011fd`; labels from the official `dataset/gold_conflict_report.json`, SHA-256 `747b27d0e80d6442d3a7b749da3b82370868ef873c54fe09a557289820c3821e`.
- Frozen protocol: `data/private/research/planner-path-control/PROTOCOL.md`, SHA-256 `e0e72ddcef5773c30ef2a867815948902b3d505cdc9f27cc299e8e86de745f31`.
- Predictor input: 16 exact `feature.md` briefs, 26,663 bytes, and 15,551 blob path names from eight complete recursive tree inventories. No source blobs or patches were fetched.
- Predictor output: `data/private/research/planner-path-control/predictor-output.json`, SHA-256 `2e5154592ea452b25deffceb680aa2dd05b1004f4e5c7b555f599f271f05d87b`; it records `outcome_labels_read: false`.
- Curator selection: `data/private/research/planner-path-control/curator-selection.json`, SHA-256 `efaf2f0ba53eeff088094df52355082e851cfb67e6bdcaf3c65639fbbee6a9fb`. Labels were kept in this file, separate from the predictor.
- Evaluation: `data/private/research/planner-path-control/evaluation.json`, SHA-256 `96a8e19ed1ce3546e57f352c696874f95c85c3ef04cff354595f8005bed67c67`. The label join happened only after the predictor output was fixed.

Every selected base commit and tree resolved through the GitHub commit API. All eight recursive tree manifests were complete (`truncated: false`) and their `sha` matched the commit tree. The fetch script used `gh api` only, with briefs, setup/Dockerfile pins, commit metadata and tree inventories. It did not fetch source blobs, patches, archives, Docker images or perform raw Git reads.

## Costs

| Measure | Value |
| --- | ---: |
| Local scoring, median full pass | 0.130 s |
| Local scoring, mean per pair | 16.3 ms |
| Successful GitHub calls | 48 |
| Successful GitHub body bytes | 5,554,869 |
| Successful fetch wall time | 48.735 s |
| Failed metadata calls | 32 |
| Failed metadata body bytes | 99,847 |
| Failed metadata wall time | 39.254 s |
| Total GitHub calls | 80 |
| Total GitHub body bytes | 5,654,716 |

The failed first fetch returned GitHub contents metadata instead of raw bytes because the raw media header was missing. All eight tasks blocked before scoring. The corrected fetch used the same frozen selection and raw media header; no brief was scored from the failed attempt. The failed calls are included in the traffic and time totals.

## Exact commands

```sh
timeout -k 10s 1200s python3 data/private/research/planner-path-control/fetch_inputs.py
timeout -k 5s 120s python3 data/private/research/planner-path-control/score_predictor.py
timeout -k 5s 60s python3 data/private/research/planner-path-control/join_labels.py
```

The first two scripts are the predictor-side path; the third joins curator labels after the predictor output is written. The frozen selection rule and exclusions are in `PROTOCOL.md`.

## Limits

- Eight tasks and four clean plus four conflict pairs are too few for a stable accuracy estimate. A single error would move sensitivity or specificity by 25 percentage points.
- The comparator uses exact path-byte substring mentions in briefs. Briefs that name implementation files can create true or false warnings; it does not parse intent, symbols, code changes or merge outcomes.
- The data are constructed gold patches with a label-enriched 4 plus 4 mix, not natural prevalence.
- The source tree is represented by path inventories only. No source blobs, patches, builds or tests were used.
- No model, third-party code, threshold change, test on the teammate's sealed data, heavy job, upstream write, root Git write or delegation was used in this experiment.
- The result is a null for discrimination. It does not establish that the comparator is useless on other data, but it does not support using it as a conflict predictor.

## Reproduction and preservation

The private directory `data/private/research/planner-path-control/` retains the protocol, selection, exact briefs, tree inventories, fetch logs, predictor output, evaluation, decision trail and report. The private manifest records all file hashes. The earlier stress-test sample, labels, protocol, archived row-01 result and manifests were only read for provenance checks and remain unchanged.
