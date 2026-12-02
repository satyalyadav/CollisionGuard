# Hybrid predictor integration

## Result

A small pair-level adapter is available in `scripts/hybrid_predictor_adapter.py`. It constructs the existing pinned hybrid index once, exposes one uncalibrated risk-ranking score per pair, and returns index and pair prediction times separately. It adds no dependencies and does not change the existing path-only TF-IDF baseline, prediction heuristic, or evaluation runners. The cached scorer and multi-language/token matching are explicit opt-ins; their defaults preserve the original per-query TF-IDF and Python exact-symbol behavior. The controlled development inputs remain unavailable; no real evaluation or accuracy claim was made, and no sealed outcomes were accessed.

## Interface audit

- `scripts/hybrid_file_predictor.py` exposes `PinnedIndex(repo, commit)`, `rank(task, top_k)` and `predict_pair(task_a, task_b, top_k)`. It reads Git objects for a validated full commit ID, extracts Python declarations, then uses existing path TF-IDF plus a fixed symbol bonus. Pair risk is Jaccard overlap of positive-scoring top-k files. Scores are ranking scores, not probabilities. An index can already be reused for multiple pairs.
- `src/evaltools/report.py::evaluate(records, scores, ..., calibrated=False)` accepts a list aligned to records or a mapping from `instance_id` to a scalar score. Higher means greater risk. `src/run_evaluation.py::evaluate_scores` accepts a list in record order and a calibration flag. Neither constructs a repository index or gets source trees. Normalize records only for evaluation: `normalize_records` replaces task text with hashes and therefore its returned task fields are not predictor inputs.
- `scripts/evaluate_file_predictor.py` is a controlled-study evaluator. Its injected `rank(task, files, top_k, strip_paths)` callback accepts a path list, not a pinned Git object index, and `pair_row` calculates Jaccard from unfiltered top-k paths. The hybrid pair score instead excludes zero-evidence fillers. Supplying a hybrid ranking callback alone would therefore silently compute a different score. The evaluator also joins labels and changed paths in `pair_row`. A safe integration should construct predictions separately and join outcomes only for evaluation.
- The controlled historical anchor stores each upstream project under `controlled_sources/<repo_id>` within a larger commit. The adapter indexes a whole pinned Git repository, not an anchor subtree. Do not point it at the whole controlled anchor and treat sibling projects as one inventory. Verified upstream repository commits or a separately reviewed subtree-aware adapter are needed when those inputs are restored.

## Adapter contract

```python
from pathlib import Path
from scripts.hybrid_predictor_adapter import HybridPairAdapter

predictor = HybridPairAdapter(Path('/path/to/repository'), full_commit_id, top_k=5)
result = predictor.predict(task_a=pre_start_text_a, task_b=pre_start_text_b)
risk_score = result['risk_score']
```

`top_k` must be a positive integer; the commit must be a full lowercase Git object ID accepted by the underlying pinned-tree validator. The constructor indexes the commit once. `predict` requires keyword-only string descriptions; it accepts no labels, changed-file lists, patches, outcomes, planner records, or arbitrary pair dictionaries. Empty strings are allowed and return zero risk when both sides have no evidence. A caller must independently establish that the commit and descriptions were actually available before execution: the API cannot prove their timing or remove information embedded in a task string.

| Output field | Meaning |
| --- | --- |
| `risk_score` | Positive-evidence top-k file Jaccard, higher means more predicted overlap and risk; uncalibrated, not a conflict probability. |
| `score_kind` | `uncalibrated_jaccard_ranking_score`. |
| `prediction_seconds` | Measured wall-clock time inside the underlying pair prediction, excluding index construction. |
| `index_seconds` | Measured one-time index construction time for this adapter. It is repeated unchanged in each result for provenance; **count it once per adapter**, not once per pair. Also available as `predictor.index_seconds`. |
| `base_commit`, `base_tree` | Validated pinned commit and tree IDs, for provenance. |
| `top_k` | Configured positive top-k. |
| `task_a_files`, `task_b_files` | Ranked dictionaries with `path`, `score` and matched `symbols`, useful for footprint evaluation after prediction. They can contain zero-score tie fillers; those do not contribute to `risk_score`. |

For a fixed environment, commit, tasks and top-k, the score and ranked outputs are deterministic, including path tie-breaking. Timing fields naturally vary. Index timing includes Git object reads and AST parsing but not package import, caller setup, or any data retrieval. Pair timing includes both ranks and overlap, but not caller preprocessing such as path stripping or dataset joins. These definitions permit reporting cold cost as index time plus pair times, and amortized cost as `sum(index_seconds once per index) / number_of_pairs + mean(prediction_seconds)` for an explicitly defined workload. Preserve the separate measurements as well; do not imply an unmeasured speedup.

## Connecting the evaluation tools

The following is integration pseudocode for **approved, verified development records**, not a command that reads any dataset. `features` must contain only the necessary identifiers, pinned source locations, commit IDs, and pre-execution task strings; `records` must be separately normalized evaluation records in the same approved sample. Validate unique IDs and feature/target membership before evaluation. Apply any predeclared path stripping to the task strings before calling `predict`; keep raw and stripped runs separate.

```python
from scripts.hybrid_predictor_adapter import HybridPairAdapter
from src.evaltools.report import evaluate

indexes = {}             # keyed by (repository location, full base commit)
scores = {}              # instance_id -> scalar
predictions = {}         # private: timing and ranked paths for later evaluation
for feature in features:
    key = (feature['repository_path'], feature['base_commit'])
    if key not in indexes:
        indexes[key] = HybridPairAdapter(key[0], key[1], top_k=5)
    output = indexes[key].predict(task_a=feature['task_a'], task_b=feature['task_b'])
    scores[feature['instance_id']] = output['risk_score']
    predictions[feature['instance_id']] = output

report = evaluate(records, scores, calibrated=False)
```

Construct `records` and join changed-file/conflict targets only after scoring, under the approved split and provenance rules. The existing evaluator reports AP and PR-AUC, but not ROC-AUC or footprint recall; a future runner must compute those separately with verified labels and correct undefined-class handling. Ranked file lists support recall@k, while real function recall requires independently verified function targets. Restrict outputs containing task-derived paths or symbols to the appropriate private location. Never feed labels or actual changed paths to the adapter, and do not use sealed test outcomes for development.

## Decisions for the team

1. **Runner interface:** Should the controlled evaluator gain a pair-level, stateful predictor hook returning score, ranked files, and timings, or should a separate orchestration layer produce scores and join them into `evaltools`? The existing per-task path-list callback cannot carry the full pinned-index contract or the hybrid's exact overlap rule without additional work. No runner was modified pending this choice.
2. **Controlled source representation:** Will the team restore verified individual upstream repositories and commits, or approve and validate a subtree-aware index over the frozen anchor? The present adapter intentionally supports whole repository commits only.
3. **Comparison rule and timing:** Should the paired experiment preserve each model's historical overlap rule, or compare the same explicitly fixed filtering rule as an additional ablation? Agree on index reuse/amortization and raw/stripped preprocessing before measuring. Existing historical path results use unfiltered lists, while hybrid drops zero-score fillers; changing either silently would invalidate comparisons.

## Tests and files

New files: `scripts/hybrid_predictor_adapter.py`, `tests/test_hybrid_predictor_adapter.py`, and this report. Existing phase 1 files and baseline are unchanged. The adapter tests use temporary invented Git repositories and cover schema, repeated calls with a single index, deterministic score/ranking, timing fields, score alignment with `evaltools`, invalid inputs, empty text, pinned-commit isolation after a later commit, and rejection of outcome arguments. These are interface checks, not model evaluation.

All relevant tests passed:

| Command | Tests | Result |
| --- | ---: | --- |
| `.venv/bin/python -m unittest discover -s tests -p 'test_hybrid*.py' -v` | 11 | pass |
| `.venv/bin/python -m unittest discover -s tests -p 'test_file_predictor*.py' -q` | 24 | pass |
| `.venv/bin/python -m unittest discover -s tests -p 'test_forecast_prospective_plan_overlap.py' -q` | 9 | pass |
| `.venv/bin/python -m unittest discover -s tests -p 'test_evaltools*.py' -q` | 28 | pass |
| `.venv/bin/python -m unittest discover -s tests -p 'test_run_evaluation.py' -q` | 4 | pass |

No failures. No commit, push, merge, or PR was made.
