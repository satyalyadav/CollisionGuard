# Prediction improvement: phase 1

## Scope and audit

Development-only prototype on `feature/prediction-improvement`, based on `be983f93bdedb26194b3dbb54bd6cc6e18195dc2`. At audit, the working tree was clean; the existing branch was already checked out, and `git ls-remote` showed remote `main` at the same commit. No fetch, commit, push, merge, or main-branch change was made. The requested README, progress, plan-overlap and file-predictor reports, predictor/evaluator code, evaluation guide, and relevant tests were reviewed.

The controlled ten-pair table, task briefs, cohort plans and pinned source anchors are under `data/private/`, which is absent in this checkout. Public aggregate results do not provide the inputs needed to rerun a paired comparison. No comparable recorded pre-start planner outputs and matching approved development outcomes were identified. No sealed test outcomes were opened or used. Therefore **real hybrid, plan-overlap, runtime and function-recall evaluation is pending**; the synthetic demonstration below is not an estimate of performance.

## Baseline limitations

The path-only baseline fits character n-gram TF-IDF on the task and path names for each query. A function name that has little textual overlap with its containing path provides no direct evidence of that file. It also rebuilds the vectorizer for each task. Prior controlled results report mean file recall@5 of 0.621, falling to 0.296 with paths removed, and overlap AP of 0.819 on ten purposively constructed pairs. These are historical results, not a new paired run. The previous study found missed changelog conflicts and no reliable improvement over text from the overlap blend; the natural cohort also did not establish a reliable overlap gain. See `docs/pilot/file-predictor-results.md` and `README.md` for scope and caveats.

## Method and use

`scripts/hybrid_file_predictor.py` reads the inventory and Python blobs from a **full pinned Git commit**, never the working tree. It reuses the prospective forecast's commit validation and sanitized Git environment, reads regular Python blobs in Git batches, skips blobs over 2 MiB, and extracts class, function and async-function declarations with the standard-library AST. Git queries have a 20-second timeout and a 64 MiB output limit. Before `cat-file --batch`, it sums the announced blob sizes plus each exact response header and framing byte, then rejects batches over the limit. Batch input remains on stdin. Invalid Python contributes no symbols. It indexes qualified declaration names and maps exact case-sensitive qualified or leaf-name mentions back to every matching file; names shorter than three characters are ignored. Existing path-only TF-IDF scores receive a fixed +1 for a symbol match. File scores and pair Jaccard are **ranking scores, not calibrated probabilities**. Ranking breaks ties by path. The top-k file overlap excludes zero-score fillers, yielding one score per pair. The index is created once and reused; pair time excludes index construction, which is reported separately. Elapsed times are naturally nondeterministic.

Example (task arguments must themselves be pre-execution descriptions):

```sh
.venv/bin/python scripts/hybrid_file_predictor.py --repo /path/to/repo \
  --commit FULL_COMMIT_ID --task-a 'Fix parse_config' \
  --task-b 'Improve parse_config validation' --top-k 5
```

The prediction API accepts only the two descriptions, top-k, and a repository index pinned to a commit. Labels, changed paths, patches, merge results and planner records are not prediction inputs. This enforces input separation at the API but cannot prove a caller supplied a truly pre-execution commit or uncontaminated task text. The frozen prospective planner protocol and sealed-test boundary remain unchanged.

### Optional fast and multi-language modes

PR #9 adds three explicit opt-ins; defaults preserve the original behavior above. `scorer='cached'` fits path TF-IDF on file paths only and reuses it across queries. It is faster on repeated queries, but it is a versioned mode, **not** score-equivalent to the legacy per-query fit (the task is no longer in the TF-IDF corpus), so scores and rankings can change. `multi_lang=True` adds best-effort Go and JS/TS declaration extraction. It is regex-based, filters comments and string/template literals, and accepts aliases, generic declarations, and typed/generic arrow functions; it still does not follow re-exports, decorators, build tags, or declarations created inside expressions. `enable_token_symbols=True` adds experimental snake_case/camelCase token matching; it can yield false positives on generic multi-word names, so keep it off for comparable baselines. Python-only indexing retains its original fail-fast behavior above the 64 MiB batch cap; multi-language indexing splits the same reads into bounded `cat-file --batch` chunks instead. `scripts/benchmark_hybrid_predictor.py` measures uncached, legacy, and cached pair predictions on matched warm inputs and prints risk-agreement counts. Its optional ParallACT section runs only with an explicit clone directory and was not run here.

## Synthetic development smoke

Run `.venv/bin/python scripts/evaluate_hybrid_synthetic.py`. It builds a new temporary repository with 15 tiny Python files and four invented pairs (two positive, two negative), with explicitly invented file and function annotations. These targets are used only to score predictions. The raw tasks contain both file and function names; the stripped run uses the existing path-removal helper. File recall averages across eight task sides; function recall counts whether the named function occurs in a top-five predicted file's matched declarations. AP and ROC-AUC are across four fixture pairs. The existing path comparator uses the historical evaluator's unfiltered top-five Jaccard; the hybrid uses positive-evidence top-five Jaccard. These different overlap rules are part of the compared methods and should be ablated on real data.

| Fixture method | Paths | Recall@5 | Recall@10 | Function recall@5 | AP | ROC-AUC | Mean pair time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Path TF-IDF | raw | 1.00 | 1.00 | unavailable | 1.00 | 1.00 | 3.33 ms |
| Hybrid | raw | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.74 ms |
| Path TF-IDF | stripped | 0.75 | 0.75 | unavailable | 0.50 | 0.50 | 1.64 ms |
| Hybrid | stripped | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.61 ms |

Index construction took 80.6 ms in this single run. Timings cover ranking two tasks to ten results; they exclude Git initialization and index creation, and are noisy, unrandomized single samples including warm-up effects. The prototype still refits the original TF-IDF for each task, so indexing Python once does **not** establish a speedup; index cost must be amortized over pairs and benchmarked on real repositories. Plan-overlap has no synthetic result: fabricated planner records would not be comparable pre-start human/agent plans. The fixture illustrates exact-symbol mapping only; perfect scores are expected from its design and do not demonstrate accuracy.

## Limitations and next experiments

- AST support is Python-only and declaration-only; it does not resolve imports, aliases, semantic paraphrases, calls, code ownership, or newly added functions/files. Ambiguous leaf names may elevate unrelated files. Parse failures, oversized blobs and unsupported languages are silently unindexed, though their paths remain eligible. Large repositories may make batch blob loading memory-intensive.
- Documentation and changelog files remain ordinary path candidates. There is no evidence-backed special rule; generic release-note edits and new files will still be missed when not mentioned. Evaluate them separately before adding a fixed documentation feature or penalty.
- On approved development records, verify the snapshot and provenance first, then compare identical pairs and fixed top-k, run both raw and stripped tasks, and report recall@5/@10, AP and ROC-AUC only when defined, repository-level variability, and prediction time including and excluding one-time indexing. Compare the same overlap rule as an ablation, isolate path-only versus symbol-only versus hybrid, and inspect ambiguity and documentation errors. Use function recall only where independently reliable function-level labels exist. Include real pre-start planner forecasts and recorded planner wall times only for matching pairs; do not synthesize those records. Keep held-out/sealed outcomes inaccessible until the protocol permits evaluation.
- Measure cold and warm index costs and memory over repeated, interleaved trials; consider cached path vectorization only after checking that it does not silently change baseline semantics. Pre-register choices on development data before any held-out evaluation.

## Files and verification

- `scripts/hybrid_file_predictor.py`: pinned index, symbol matching and pair prediction.
- `scripts/evaluate_hybrid_synthetic.py`: reproducible invented-fixture smoke comparison.
- `tests/test_hybrid_file_predictor.py`: AST, matching, malformed/missing checkout files, tie order, pin isolation, ambient Git redirection, aggregate batch size limits, API boundary, empties and output/timing checks.
- `tests/test_fast_hybrid_predictor.py`: legacy-score equivalence, opt-in cached/multi-language/token modes, literal and comment decoys, generic/typed extractors, batch chunking, and benchmark schema checks.
- `scripts/benchmark_hybrid_predictor.py`: matched-input speed and synthetic ablation benchmark; optional real-data section is gated behind an explicit directory.
- `reports/PREDICTION_IMPROVEMENT.md`: this report.

Focused tests passed: 7 hybrid, 24 existing file predictor/evaluator, 9 prospective planner, and 6 natural file predictor tests. The synthetic comparison completed. These checks cannot prove task text provenance or substitute for an approved real-data evaluation.
