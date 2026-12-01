# Synthetic two-stage conflict prediction prototype

## Scope and files

This phase extends `src/evaltools/four_model_runner.py` with a trained two-stage candidate and adds `tests/test_two_stage_adapter.py`. This report records the work. Earlier phase reports describe the then-current unsupported state; the synthetic candidate now permits a four-model fixture run when its supervision is supplied. Existing prediction baselines, evaluation runners, frozen assignments and PR branches were not changed. No real evaluation, private ledger, sealed outcome or natural fold 4 was accessed.

The existing path predictor ranks candidate paths using lexical TF-IDF and computes predicted-set overlap. Prediction PR #4 was inspected read-only via `git show origin/feature/prediction-improvement` for its hybrid predictor and pair adapter: it builds a pinned Git index and emits ranked paths and an uncalibrated overlap score. It is an inference heuristic, does not train a footprint or conflict classifier, and reads Git objects; it is not substituted for either stage here. Its pinned-index contract could inform a future approved data integration, but no branch was merged or modified.

## Fixture interface and provenance

The existing strict in-memory fixture may optionally include **both** `repositories` and `footprints`. A repository entry has exactly `repo`, `base_commit`, and an invented nonempty unique list of relative `files`; the set of repo/commit keys must equal those in the pair records. These are self-attested pinned pre-execution candidate-tree metadata, not a Git or filesystem read. A footprint entry has exactly `task_id` and `files`; every distinct training task must have one nonempty footprint, all paths must occur in its tree, and validation or extra task footprints are rejected before their files are processed. File names are data strings; no filesystem or network loader exists.

All original fixture, split, provenance and outcome checks remain. Preparation binds the accepted feature rows; subsequent fit and inference reject changes. Absent or incomplete training footprints, insufficient disjoint training groups, lack of both footprint classes within any fold, or lack of both conflict classes result in an explicit unsupported error. Invalid structure or leakage fails the contract. Extra post-execution fields in feature rows are rejected. Validation conflict outcomes are checked for fixture consistency but are not passed to either model's fit; validation footprint labels are not accepted.

The fixture contains a conflict label for every pair, including validation pairs. `validate_fixture` reads those validation labels to check the fixture's outcome coverage and status, even though `run_fixture` passes only training labels to model fitting. This synthetic-only schema must not be reused for real data or real validation labels. Real evaluation requires a separate runner that keeps validation outcomes outside the scoring process until predictions are frozen. The fixture declaration is self-attested and does not provide a real-data access boundary.

The declarations, hashes, trees and split membership are still self-attested and cannot establish genuine pre-execution provenance or authorization. The allowlist cannot detect post-execution information hidden in a task description. This is not a secure real-data boundary.

## Stage 1: supervised footprint prediction

For each training task, pair its description with each candidate path from its pinned synthetic tree. The invented training footprint supplies binary path-membership targets. A scikit-learn `LogisticRegression(max_iter=1000, random_state=0)` classifier learns from the existing six text-pair `FeatureExtractor` features. Its IDF is fitted only on descriptions and paths belonging to the training side of that fit. For each task at inference, the classifier ranks candidate tree paths by score descending and path ascending, keeping fixed **top 2**. No observed changed files are used as inference features. Tied or zero-evidence scores still fill the fixed top-k; this is a prototype choice.

For Stage 2 training, construct connected components of training pairs sharing any repository (case-folded), task ID, family ID, exact task text or pair ID. Hold out one entire component at a time, fit Stage 1 using all other components' task/footprint examples, and predict both footprints for each held-out pair. The resulting out-of-fold overlap count and Jaccard are the only footprint features passed to Stage 2. The test instruments the actual footprint fits and overlaps, verifies no group crosses the holdout, and checks the classifier receives those exact out-of-fold overlap values. After these features are formed, fit a separate Stage 1 model on all training tasks for validation inference. No in-sample footprint predictions are used to train Stage 2. With one connected component, no genuine grouped OOF prediction is possible and the adapter stops.

## Stage 2 and runner integration

Stage 2 fits a `HistGradientBoostingClassifier` to the six existing task-text pair features plus the two predicted-footprint overlap features, using training conflict labels only. Settings match the direct candidate: `max_iter=30`, `learning_rate=0.06`, `max_leaf_nodes=15`, `min_samples_leaf=2`, `l2_regularization=1.0`, `early_stopping=False`, `random_state=0`; other options are library defaults. Text-feature IDF is fitted on training task texts. Prediction uses the full-training Stage 1 model, the validation pair's text and its pinned candidate list, and emits one finite **uncalibrated score**, not a calibrated probability.

With sufficient synthetic supervision, `run_fixture` now executes all four adapters and retains exact identical validation pair-ID coverage and deterministic score ordering. It reports separate model fit, one-time index and per-pair prediction timings. Two-stage `index_seconds` includes in-memory supervision/tree preparation; OOF fitting and final Stage 1 plus Stage 2 fitting are included in its `fit_seconds`. Common fixture validation and input construction are outside the per-model timings. Absent supervision still causes pre-fit `UnsupportedAdapterError`, preserving the prior behavior for original fixtures. Timing values vary between calls.

## Verification

All fitting and tests used invented fixture inputs; no real datasets were evaluated and no dependencies were installed.

- `.venv/bin/python -m unittest discover -s tests -p 'test_two_stage_adapter.py' -v` — **9 passed**, covering grouped OOF source exclusion and classifier inputs, connected groups, deterministic top-k and overlap, validation-label boundaries, missing and one-class supervision, forbidden inputs, end-to-end four-model coverage and no file/network calls with Python open/socket functions mocked after dependency import.
- `.venv/bin/python -m unittest discover -s tests -p 'test_four_model_runner.py' -q` — **11 passed**.
- `.venv/bin/python -m unittest discover -s tests -p 'test_gradient_boosting_adapter.py' -q` — **10 passed**.
- `.venv/bin/python -m unittest discover -s tests -p 'test_evaltools*.py' -q` — **28 passed**.
- `env PYTHONPATH=src:tests .venv/bin/python -m unittest -q test_baselines.TestFeatureExtractor test_baselines.TestTfidfBaseline test_baselines.TestLogisticRegressionBaseline test_run_evaluation.RunEvaluationTests.test_synthetic_mode_runs test_run_evaluation.RunEvaluationTests.test_cosine_scores_get_no_calibration_metrics test_run_evaluation.RunEvaluationTests.test_audit_catches_a_task_shared_across_repositories` — **20 passed**.

No warnings or failures in these runs. `git diff --no-index --check /dev/null` on the runner and new test emitted no whitespace diagnostics; exit status 1 indicates a new file differs from `/dev/null`. The full repository suite was not run. The mocked I/O test checks these execution paths, not all possible OS I/O or dependency import behavior.

## Limitations and next steps

- Neither synthetic scores nor the synthetic learned pattern establish real-data accuracy, speed or calibration. Small fixtures may yield constant boosted scores. Fixed top-2 and estimator settings are unapproved candidate choices.
- Candidate files must already exist in the supplied pinned tree, so created/deleted-path handling is incomplete. Training creates one example per task and candidate file and may not scale to large trees; one fit per connected component also has a substantial cost. Task and family aliases or semantic duplicates may evade the exact grouping checks.
- The proposal calls for embeddings and pre-start repository features; this candidate uses lexical text/path features and no learned repository-content features. A controlled direct-versus-two-stage ablation, calibration protocol and fair timing study remain to be specified. PR #4's hybrid inference interface is not yet connected.
- Before any real evaluation, the team must approve an authoritative frozen split and group policy, a development-only authorized footprint/outcome boundary, trustworthy pre-execution tree and brief provenance, feature/model and top-k settings, and rules for missing/created files. The fixture declaration and metadata hashes are not an authorization system. Previously inspected natural fold 4 is not an untouched final test.
