# SweRankEmbed-Small development benchmark

Status, 2 December 2026: exploratory development evidence on the canonical
strict prestart cohort, not confirmatory and not a gate. The sealed natural
holdout was not opened. Protocol
`data/natural-cohort-2026-11/swerank-embed-dev-protocol.json`
(SHA-256 `c938b911fc2503379b543cb2b6d82155ccb54bf87f05e8851c85083907d95542`)
was committed before the first label-joined scoring run; the retrieval readout
was added to it in the same pre-run amendment and the self-hash was recomputed
then.

> **Post-audit correction (2 December 2026).** The 60-pair, nine-conflict
> counts below are the original run. A later label audit found that one of the
> nine source conflicts (case C3) does not reproduce on the current PR heads:
> the source label came from July-2026 heads and both PRs were force-pushed on
> 2026-08-04. Recomputing with that label corrected to clean gives 60 pairs and
> eight conflicts: embed AP 0.226 / AUC 0.540, fixed 0.167 / 0.466, learned
> 0.199 / 0.540. The paired embed-minus-fixed AUC becomes +0.073 (-0.019 to
> +0.202); the original +0.121 (0.009 to 0.264) no longer excludes zero. The
> retrieval result is unchanged. See
> [strict-cohort-label-audit-2026-12-02.md](strict-cohort-label-audit-2026-12-02.md).

## Question and model

Agenda item 1: does a compact non-generative encoder improve task-to-file
localization and downstream conflict overlap scoring over the fixed lexical
comparator and the retained 62-fit ranker? The model is SweRankEmbed-Small
(137M, bf16, local GPU), pinned at revision `745d2a06103a66d3cfa600aa52fc0d3523010daa`
with remote modeling code from Snowflake `snowflake-arctic-embed-m-long` at
`92d97331f1f4`; all file hashes are in `models/SweRankEmbed-Small-745d2a06-pin.json`.
The license is CC-BY-NC-4.0 (local noncommercial research use). The encoder is
trained on issue-localization data from public Python repositories; that
training overlap with cohort repositories is not checkable and is recorded as
an exposure caveat, softened by the cohort being 58/60 repositories
non-Python-dominant (mean Python file share 0.035).

Documents are `relative_path + "\n" + first 4000 chars` per eligible snapshot
file, 512-token truncation, the model card query prefix, CLS pooling,
L2-normalized dot product. Embeddings were computed once (98,262 files across
60 pinned tars, 1382 s on the GPU, 150 MB fp16 cache keyed by model revision +
snapshot digest + path list) and every score derives from the frozen cache.

## Cohort and comparators

Identical to the post-gate run: 60 strict pairs in 60 repositories, 9
conflicts, prevalence 0.15; pinned input hashes verified; zero fit/check
overlap; sealed IDs never materialized. Four comparators on the same rows and
target definition (top-5 intersection count):

- `swerank_embed`: encoder top-5 overlap (zero-shot, no fitting on anything).
- `fixed_lexical`: character TF-IDF path ranker, unchanged.
- `learned_62fit`: the retained external ranker coefficients, frozen by hash.
- `blend_swerank_lexical`: equal-weight sum of embed and fixed counts.

A regression guard reproduced the post-gate checkpoint's fixed and learned
AP and AUC to reported precision before any embed metric was read. The
guard's first version enforced only the AP half of its declared constant
table; a later review caught this, the AUC check was added, and a full re-run
confirmed all four constants pass (worst deviation 4.7e-4 against the 5e-4
tolerance) with every metric identical.

## Results

All intervals are repository-grouped paired bootstrap, 2000 draws, seed
20261206.

| Comparator | AP (95% CI) | ROC AUC (95% CI) | Top-20% hits of 12 | Top-20% precision / recall |
| --- | ---: | ---: | ---: | ---: |
| swerank_embed | 0.237 (0.083 to 0.524) | 0.566 (0.365 to 0.777) | 2.20 | 0.183 / 0.244 |
| fixed_lexical | 0.176 (0.081 to 0.397) | 0.446 (0.274 to 0.656) | 2.00 | 0.167 / 0.222 |
| learned_62fit | 0.204 (0.085 to 0.450) | 0.532 (0.315 to 0.748) | 2.55 | 0.212 / 0.283 |
| blend embed+lexical | 0.208 (0.076 to 0.484) | 0.497 (0.283 to 0.721) | 2.00 | 0.167 / 0.222 |

Paired differences (embed minus comparator): AP +0.061 (-0.035 to +0.235,
bootstrap share 0.822) vs fixed; AP +0.033 (-0.147 to +0.274, share 0.610) vs
learned. AUC +0.121 (0.009 to 0.264, share 0.983) vs fixed - the only interval
excluding zero in this run; AUC +0.035 (-0.178 to +0.238, share 0.635) vs
learned. Blend
minus fixed: AP +0.031 (-0.013 to +0.179). The predeclared primary readout
(paired AP) does not separate the encoder from the fixed comparator; the AUC
difference does, at point-estimate level, with 9 conflicts.

### Task-to-file retrieval (agenda item 1's localization question)

Targets are the actual changed paths from the historical PR record restricted
to the pinned pre-coding tree; added files are excluded from denominators as
unknowable from the tree (mean 1.43 added files per task side). 105 usable
task sides; 15 sides had no in-tree target and are recorded as attrition.
Recall at k, task-level bootstrap intervals:

| Comparator | Recall@5 | Recall@10 | Recall@20 |
| --- | ---: | ---: | ---: |
| swerank_embed | 0.376 (0.299 to 0.459) | 0.489 (0.405 to 0.576) | 0.584 (0.501 to 0.665) |
| fixed_lexical | 0.208 (0.145 to 0.275) | 0.295 (0.223 to 0.368) | 0.415 (0.324 to 0.503) |
| learned_62fit | 0.152 (0.094 to 0.212) | 0.205 (0.142 to 0.272) | 0.296 (0.215 to 0.378) |

Paired recall@5, embed minus fixed: +0.168 (0.107 to 0.236), bootstrap share
1.000 - the encoder ranks the actual changed files into the top five more
often than the lexical ranker on every resample. The learned 62-fit ranker is
below fixed lexical on this cohort (paired -0.056, -0.125 to +0.011).

## Runtime

Warm per-pair (cache hit) p50 0.462 s, p95 4.141 s, max 8.742 s for the
encoder plus both query embeddings; comparator-only per-pair p50 0.252 s,
p95 3.603 s. Cold path inventory 16.4 s total across the 60 snapshots (the
one-time embed phase ran 1382 s wall, about 23 s per snapshot). Peak RSS
1,904,056 KB, one process, one BLAS thread, CUDA bf16 with at most 0.83 GB
VRAM. Metric blocks are identical across all three complete score runs
(2026-12-02 22:39, 23:13 and the post-guard-fix re-run); per-pair timing
fields are the only run-to-run variation. The prior learned ranker's warm p95
was 7.82 s; the encoder adds query-embedding latency (~50 ms warm) on top of
an already-cached tree and is faster end to end than the prior learned scorer
because it skips the 18-feature construction.

## Interpretation and limits

- The encoder improves actual file localization substantially and conflict
  overlap scoring modestly on this development cohort. With 9 conflicts, the
  AP interval includes zero; this is not a demonstrated downstream gain. The
  post-audit correction at the top removes the only AUC interval that excluded
  zero after one non-reproducing label is corrected.
- Exposure boundary: the predictor itself runs as a local non-generative
  encoder plus fixed comparators; no LLM, API or agent-generated text enters
  any score. The authoring agent did see aggregate results while writing the
  code, which is inherent to agent-run research; the protocol, cohort hashes
  and comparator constants were committed before any complete scored run, and
  the guard reproduces the earlier post-gate checkpoint values exactly, so
  the cohort and comparator definitions were not adjusted around outcomes.
  (The guard originally enforced only its AP constants; a later review found
  the AUC check unenforced, and the completed re-run passes all four.)
- The 64/32 quarantined stage is excluded by the runner
  (`scripts/experiment_swerank_embed_dev.py`, fit/check overlap guards during
  cohort assembly, hard failure on sealed-ID appearance and on strict-count
  change), and those guards are exercised in `tests/test_prestart_learned.py`.
  The sealed holdout was never opened.
- The external check (`swerank-embed-external-check-result.json`) replicates
  the retrieval gain out of cohort: 31 retained check rows in 31
  repository-disjoint Python repos, pinned trees verified by git tree OID,
  zero attrition, 3 missing files across 2 tasks counted as path-only
  targets. Recall@5: embed 0.617 (0.501 to 0.729), learned 0.495
  (0.384 to 0.613), fixed 0.363 (0.236 to 0.496); paired embed minus fixed
  +0.254 (0.143 to 0.379), bootstrap share 1.000. Learned full-depth
  recall@10 is 0.708 (0.593 to 0.814) and recall@20 0.853 (0.765 to 0.930);
  the first run mistakenly truncated the learned ranking at depth 5 so its
  @10/@20 duplicated @5, corrected by re-run on 2026-12-02 with recall@5 and
  every embed and fixed value bit-identical. No fit or tuning touched
  the check rows. This check fetches the 31 pinned repositories shallowly
  over the network by design (48 s total, recorded in the result JSON);
  all model inference is local. Exposure caveat: SweRankEmbed's Python
  issue-localization training data may overlap these public repos and is not
  checkable, so this is development evidence with recorded exposure risk, not
  a clean external benchmark. Per-row scores stay in
  `/home/satyal/collisionguard-private/swerank-external-check-20261202/`.
- The 2-repository Python-dominant slice has 0 conflicts; no slice claim is
  possible (reported as null AP in the JSON).
- Nine conflicts is below a confident-claim support gate. No dispatch or
  product benefit follows. The oracle diagnostic
  ([oracle-file-overlap-dev-results.md](oracle-file-overlap-dev-results.md))
  shows the shared-file-overlap signal itself saturates on this cohort.
- Per-row scores stay in the private score file
  (`swerank-embed-dev-scores.json`, SHA-256
  `3d274a41e6b526400aa74f041323b491e06bc4a38cc858bc81ba0bb925eca7dc`, mode
  0600; the hash differs from the first run's file only in per-pair timing
  fields, all scores identical); this document carries aggregates only.

## Reproduction

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python scripts/experiment_swerank_embed_dev.py \
  --phase embed --authorize-run   # then --phase score
.venv/bin/python -m pytest tests/test_swerank_embed_dev.py -q
```

Model weights stay in the gitignored `models/SweRankEmbed-Small-745d2a06/`;
the pin JSON records every file hash.
