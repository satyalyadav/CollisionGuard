# Pre-start semantic embedding pilot protocol

Status: pre-outcome amendment frozen in commit `1210a2388`. One fixed cohort
evaluation has since completed under this protocol; see the
[results report](semantic-prestart-pilot-results.md). At freeze time, no real
cohort rows, labels, or archives had been read for this semantic study.

## Question and scope

Test whether one fixed dense sentence-embedding cosine, added to the prior
archive-based path features, improves development-only ranking over the fixed
lexical cosine and path-overlap scores. This is a comparator study, not a
product promotion decision.

Reuse the exact frozen development cohort, path indexer, label guard, and fold
assignment from commit `313888bd3708becf2efe2935bf1bfeb909660ea5`. Do not create a
second cohort loader or archive indexer. The 90-pair main cohort remains the
direct comparison with the prior result. Report its already-defined strict
timing subset separately: both linked issues were created before the earlier
of the two pull request timestamps. That subset had 60 pairs and 9 conflicts
in the prior aggregate. Do not add pairs or change eligibility based on labels
or scores. The sealed split remains excluded before label access.

The prior run had 90 main pairs in 90 repositories, 15 conflicts, and prevalence
0.167. Its fixed top-five path-overlap score reached AP 0.291, the fixed
lexical TF-IDF cosine reached AP 0.232, and the hashed pair-text plus path
logistic reached AP 0.148. The last model did not beat either fixed comparator.
These are historical development results from the prior aggregate, not results
for the semantic model.

## Frozen encoder

Use the official `sentence-transformers/all-MiniLM-L6-v2` repository at commit
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. The pinned card identifies the
`sentence-transformers` author and Apache-2.0 license. It specifies 384
embedding dimensions, mean-token pooling, and a maximum sequence length of 256.
The CPU supports AVX2, so the selected quantized ONNX file is
`onnx/model_quint8_avx2.onnx` from the same pinned repository.

The adapter in `src/collisionguard/semantic_prestart_embedding.py` accepts the
two model files from a local directory only. It checks both SHA-256 values
before loading. It makes no network calls and does not enable remote code.
Tokenization truncates at 256 wordpieces including special tokens. Text over
20,000 characters is rejected. The adapter attention-mask mean-pools the
384-dimensional token output, L2-normalizes it, and returns the dot product of
the two normalized task embeddings as the symmetric `semantic_cosine` feature.
It runs the ONNX session through `CPUExecutionProvider` with one intra-op and
one inter-op thread.

The official card and its tokenizer settings were verified from this pinned
revision. The temporary mode-700 verification directory held only these nine
documented files. `hf cache verify` checked all nine local files against the
Hub metadata. The other 21 files in the repository were intentionally not
downloaded. The staged files totaled 23,525,204 bytes, below the 35 MiB cap.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `README.md` | 10,502 | `dcd602d2fd35c203a247304a06fec6654a12f7941b739f9221a064fe8dc3b7f0` |
| `onnx/model_quint8_avx2.onnx` | 23,046,789 | `b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21` |
| `tokenizer.json` | 466,247 | `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037` |
| `config.json` | 612 | `953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41` |
| `tokenizer_config.json` | 350 | `acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b` |
| `special_tokens_map.json` | 112 | `303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3` |
| `modules.json` | 349 | `84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf` |
| `sentence_bert_config.json` | 53 | `fc1993fde0a95c24ec6c022539d41cf6e2f7c9721e5415d6fb6897472a9cd4b7` |
| `1_Pooling/config.json` | 190 | `4be450dde3b0273bb9787637cfbd28fe04a7ba6ab9d36ac48e92b11e350ffc23` |

The project does not declare ONNX Runtime or Hugging Face Tokenizers. The
coordinator authorized a private mode-700 target for official PyPI wheels.
Python 3.13.13 uses existing cached NumPy 2.5.5, SciPy 1.18.1,
scikit-learn 1.9.1, Joblib 1.6.0, Narwhals 2.28.0, threadpoolctl 3.8.0, and
packaging 26.4 for the prior runner. No cached packages were copied or
installed. A pinned protobuf wheel and flatbuffers wheel were installed into
the private target for ONNX Runtime. The local tokenizer uses
`Tokenizer.from_file` and makes no Hub calls.

The pinned CPU runtime wheels and SHA-256 values are:

| Package | Wheel | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `onnxruntime==1.32.0` | `onnxruntime-1.32.0-cp313-cp313-manylinux_2_28_x86_64.whl` | 27,780,404 | `02ea12a28c069ea8510093d95a7f6ff8126bfd9fc5c0d3381c03b80fb2b424ba` |
| `tokenizers==0.23.3` | `tokenizers-0.23.3-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl` | 3,396,193 | `376851d22bcf9d650a5c3090bb83e6cf9e895fbf0595369fa4cd43c1f69b5f87` |
| `flatbuffers==25.12.19` | `flatbuffers-25.12.19-py2.py3-none-any.whl` | 26,661 | `7634f50c427838bb021c2d66a3d1168e9d199b0607e6329399f04846d42e20b4` |
| `protobuf==7.36.2` | `protobuf-7.36.2-py3-none-any.whl` | 179,806 | `bdb3a345d48db958e6ce1f18e508beb0cc981d64f24088427549c866cd039f1e` |

Wheels came from `https://pypi.org/simple`, were requested with
`--only-binary=:all: --no-deps`, and were SHA-256 checked against official PyPI
metadata. The Python 3.13 target contains 31,383,064 bytes. The bounded download
directory also contains the earlier CPython 3.12 runtime wheel; all downloaded
package wheels total 59,163,275 bytes, below 60 MiB. The experiment uses only
the CPython 3.13 runtime target. No source builds were used.

Pinned source: [official model card and repository files](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41).

To repeat the bounded file check in an environment that already has `hf`, use
a new private directory for `MODEL_STAGE`. This downloads only the nine listed
files, then verifies the staged files. It does not install an inference runtime:

```sh
mkdir -m 700 -p "$MODEL_STAGE/hf-home" "$MODEL_STAGE/model"
HF_HOME="$MODEL_STAGE/hf-home" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
  hf download sentence-transformers/all-MiniLM-L6-v2 \
  README.md onnx/model_quint8_avx2.onnx tokenizer.json config.json \
  tokenizer_config.json special_tokens_map.json modules.json \
  sentence_bert_config.json 1_Pooling/config.json \
  --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
  --local-dir "$MODEL_STAGE/model" --max-workers 1
HF_HOME="$MODEL_STAGE/hf-home" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
  hf cache verify sentence-transformers/all-MiniLM-L6-v2 \
  --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
  --local-dir "$MODEL_STAGE/model"
```

The synthetic smoke uses `load_offline_encoder(MODEL_STAGE / "model")` on two
non-cohort task strings after hash verification. It runs with no network calls.
The command is `python scripts/semantic_prestart_experiment.py smoke
--model-directory "$MODEL_STAGE/model"` in the private runtime environment.

The full runner reuses safe source from commit `139e50928` through
`--baseline-code-root`: the prior runner, `collisionguard` package,
`evaltools` modules, and prior protocol JSON. Stage those files in a private
source directory. Do not stage or load its model artifact, row-score artifact,
or previous results. Run the fixed evaluation once with a 20-minute deadline
and aggregate checkpoint under a mode-700 run directory:

```sh
timeout -k 10s 20m python scripts/semantic_prestart_experiment.py experiment \
  --baseline-code-root "$BASELINE_SOURCE" \
  --base-protocol "$BASELINE_SOURCE/prestart-learned-protocol.json" \
  --private-root "$PRIVATE_DATA" \
  --model-directory "$MODEL_STAGE/model" \
  --out "$RUN_DIR/aggregate.json" \
  --bootstrap 2000 --timing-sample 20 >"$RUN_DIR/run.log" 2>&1
```

## Prespecified comparisons

Reuse the earlier run's 22 path and text-localization scalars unchanged:

`shared_top1`, `shared_top3_share`, `shared_top5_share`,
`topk_weighted_overlap`, `top5_jaccard`, `candidate_jaccard`,
`best_shared_rank_inverse`, `shared_dir_share`, `deepest_shared_dir_depth`,
`log_explicit_a`, `log_explicit_b`, `explicit_shared`, `explicit_cross_hit`,
`localization_confidence`, `localization_margin`, `text_word_cosine`,
`text_jaccard`, `text_containment`, `length_ratio`, `log_length`,
`text_x_overlap`, and `explicit_shared_x_text`.

Evaluate these fixed candidates on the same out-of-fold rows:

1. Training-fold prevalence diagnostic.
2. Fixed fold-local word unigram/bigram TF-IDF cosine from the prior protocol.
3. Fixed top-five weighted path overlap from the prior archive ranker.
4. The prior fixed 0.5 lexical-cosine plus 0.5 path-overlap blend.
5. Primary model: class-balanced L2 logistic regression, `C=0.1`, on the 22
   unchanged scalars plus `semantic_cosine`.
6. Exactly one matched control: the same class-balanced L2 logistic regression,
   `C=0.1`, on those 22 scalars without `semantic_cosine`.

Standardization and fitting use training rows only. The two dense models use
the same folds, rows, path features, lexical transforms, and regularizer. The
encoder and all 384 model weights remain fixed.

Use the prior five repository-grouped folds and seed 0. Keep repositories,
repeated task titles, task pairs, and task families disjoint across train and
test, using the existing fold assertions. Compute preprocessing and scaling on
training folds only. Do not tune the embedding, token limit, feature list,
regularization, or score blend after seeing outcomes.

## Reporting and stop rules

Report eligibility and scoring coverage against all 526 development IDs, the
333 with ready snapshots, the 144 with two distinct task texts, the 90-pair
main cohort, and the 60-pair strict subset. Report any encoder failures as
attrition. Do not retry with a different model or expand the cohort to replace
failures.

For each candidate report pooled OOF average precision, prevalence, AP minus
prevalence, ROC AUC, and AP/AUC within each of the five test folds. Fold
prevalence accompanies the within-fold metrics to show when pooled fold score
offsets may affect ranking. Pooled OOF AP remains the primary metric. Do not
reselect candidates, change the metric, or use fold diagnostics as a substitute
for the pooled result. Report the same fold diagnostics for strict-subset rows
when a fold has eligible strict rows.

Compare the primary with the matched dense control, fixed path overlap, fixed
lexical cosine, and prior fixed blend on the same rows. Use a paired
repository-cluster bootstrap with 2,000 resamples and seed `20261201` for AP
and ROC AUC differences. Report each difference interval and the fraction of
resamples favoring the primary. Report AP minus prevalence with its paired
repository bootstrap interval.

At a tie-aware 20 percent flag budget, report expected conflicts flagged,
precision, and recall, plus the equal-score random-flag expectation. Give the
paired capture difference against the matched dense control, path overlap,
lexical cosine, and fixed blend. Report feature coverage and attrition without
applying a minimum sample-size threshold. Keep the prior efficiency checks:
cold p95 at most 15 seconds, warm p95 at most 1 second, one process, and one
CPU thread. Cold timing includes archive hashing,
extraction, indexing, feature generation, and pair scoring. Warm timing reuses
only an indexed snapshot and recomputes the remaining features and scores. If
the local runtime is missing or the cold p95 exceeds 15 seconds, report the
blocker without changing the model or expanding the cohort.

The user superseded the prior minimum AP-gain, confidence-interval, conflict
count, positive-repository, and sample-size gates. Report the estimates and
intervals without applying a success threshold. The 90-pair main cohort and its
60-pair strict subset remain fixed. Run exactly one development evaluation on
those rows. Do not score the text-only auxiliary cohort or another subset. The
development result is descriptive; report a null or negative result without
changing this protocol. Do not read, score, or use sealed labels.

## Preparation checks

The fixture tests cover masked mean pooling, 384-value unit normalization,
symmetric cosine, fixed truncation, oversized text rejection, malformed output,
and required ONNX input names. They do not touch cohort data. The actual pinned
ONNX model passed a synthetic CPU smoke on Python 3.13.13 with NumPy 2.5.5:
session load 0.291 s, first synthetic pair 0.067 s, and 10 warm pairs p50
0.063 s / p95 0.079 s. It returned a finite symmetric cosine, truncated a long
input to exactly 256 tokens, and returned 384 values. The selected provider was
`CPUExecutionProvider`. These timings are synthetic, not cohort inference
timings. Run the focused fixture test during this stage:

```sh
python3 -m unittest discover -s tests -p 'test_semantic_prestart_embedding.py' -v
```

The runner reports archive and feature extraction cost, cold end-to-end
latency, warm end-to-end latency, and aggregate coverage. It writes only the
aggregate checkpoint. Do not commit row-level scores, features, task text,
identifiers, archives, or weights.
