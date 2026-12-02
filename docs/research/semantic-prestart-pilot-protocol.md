# Pre-start semantic embedding pilot protocol

Status: preparation only. This protocol is frozen in the commit that adds this
file. No real cohort rows, labels, or archives were read for this implementation.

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

The project does not declare ONNX Runtime or Hugging Face Tokenizers. Neither
`onnxruntime` nor `tokenizers` is installed in the inspected Python 3.12.3
environment; NumPy is present. The fixture tests inject a synthetic tokenizer
and session, so they do not claim model-backed inference or timing. A later
coordinator run needs a local CPU `onnxruntime`, `tokenizers`, and NumPy in its
existing environment. This change adds no package or lockfile entries.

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

The exact model-backed smoke remains outstanding. In an existing environment
with the three runtime packages, run `load_offline_encoder(MODEL_STAGE / "model")`
on two synthetic task strings, then record cold and warm timings before any
cohort evaluation. If those packages are absent, stop without installing them.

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
5. One primary model: class-balanced L2 logistic regression, `C=0.1`, on the
   22 unchanged scalars plus `semantic_cosine`. Standardization and model fit
   use training rows only. The encoder and all 384 model weights remain fixed.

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

For each candidate report OOF average precision, prevalence, AP minus
prevalence, ROC AUC, and fold-wise AP and prevalence. Compare the primary with
the fixed path overlap and lexical cosine on the same rows. Use a paired
repository-cluster bootstrap with 2,000 resamples and seed `20261201` for AP
differences. Report the AP difference interval and the fraction of resamples
favoring the primary.

At a tie-aware 20 percent flag budget, report expected conflicts flagged,
precision, and recall. Give the paired capture difference against fixed path
overlap. Keep the prior practical gates: at least 90 percent feature coverage,
cold p95 at most 15 seconds, warm p95 at most 1 second, one process and one
CPU thread. Timing must include archive hashing/extraction/indexing when cold,
and must be measured on a single CPU worker. If the local runtime is missing or
the cold p95 exceeds 15 seconds, stop and report the blocker.

The prior support gate remains 25 conflicts across 20 positive repositories.
Development results are for selection only. Report a null or negative result
without changing this protocol. Do not read, score, or use sealed labels.

## Preparation checks

The fixture tests cover masked mean pooling, 384-value unit normalization,
symmetric cosine, fixed truncation, oversized text rejection, malformed output,
and required ONNX input names. They do not load the real model or touch cohort
data. Run only the focused fixture test during this preparation stage:

```sh
python3 -m unittest discover -s tests -p 'test_semantic_prestart_embedding.py' -v
```

No real-data training, archive indexing, or model timing is part of this stage.
