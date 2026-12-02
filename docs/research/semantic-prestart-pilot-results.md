# Semantic pre-start embedding pilot results

One fixed development evaluation completed under the protocol frozen in commit
`1210a2388`. The runner reused the safe cohort and feature code from
`139e50928`. It scored only the fixed 90-pair main cohort and reported the
predefined 60-pair strict subset. Sealed test IDs were excluded before feature
and label access. No cohort rows, scores, features, task text, repository names,
or archive paths are included in the [aggregate output](../../data/natural-cohort-2026-11/semantic-prestart-embedding-results.json).

## Coverage

Of 526 development IDs, 333 had ready snapshots and 144 had two distinct task
texts. The fixed archive-backed main cohort contained 90 pairs in 90
repositories, including 15 conflicts. Eligibility attrition was 193 without a
ready snapshot, 239 without both issue texts, and 4 identical-text pairs. The
strict timing subset contains 60 pairs and 9 conflicts. Semantic features were
available for all 90 main rows and all 60 strict rows.

## Pooled results

Average precision (AP) intervals and AP-minus-prevalence intervals use 2,000
repository-cluster bootstrap draws with seed `20261201`. The five-fold
prevalence score is the prespecified training-fold diagnostic; fixed lexical,
path, blend, and dense scores use the prior fold assignment.
The strict-subset metric intervals used 1,999 valid draws after one
single-class resample was skipped; the main-cohort intervals used all 2,000.

| Cohort | Candidate | AP (95% cluster interval) | ROC AUC | AP minus prevalence (95% interval) |
| --- | --- | ---: | ---: | ---: |
| Main 90 | Training-fold prevalence | 0.1481 (0.0889, 0.2242) | 0.3720 | -0.0185 (-0.0257, 0.0036) |
| Main 90 | Fixed lexical TF-IDF cosine | 0.2324 (0.1285, 0.4378) | 0.5947 | 0.0657 (-0.0019, 0.2569) |
| Main 90 | Fixed top-five path overlap | 0.2909 (0.1262, 0.5056) | 0.5747 | 0.1243 (-0.0040, 0.3294) |
| Main 90 | Fixed lexical/path blend | 0.2664 (0.1279, 0.4535) | 0.6124 | 0.0997 (0.0032, 0.2680) |
| Main 90 | Matched dense path logistic | 0.1484 (0.0856, 0.2894) | 0.3911 | -0.0183 (-0.0491, 0.0973) |
| Main 90 | Dense semantic plus path logistic | 0.1440 (0.0838, 0.2786) | 0.3796 | -0.0226 (-0.0507, 0.0845) |
| Strict 60 | Training-fold prevalence | 0.1374 (0.0667, 0.2502) | 0.4085 | -0.0126 (-0.0212, 0.0625) |
| Strict 60 | Fixed lexical TF-IDF cosine | 0.2582 (0.1128, 0.5590) | 0.6427 | 0.1082 (0.0125, 0.3932) |
| Strict 60 | Fixed top-five path overlap | 0.3044 (0.0856, 0.5868) | 0.4858 | 0.1544 (-0.0201, 0.4519) |
| Strict 60 | Fixed lexical/path blend | 0.2771 (0.0916, 0.5321) | 0.5490 | 0.1271 (-0.0109, 0.3849) |
| Strict 60 | Matched dense path logistic | 0.1533 (0.0671, 0.3798) | 0.3900 | 0.0033 (-0.0410, 0.2195) |
| Strict 60 | Dense semantic plus path logistic | 0.1516 (0.0657, 0.3798) | 0.3791 | 0.0016 (-0.0433, 0.2185) |

Adding semantic cosine did not improve the matched dense model: its AP
difference was -0.0044 on the main cohort and -0.0018 on the strict subset.
The fixed path score and lexical/path blend ranked higher on the main cohort.
The lexical score and path score ranked higher on the strict subset. The
aggregate contains the paired intervals and ROC AUC comparisons for every
prespecified comparator.

| Cohort | Comparator | Paired AP difference (95% interval) | Resamples favoring semantic | Paired AUC difference (95% interval) | Paired expected conflicts at 20% (95% interval) |
| --- | --- | ---: | ---: | ---: | ---: |
| Main 90 | Matched dense path | -0.0044 (-0.0183, 0.0009) | 6.0% | -0.0116 (-0.0297, 0.0070) | 0.0 (-2.0, 0.0) |
| Main 90 | Path overlap | -0.1469 (-0.3435, 0.0290) | 6.2% | -0.1951 (-0.4164, 0.0487) | -2.0 (-6.0, 2.0) |
| Main 90 | Lexical cosine | -0.0883 (-0.2633, 0.0119) | 3.8% | -0.2151 (-0.4130, -0.0169) | -3.0 (-7.0, 1.0) |
| Main 90 | Fixed blend | -0.1224 (-0.2860, 0.0287) | 6.5% | -0.2329 (-0.4188, -0.0355) | -1.0 (-6.0, 3.0) |
| Strict 60 | Matched dense path | -0.0018 (-0.0090, 0.0061) | 29.6% | -0.0109 (-0.0483, 0.0280) | 0.0 (0.0, 0.0) |
| Strict 60 | Path overlap | -0.1529 (-0.4336, 0.1602) | 18.4% | -0.1068 (-0.4206, 0.2401) | -1.0 (-4.0, 2.0) |
| Strict 60 | Lexical cosine | -0.1066 (-0.3490, 0.0569) | 8.3% | -0.2636 (-0.4520, -0.0815) | -3.0 (-5.0, 0.0) |
| Strict 60 | Fixed blend | -0.1256 (-0.3743, 0.1503) | 19.1% | -0.1699 (-0.4248, 0.1024) | -1.0 (-5.0, 2.0) |

At the tie-aware 20% flag budget, the semantic model captured an expected 2 of
15 main-cohort conflicts (precision 0.111, recall 0.133), compared with 2 for
the matched dense model, 4 for path overlap, 5 for lexical cosine, and 3 for
the fixed blend. In the strict subset it captured 1 of 9 conflicts (precision
0.083, recall 0.111), compared with 1 for the matched model, 2 for path
overlap, 4 for lexical cosine, and 2 for the blend. Equal-score random
selection expects 3 conflicts on the main cohort and 1.8 on the strict subset.

Fold prevalences differed across the five main test folds: 0.222, 0.056, 0.222,
0.111, and 0.222. The aggregate reports AP and AUC for every fixed candidate
within each main and strict fold; the primary and matched dense fold results
are summarized below.

| Fold | Main prevalence | Semantic AP / AUC | Matched AP / AUC | Strict n / prevalence | Strict semantic AP / AUC | Strict matched AP / AUC |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.222 | 0.204 / 0.268 | 0.204 / 0.268 | 13 / 0.231 | 0.317 / 0.400 | 0.317 / 0.400 |
| 1 | 0.056 | 0.071 / 0.235 | 0.077 / 0.294 | 10 / 0.100 | 0.125 / 0.222 | 0.143 / 0.333 |
| 2 | 0.222 | 0.236 / 0.339 | 0.242 / 0.375 | 12 / 0.167 | 0.167 / 0.250 | 0.183 / 0.350 |
| 3 | 0.111 | 0.134 / 0.406 | 0.138 / 0.406 | 13 / 0.077 | 0.091 / 0.167 | 0.083 / 0.083 |
| 4 | 0.222 | 0.308 / 0.482 | 0.308 / 0.482 | 12 / 0.167 | 0.267 / 0.600 | 0.267 / 0.600 |

## Runtime and reproducibility

The pinned `sentence-transformers/all-MiniLM-L6-v2` ONNX model ran at revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41` through
`CPUExecutionProvider`, using one ONNX thread and 256-token truncation. Model
session load took 0.147 s. Semantic feature extraction over 90 pairs took
9.042 s. Archive indexing and path feature extraction took 86.271 s, including
85.332 s to index 143,532 source files.

For a deterministic 20-pair sample from the strict 60, fresh-index full-pair
latency had p50 0.639 s, p95 3.985 s, and maximum 13.410 s. Warm end-to-end
latency on the already indexed snapshots had p50 0.142 s, p95 0.202 s, and
maximum 0.241 s. Fresh-index timing includes archive hashing, extraction,
indexing, feature generation, and both dense scores. The operating-system file
cache may have been warm because the full localization pass preceded this
timing sample. The run took 230.403 s total, used one process and one BLAS
thread, and peaked at 400,016 KiB RSS. All prespecified runtime checks passed.

The environment used Python 3.13.13, ONNX Runtime 1.32.0, Tokenizers 0.23.3,
NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, and pinned flatbuffers 25.12.19
and protobuf 7.36.2. Runtime wheels and the 23.5 MB model/tokenizer remained in
the private temporary stage. The repository dependency files were unchanged.
The real-model synthetic smoke returned 384 values, truncated at 256 tokens,
and measured 0.067 s cold and 0.062 s warm p95 for the pair feature. The five
offline adapter fixture tests passed.

This is descriptive development evidence. It does not support adding semantic
cosine to the dense comparator for this cohort. No AP-gain, confidence
interval, or sample-size success threshold was applied, and no sealed result
was evaluated.
