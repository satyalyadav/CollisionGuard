# Predeclared attrition and provenance amendment for the external full-tree ranker

Date: 2026-12-02, before any task statement, changed path or check outcome was
read by this worker. Base commit: `67c52e9626eaf5d14b7969b4fa30f06e654f7cb8`.

## Why this amendment exists

The private acquisition stage was frozen at
`/home/satyal/collisionguard-private/aux-swerebench-dev-20261202`. Its tree
phase ended at the original deadline budget with 93 of 96 assigned trees
verified. Three assigned rows failed pinned base identity verification. By
role, 62 fit rows and 31 check rows have complete trees; 2 fit rows and 1 check
row failed. The worker made no retry and no replacement.

The frozen tree checkpoint is:

| Item | Value |
| --- | --- |
| Manifest SHA-256 | `0d60b980f9b89a91c28548791274ebebfc1ae5bcc67993effcb35118727c8592` |
| Staged JSONL SHA-256 | `02f28a8a72b4ad0b324f7d0382845bcf7b3c16d584891e5344ada2d0ed0ac93d` |
| Checkpoint SHA-256 | `4ea035d05496bfb1088161cf8a9d0e0136a9104da8a99d97e096530b88610054` |
| Requests including prior | 197 of 200 |
| Response bytes including prior | 4,155,806 of 67,108,864 |
| Complete trees | 93 (62 fit, 31 check) |
| Identity failures | 3 (2 fit, 1 check) |
| Prompt or patch values read | false |

At this point the worker has not read any prompt, patch, reference changed path
or check outcome. The amendment is therefore predeclared.

## Duplicate process discovered and stopped

At about 02:47 UTC a second process, `acquire_stage.py`, started from the same
private directory with a fresh budget of 14 prior requests. That script
re-resolves and re-fetches every tree. It reached 107 requests in its own
counter, which is 93 new requests beyond the frozen 197, for a cumulative 290
requests. The frozen stage cap is 200 cumulative requests. The worker stopped
the duplicate at that point and preserved its `acquire-checkpoint.json` as
failure evidence. The duplicate never reached its prompt phase.

The retained stage is the frozen tree checkpoint listed above. Its 197 requests
are within the cap. The duplicate's requests are not part of the retained stage
and none of its output is used.

## Amendment A1: attrition-tolerant split

The assigned denominator stays 64 fit and 32 check repositories. The usable
denominator is 62 fit and 31 check. No row is imputed, replaced, retried or
borrowed from another cohort.

The external fit uses every usable assigned fit row. The external check uses
every usable assigned check row. The stage-2 gate keeps its frozen rule:
conditional in-tree recall delta must be positive with a paired interval low
above zero on at least 16 check tasks, and the all-reference recall delta point
estimate must be nonnegative. The gate is evaluated only on the 31 usable check
rows. If fewer than 16 check rows have an in-tree reference, the gate cannot
pass and no stage 2 is attempted.

This amendment does not relax the comparator, the top-5 budget, the features,
the fit hyperparameters or the gate. It changes only the accepted row counts,
from exact 64/32 to assigned 64/32 with recorded attrition.

## Amendment A2: acquisition-to-ranker field mapping

The acquisition schema is `collisionguard-aux-swe-rebench-manifest-v1`. The
ranker schema is `aux-swerebench-dev-manifest-v1`. The adapter verifies the
frozen selection, protocol, exclusion set, checkpoint and staged JSONL
digests, then maps fields as follows.

| Ranker field | Acquisition field |
| --- | --- |
| `task_id` | `instance_id` |
| `split` | `fit` for role `fit`, `check` for role `task_localization_check` |
| `repo` | `repo` |
| `base_commit` | `base_commit` |
| `tree_paths` | sorted `blob_paths` from the complete recursive tree |
| `tree_sha256` | `sha256("\n".join(sorted(blob_paths)))` |
| `task_text` | `prompt` (`problem_statement`) |
| `changed_paths` | parsed `diff --git a/...` headers from the reference patch |
| `language` | acquisition `language`, else the most common source suffix |

The acquisition field named `tree_sha256` is the Git tree object id, not the
ranker inventory digest. The adapter pins both the Git tree id and the
canonical-JSON digest of sorted blob paths (`blob_paths_sha256`), and writes the
frozen ranker digest as the derived `tree_sha256`. The adapter rejects a row
whose tree inventory, digest, role, repository, base commit or prompt is
missing or inconsistent. It never fills a missing row.

The reference patch is read only to extract changed paths and boolean prompt
review flags. Raw patch bytes are discarded. Changed paths are supervision for
per-task localization, never pair conflict labels.

## Amendment A3: no new network access

The remaining prompt and changed-path materialization reads only the two pinned
local Parquet files. It makes no GitHub request. No sealed, locked, pilot or
natural-cohort label is read. No solver or LLM call is made.

## What would stop the run

The external comparison is not run if the adapter finds any of the following:
a changed acquisition manifest or staged hash, a changed selection, protocol or
exclusion hash, a missing prompt, a missing or invalid tree inventory, an
unusable reference patch, a repository overlap, or fewer than 16 usable check
rows with an in-tree reference. In that case the result is the reproducible
partial with attrition counts, not a fitted model or a gate decision.
