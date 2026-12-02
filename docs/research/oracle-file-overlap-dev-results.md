# Common-base oracle file-overlap diagnostic

Status, 2 December 2026: exploratory development evidence, not confirmatory.
Protocol `data/natural-cohort-2026-11/oracle-file-overlap-dev-protocol.json`
(SHA-256 `7640597d7a3748db...`) was committed before the run. Historical PR
changed-file metadata is used only as offline diagnostic supervision to bound
what perfect file-localization could achieve; it is never a deployable input.

> **Post-audit correction (2 December 2026).** The 4-of-9 "any shared path"
> count below is not a conflict-path count. The five zero-shared conflicts are
> C1, C3, C4, C5 and C7; three (C1, C5, C7) have the conflict path in the other
> head's effective pair-base diff but not in its task diff, C4 is a
> rename/path-migration case with no common base, and C3 is a stale-head false
> positive. Only 2 of 9 conflicts (C6, C9) have the actual conflict path in
> both task diffs, and only one (C9) is a verified independent task-task
> conflict. With C3 corrected to clean, the 53-pair oracle has eight
> conflicts: Jaccard AP/AUC 0.228/0.574, embed 0.239/0.536. The original claim
> that localization is not the binding constraint is not supported by this
> cohort; the labels include non-task branch-state conflicts. See
> [strict-cohort-label-audit-2026-12-02.md](strict-cohort-label-audit-2026-12-02.md).

## Question

Agenda item 2: when two tasks share a genuinely pinned common base, does
finer edit-region or operation-type information separate conflicts better
than actual file overlap? If perfect file overlap already fails, no
localization ranker can succeed on this cohort.

## Cohort and scores

The same strict 60-pair development cohort as the SweRankEmbed benchmark.
Attrition: 7 pairs dropped because the historical record lists no changed
files on one side (`empty_changed_files`); 53 pairs in 53 repositories
remain, 9 conflicts, prevalence 0.170. Four fixed oracle scores from the
recorded per-side file lists (`path`, `status`, `additions`, `deletions`):

- `oracle_file_jaccard`: |shared| / |union| of actual changed paths.
- `oracle_both_modify`: count of shared paths modified on both sides.
- `oracle_add_add`: count of shared paths added on both sides.
- `oracle_churn_shared`: saturating churn-weighted shared mass (cap 50
  changed lines per side), no fitted parameters.

Comparators are the dev benchmark's per-pair scores on the same 53 rows
(restricted to rows present in both runs): `embed` AP 0.252 / AUC 0.564,
`learned` 0.236 / 0.540, `fixed` 0.204 / 0.439, `blend` 0.222 / 0.495.

## Result

| Score | AP | ROC AUC |
| --- | ---: | ---: |
| oracle_file_jaccard | 0.230 | 0.543 |
| oracle_both_modify | 0.205 | 0.563 |
| oracle_add_add | 0.170 | 0.489 |
| oracle_churn_shared | 0.241 | 0.543 |
| embed (same rows) | 0.252 | 0.564 |
| learned (same rows) | 0.236 | 0.540 |
| fixed (same rows) | 0.204 | 0.439 |

Ceiling readout: only 4 of 9 conflicts share any actual changed path, while
15 of 44 clean pairs do. Operation mix on shared paths: 20
modified|modified and 1 added|added on clean pairs, 6 modified|modified and
no added|added on conflict pairs - the operation mixture is nearly identical
across labels. All paired oracle-minus-predictor differences have intervals
that cross zero (largest point estimate +0.124 AUC for both-modify minus
fixed, -0.158 to +0.401; Jaccard minus fixed is +0.104, -0.156 to +0.344).

## Interpretation

The oracle is not the bottleneck. Even with perfect knowledge of both tasks'
changed-file sets, file overlap barely separates conflicts here, and
operation-type or churn refinement adds nothing. The zero-shot encoder score
matches or exceeds every oracle variant on the matched rows. Together with
the retrieval result (recall@5 0.376 embed vs 0.208 lexical), the failure
mode is upstream of ranking quality: in most conflict pairs the two tasks
edit disjoint files, so better file localization cannot raise the overlap
score. Any next hypothesis must carry signal beyond shared-file overlap
(dependency or import-graph coupling, historical co-change patterns, or
task-text relations), not a better ranker of the same signal. The post-audit
correction at the top qualifies this: the disjoint-file conflicts are not
independent task-task conflicts, so this cohort does not establish that
localization is the wrong signal.

A post-hoc descriptive slice, run after the predeclared readout and not part
of its protocol: restricted to the 19 pairs sharing at least one changed
path (4 conflicts, prevalence 0.211), perfect oracle Jaccard scores AUC 0.442
and churn-weighted mass AUC 0.442 - at or below chance even where overlap
exists - while the encoder reaches AUC 0.483 and the learned 62-fit ranker
0.617 on the same subset. Conflict pairs share at most 3 changed paths
(five of nine share none); the overlap magnitude does not distinguish
conflicts from clean co-edits. This slice was not predeclared, uses the same
9 conflicts, and supports no interval claims; it is recorded because it
directly motivated the item-3 decision not to refit the external ranker on
its 62 fit rows: a supervised ranker of the same overlap signal has little
headroom when the oracle over that signal is at chance within the sharing
subset.

## Limits

Nine conflicts after attrition; wide intervals throughout; PR-record file
lists are GitHub's view, not replayed git output; the changed-path target
definition truncates any conflict outside recorded paths. The 7 dropped pairs
are recorded in the private rows file, never replaced. Sealed holdout
untouched.
