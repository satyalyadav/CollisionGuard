# Addendum: excluded 64/32 acquisition stage

Date: 2026-12-02, after the predeclared amendment was committed and after the
62/31 prompt materialization. This addendum records a later acquisition
artifact and why the retained analysis does not use it. It does not change the
predeclared fit, check, gate or attrition rule.

## The later stage

The other acquisition worker wrote a separate 64/32 stage after the retained
tree checkpoint:

| Item | SHA-256 |
| --- | --- |
| `stage-rows.jsonl` | `9d9b6c6a4b89cff927d55002294f4893475574746b640f2f906a27b19e92340a` |
| `stage-manifest.json` | `c12af1eb90e246d947eba9ae98c0460a00f2c74a90512b61be2eb35dfdf2b026` |

That stage's own `acquire-summary.json` records:

- 299 requests including prior
- planned request cap 200
- effective request cap 320
- 3 renamed repositories
- a cap deviation reason stating that resume attempts re-fetched already
  verified trees

The frozen protocol allowed 200 cumulative requests, no cap extension and no
replacement selection. The 299-request stage is a unilateral cap extension and
a renamed-repository deviation. It is not a valid resume under the original
protocol.

## Decision

The worker excludes that stage and the frozen-runner result produced from it.
The excluded result is preserved privately as `invalid-64-32-run-result.json`
with SHA-256
`e55a67bdd21640bffba0ace3f8df15ac20c3f37dea7f4a9cf55ba6e8b6ff3ee6`.

The retained analysis uses only the 197-request tree checkpoint and the local
prompt materialization described in the predeclared amendment. Its usable rows
are 62 fit and 31 check out of 64 and 32 assigned. No result from the
299-request stage is committed or used for any gate decision.

An earlier duplicate `acquire_stage.py` process was also stopped at its own
107-request counter, 93 new requests beyond the retained 197. That breach and
the retained stage are recorded in the predeclared amendment.
