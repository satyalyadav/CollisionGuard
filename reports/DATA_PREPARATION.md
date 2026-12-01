# Development dataset preparation: validated metadata design

## Decision

A metadata-only **prototype manifest validator** and invented-fixture tests are implemented. The requested private outcome exporter is **not implemented**: the available prospective ledger API reads and parses every row before filtering by pair, and this repository does not supply an authenticated, complete prospective test-group registry or a rule establishing that a particular ledger contains development records only. Reading a mixed ledger could inspect sealed labels before the exporter rejects them. The user explicitly required stopping at a validated design when a security or split-policy decision is unresolved. No real candidate metadata, recorder ledger, sealed outcomes, agent output, or private data was read during this implementation.

The validator checks internal consistency against a caller-supplied test-group registry; it cannot authenticate that registry, establish its completeness, prove a real freeze occurred before execution, verify the referenced evidence or authorize production export. **A passing manifest is not sufficient evidence of eligibility and must not be used as an approval to read or export outcomes.**

## Existing utilities

- `src/evaltools/splits.py` provides repository/task/family connected-group assignment and `assert_no_leakage` between sets. It expects normalized record-shaped inputs, supports one family per row, and does not maintain an authoritative frozen split registry, canonicalize repository aliases/forks, or isolate ledger access. The prototype reuses its leakage assertion for repository and task checks, and separately checks both task family IDs and all caller-supplied reserved tasks.
- `src/evaltools/schema.py` normalizes evaluation records and labels; it is not a candidate manifest or evidence verifier. Existing controlled table builders validate their particular frozen plans and digests, but they do not define a prospective, development-only export.
- `scripts/harvest_prospective_pairs.py` records immutable-style freeze/start/head or patch events and replay results. Its `_locked_ledger` opens and parses the entire JSONL ledger and checks row hashes, not a prevalidated development-only partition. Row and event hashes detect drift but are not authenticated signatures and do not prove chronology or isolation. The recorder preserves both qualified and unqualified statuses, and permits later contradictory replay evidence; an export cannot safely trust a single arbitrary row.

## Proposed schema and validation

`src/evaltools/development_manifest.py` defines `collisionguard-development-manifest-proposal-v1`. It is an in-memory library function, not a CLI or a file loader. Strict keys reject unexpected fields, including outcomes. Its proposed structure is:

| Level | Required fields |
| --- | --- |
| Manifest | `schema`, `split_registry_sha256`, nonempty `pairs`, `manifest_sha256` |
| Pair | `pair_id`, `repo`, `split` (`development`), full `base_commit`, exactly two `tasks`, `eligibility` (`eligible` or `excluded`), `exclusion_reason`, `freeze_sha256`, timezone-aware nonfuture `frozen_at`, `source_evidence_ref`, `source_evidence_sha256` |
| Each task | `task_id`, `family_id`, full `base_commit`, `brief_ref`, `brief_sha256` |
| Separate reserved group metadata | list of `{repo, task_ids, family_ids}` containing no outcomes or task text; passed separately by the caller |

References are canonical relative POSIX paths. Pair and task IDs must be unique in the candidate manifest; task bases must match their pair base; required hashes and commit IDs must have correct lowercase hexadecimal lengths. Eligible pairs must have a null exclusion reason; excluded pairs require a nonempty reason. The validator checks repository identifiers case-insensitively and task/family IDs exactly against the provided held-out metadata, and rejects overlap. It checks both excluded and eligible candidate rows so exclusion cannot conceal a cross-split group. The registry digest binds the supplied metadata list; the manifest digest covers all manifest fields except `manifest_sha256`, using sorted compact ASCII-escaped JSON and SHA-256. These hashes are integrity checks **only**, not independent authentication.

The design deliberately accepts no label, patch, changed-path field, ledger path, or task text and does no file or network I/O. It rejects absent or malformed provenance **metadata**, not forged, missing-on-disk, stale or chronologically false evidence. `source_evidence_ref` and `brief_ref` have not been resolved or hashed. The registry can even be an internally consistent empty list; only an independently authorized authority can establish whether it is complete. Explicit IDs also cannot detect different IDs for the same task, repository aliases, forks or related families. The frozen manifest must be authenticated and compared with the complete project split inventory and recorder evidence before any real use. These are design limits, not validated guarantees.

## Export design and blockers

A future private exporter should, only after an approved access boundary exists:

1. Authenticate a frozen manifest and an authoritative development-versus-held-out group registry without opening outcome records. Apply repository alias/fork and task/family mappings, including connected components and repeated task variants. Reject unknown or unverifiable group membership; do not treat an incomplete registry as evidence of disjointness.
2. Open only an independently authorized **development-only** ledger after verifying its provenance and binding to that manifest. Team must decide how exclusivity is guaranteed before the ledger is read—for example, physically separated per-split ledgers with authenticated pre-execution membership, access controls and trusted metadata. A caller-supplied filename, list of IDs, or post-read filter alone cannot establish that no sealed labels were inspected. Do not call `_locked_ledger` on a mixed or unknown ledger.
3. Verify complete freeze/start/head or slot/patch evidence, row hashes and canonical identities, task brief bytes/hashes, base commit/tree and Git version, independent dispatch/completion records and ordering, captures and replay records. Require compatible evidence for the chosen mode. Audit contradictory later replay entries, repeat identities, statuses, inputs and recorded version. A hash or operator checkbox alone does not prove first output or independent execution. Reject malformed, missing or inconsistent required evidence; preserve it for investigation.
4. Produce private, access-controlled, atomic, no-overwrite feature and outcome artifacts, keyed by stable pair ID and bound to a manifest/evidence digest. Pre-execution features contain only permitted original task descriptions and the pinned base/provenance necessary for audit. Outcomes are a separate file; do not use patches, changed paths or merge results as predictor features. Ensure neither path is inside the source repository; do not expose task text or private paths publicly.
5. Preserve qualified `CLEAN` and `TEXT_CONFLICT` as distinct outcomes. Preserve `UNQUALIFIED` with **no binary label**, never invent a clean label. The recorder also records `NON_TEXT_CONFLICT`, `GIT_ERROR`, `PATCH_UNAVAILABLE`, `PATCH_EMPTY`, `PATCH_INVALID` and `PATCH_DUPLICATE`. The team must decide whether a separate status/reason field retains these or whether eligible rows are excluded; do not silently collapse them. Distinguish a fully recorded, validly unqualified observation from missing/inconsistent evidence, which must fail export. Do not mix the narrower text-conflict definition with broader Git-conflict historical labels without an explicit protocol.
6. Verify all outputs and hashes, retain an audit trail, and keep any sealed-test labels inaccessible. Split rules, retention, access control, error handling and selection of evaluation rows must be frozen before use.

**Decisions needed from the team:** (a) the authoritative frozen split registry, its owner/authentication, alias/family identity rules and completeness; (b) enforceable pre-read storage/access separation for development versus sealed ledgers; (c) independently acceptable evidence and chronology for qualifying provenance; (d) exact handling of each unqualified/non-text/error status and export destination/atomicity. No candidate labels or substitute split were invented. These are necessary for the requested security and scientific guarantees; they are not implied by a syntactically valid manifest.

## Changes and verification

- `src/evaltools/development_manifest.py` — proposed strict, in-memory metadata validator; it reuses existing split checks and reads no files.
- `tests/test_development_manifest.py` — six invented-fixture tests for uniqueness, split-group overlaps, metadata and digest validation, base consistency, exclusion handling, unknown fields and no file access.
- `reports/DATA_PREPARATION.md` — this local report.

| Command | Result |
| --- | --- |
| `.venv/bin/python -m unittest discover -s tests -p 'test_development_manifest.py' -v` | 6 passed |
| `.venv/bin/python -m unittest discover -s tests -p 'test_harvest_prospective_pairs.py' -q` | 12 passed |
| `.venv/bin/python -m unittest discover -s tests -p 'test_evaltools*.py' -q` | 28 passed |
| `.venv/bin/python -m unittest discover -s tests -p 'test_run_evaluation.py' -q` | 4 passed |

No baseline or evaluation runner was changed. No agents were dispatched, real pairs collected, private data fetched, or sealed-test outcomes inspected. Work remains on `feature/data-collection-audit`; no commit, push, merge or PR was made.
