# Publication note for the 2 December 2026 research snapshot

This branch is a sanitized publication snapshot of the local CollisionGuard
research work. It contains the SweRankEmbed development benchmark, the common-
base oracle diagnostic, the prestart and auxiliary ranker code, the label audit
and the supporting documentation.

The local research branch history and its AI decision trails are withheld from
publication. The snapshot contains aggregate results only. Private per-row
scores, task text, the private case map, PR diffs from the audit, large model
weights and generated caches are not included. The small prestart artifact
`models/collisionguard-prestart-dev-v1.joblib` is the sanitized model described
in the checkpoint; it contains no task text, pair IDs, repository names or
per-example scores.

The work is exploratory. It is not a deployment claim, not confirmatory
validation and not a population base-rate estimate. The external retrieval
check fetched public repositories shallowly over the network; all model
inference ran locally with no LLM or external inference API.
