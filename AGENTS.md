# CollisionGuard agent instructions

These instructions are authoritative for research and product work in this repository. They summarize the scope constraints; `docs/research/overview.md` and `README.md` provide the research context and evidence status. If a task or plan conflicts with this section, this section wins.

## Primary objective and timing

Predict textual merge conflict risk between two independent coding tasks before either implementing agent begins coding or exploration/planning. Use only the task briefs, a pinned pre-start repository snapshot, optional agent identity or metadata, and strictly pre-start history.

## Allowed inference

The predictor is a standalone, lightweight, local predictive model. At prediction time it must not use generative LLM inference, LLM planners or judges, agent-generated plans, live coding-agent involvement, remote APIs, or network access.

Classical supervised ML, static code analysis, lexical retrieval, and compact locally executed non-generative pretrained retrieval or encoder models are permitted. Historical AI-generated patches may be used as offline training supervision, never as inference inputs.

## Evidence standards

Prioritize fast, practical inference, useful reliable ranking, calibrated risk only where supported, honest uncertainty and abstention, matched baselines, and independent validation. Keep the strict pre-coding objective primary. Distinguish file localization from actual conflict prediction. Existing latency targets are engineering targets, not arbitrary success gates.

## Scope boundaries

Do not silently change the objective or introduce LLM-dependent approaches. The planner ablation is explicitly out of scope and must not be restarted. Do not broaden the current bounded experiment scope without a new explicit user decision.
