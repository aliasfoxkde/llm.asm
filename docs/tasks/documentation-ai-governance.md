# DOC — Documentation and AI-agent governance

**Track status:** done (client, skills and host tool discovery validated; DOC.10–DOC.13 complete).
**Purpose:** verify the documentation, skill and tool infrastructure is actually consumed by the selected coding-agent clients and target machines.  
**Relationship:** this is a cross-cutting maintenance track; it does not replace P0–P5 implementation tasks.

## Checklist

- [x] **DOC.1 — Establish documentation ownership and navigation.** Added root README navigation, docs index, FEATURES, TASKS and per-folder indexes.  
  **Evidence:** branch files in README.md and docs/.
- [x] **DOC.2 — Add canonical long-form agent instructions.** Added root AGENTS.md bootstrap and docs/instructions/AGENT.md.  
  **Evidence:** both instruction files; Codex CLI discovery behavior is recorded in DOC.6.
- [x] **DOC.3 — Add AI work/evidence record policy.** Added docs/instructions/AI-WORKFLOW.md and docs/history/work-log-template.md.  
  **Evidence:** workflow and history template.
- [x] **DOC.4 — Add initial reusable skills.** Added four SKILL.md procedures and a registry.  
  **Evidence:** .agents/skills/*, docs/skills/registry.md and the DOC.7 client validation below.
- [x] **DOC.5 — Add tool discovery/inventory policy.** Added docs/tools/inventory.md as a candidate catalogue.  
  **Evidence:** inventory file and DOC.8–DOC.9 runtime observations below.
- [x] **DOC.6 — Validate agent-client instruction discovery.** The current Codex CLI `0.149.0` `debug prompt-input` diagnostic does not show the root file or long-form docs being loaded from disk: the `AGENTS.md` content appears in the user entry because it was explicitly supplied, and the long-form files are referenced but their contents are not injected. They were read from the working tree. No automatic instruction loading is assumed.
  **Evidence:** [current client recheck](../history/2026-12-08-doc-6-7-client-recheck.md) and [P0 work record](../history/2026-12-04-p0-source-hardware-model-baseline.md#client-and-skill-validation).
- [x] **DOC.7 — Validate repository skill discovery.** The active Codex API session exposed all four repository-local skills in its injected skill catalog; the four files were read and applicable skills used. The separate CLI prompt diagnostic showed the names in its global skill catalog but did not independently prove local `.agents/skills` discovery. Do not conflate those clients.
  **Evidence:** [skill registry](../skills/registry.md), [current client recheck](../history/2026-12-08-doc-6-7-client-recheck.md), and [P0 work record](../history/2026-12-04-p0-source-hardware-model-baseline.md#client-and-skill-validation).
- [x] **DOC.8 — Inventory tools on Fedora.** Hardware-inventory workflow recorded installed versions, missing commands, permissions and GPU telemetry limitations.
  **Evidence:** [Fedora tool/hardware manifest](../history/evidence/2026-12-04-fedora-manifest.json), [raw discovery](../history/evidence/2026-12-04-fedora-p0-discovery.txt).
- [x] **DOC.9 — Inventory tools on T5500.** Compiler/build tools, missing NASM, driver/NVML mismatch, CUDA Driver API, GGUF reader and model parsing capability were checked without GPU load.
  **Evidence:** [T5500 manifest](../history/evidence/2026-12-04-t5500-manifest.json), [raw discovery](../history/evidence/2026-12-04-t5500-p0-discovery.txt), [parser check](../history/evidence/2026-12-04-t5500-llama-cpu-parser-check.txt).
- [x] **DOC.10 — Add automated documentation validation.** `make docs-check` checks relative Markdown targets, direct `docs/` folder README files, unique IDs across phase checklists, and phase-list coverage in `docs/TASKS.md`. Five stdlib-only fixtures cover valid and broken links, duplicate task IDs, unindexed checklists, and a missing folder index. A paths-filtered CI workflow runs only this checker for docs changes; no model, GPU or native build dependencies are installed. The first repository-wide run exposed a stale landscape link, which was corrected.
  **Evidence:** [DOC.10 work record](../history/2026-12-04-doc-10-automated-validation.md), [check output](../history/evidence/2026-12-04-doc-10-doc-checks.txt).
- [x] **DOC.11 — Exercise AI work ledger.** The DOC.10 record follows the template and captures task/branch, exact start and end commits, skills read, commands, changed files, tests, evidence class, limitations and next task. It contains no private data or chain-of-thought.
  **Evidence:** [DOC.10 work record](../history/2026-12-04-doc-10-automated-validation.md), [DOC.10 check output](../history/evidence/2026-12-04-doc-10-doc-checks.txt).
- [x] **DOC.12 — Review documentation quality after P0.** Updated current P1 status in the task index, feature matrix and project memory after SAFE_CPU dispatch landed; retained commit-scoped historical statements. Audited all phase checklist references with the repository-wide Markdown/link and task-index checker.
  **Evidence:** [DOC.12 audit](../history/2026-12-04-doc-12-documentation-audit.md), [audit output](../history/evidence/2026-12-04-doc-12-audit.txt).
- [x] **DOC.13 — Repair stale links to unretained historical artifacts.** Replaced nine broken links to ignored local traces and transient process logs with available committed evidence and explicit retention notes. The documentation checker now passes without recreating placeholder evidence files.
  **Evidence:** [DOC.13 report](../history/2026-12-08-doc-13-stale-evidence-links.md), [AI work record](../history/2026-12-08-ai-work-doc-13.md), and [check output](../history/evidence/2026-12-08-doc-13-doc-checks.txt).

## References

- [Documentation system map](../README.md)
- [Canonical agent instructions](../instructions/AGENT.md)
- [AI workflow](../instructions/AI-WORKFLOW.md)
- [Skill registry](../skills/registry.md)
- [Tool inventory](../tools/inventory.md)
- [History/work log](../history/README.md)
