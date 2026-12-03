# DOC — Documentation and AI-agent governance

**Track status:** doing (documentation structure authored; runtime/client integration not yet validated).  
**Purpose:** verify the documentation, skill and tool infrastructure is actually consumed by the selected coding-agent clients and target machines.  
**Relationship:** this is a cross-cutting maintenance track; it does not replace P0–P5 implementation tasks.

## Checklist

- [x] **DOC.1 — Establish documentation ownership and navigation.** Added root README navigation, docs index, FEATURES, TASKS and per-folder indexes.  
  **Evidence:** branch files in README.md and docs/.
- [x] **DOC.2 — Add canonical long-form agent instructions.** Added root AGENTS.md bootstrap and docs/instructions/AGENT.md.  
  **Evidence:** both instruction files; runtime compatibility remains DOC.6.
- [x] **DOC.3 — Add AI work/evidence record policy.** Added docs/instructions/AI-WORKFLOW.md and docs/history/work-log-template.md.  
  **Evidence:** workflow and history template.
- [x] **DOC.4 — Add initial reusable skills.** Added four SKILL.md procedures and a registry.  
  **Evidence:** .agents/skills/* and docs/skills/registry.md. The skills have not yet been validated in a target agent client.
- [x] **DOC.5 — Add tool discovery/inventory policy.** Added docs/tools/inventory.md as a candidate catalogue.  
  **Evidence:** inventory file; actual tool availability on target hosts remains unverified.
- [ ] **DOC.6 — Validate agent-client instruction discovery.** In each intended coding-agent client, verify root AGENTS.md is automatically or explicitly loaded; document actual support and any adapter path.  
  **Acceptance:** verified client/version and a minimal readback check, not an assumption.
- [ ] **DOC.7 — Validate repository skill discovery.** Confirm each intended client can discover/read .agents/skills/*/SKILL.md; test one skill invocation and record the actual client behavior.  
  **Acceptance:** exact client/version, skill path, invocation result and limitations recorded; registry status updated.
- [ ] **DOC.8 — Inventory tools on Fedora.** Run the hardware-inventory procedure; record actual command/library versions, availability and permissions.  
  **Acceptance:** dated host tool manifest; candidate entries updated from unknown to observed states.
- [ ] **DOC.9 — Inventory tools on T5500.** Discover available compilers, assembly/link tools, drivers, monitoring and benchmark capabilities without stress-testing unverified hardware.  
  **Acceptance:** dated host tool manifest and missing/incompatible capabilities.
- [ ] **DOC.10 — Add automated documentation validation.** Implement a lightweight checker for relative links, required folder README files, task ID uniqueness and task index coverage. Integrate into a docs-only CI path that does not trigger expensive GPU/model workflows.  
  **Acceptance:** fixtures for valid/broken links and duplicate IDs; CI run is demonstrably lightweight.
- [ ] **DOC.11 — Exercise AI work ledger.** Use the work-log template for the first substantive implementation agent run and verify that tools, skills, tests, artifacts and commit IDs are reported accurately.  
  **Acceptance:** one complete, evidence-backed agent run record; no chain-of-thought or secrets.
- [ ] **DOC.12 — Review documentation quality after P0.** Remove stale duplicative guidance, refresh memory/feature status, and verify every task's reference links remain valid.  
  **Acceptance:** documentation audit report and updated indexes.

## References

- [Documentation system map](../README.md)
- [Canonical agent instructions](../instructions/AGENT.md)
- [AI workflow](../instructions/AI-WORKFLOW.md)
- [Skill registry](../skills/registry.md)
- [Tool inventory](../tools/inventory.md)
- [History/work log](../history/README.md)
