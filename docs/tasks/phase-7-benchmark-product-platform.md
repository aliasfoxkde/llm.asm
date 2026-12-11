# Phase 7 — Benchmark platform, product website and cross-platform application

**Status:** todo — planning branch proposal. **Priority:** parallel planning; implementation after ownership reconciliation.  
**Research:** [community benchmarks](../research/2026-12-09-community-benchmark-platforms.md), [agent/energy papers](../research/2026-12-09-agentic-and-energy-benchmark-papers.md), [native deployment](../research/2026-12-09-native-direct-host-performance.md), [browser inference](../research/2026-12-09-browser-csr-inference.md), [WebOS alignment](../research/2026-12-09-bootable-webos-alignment.md).  
**Plans:** [product/platform](../planning/2026-12-09-benchmark-platform-product-plan.md), [deployment](../planning/2026-12-09-deployment-and-cross-platform-architecture.md), [CSR app](../planning/2026-12-09-csr-first-web-app.md), [marketing](../planning/2026-12-09-brand-and-marketing-site.md).

## Purpose

Establish a reliable benchmark ecosystem, public landing experiences and future CSR app. Native / Direct Host is the primary llm.asm performance lane; deployment choice remains. Coordinate llm.asm as a local inference provider for future bootable WebOS in ArtCraft-WebOS. No new runtime/UI/OS implementation is claimed.

## Entry gates

- Reconcile current branch, PRs #5/#6/#7 and P3/P7/P8 owners.
- Confirm current CLI, harness, output, P5 config/dashboard and formats from source.
- Read native [benchmark protocol](../benchmarks/README.md), [practices](../PRACTICES.md), [P5](phase-5-configuration-ux.md) and [P6](phase-6-arm64-android-mobile.md).
- Review data licences and privacy; no private prompts in public fixtures.
- Keep WebOS install/system work in its own repository and task ledger.

## Atomic task register

All start todo. Complete only with linked evidence.

| ID | Status | Task | Acceptance / artifact |
|---|---|---|---|
| P7.0 | todo | Reconcile scope, owners and current evidence | File ownership matrix across runtime/scripts/formats/P3/P5/P6/P7/P8 and PRs #5–#7; no shared hot-path edit |
| P7.1 | todo | Define B0–B8 and comparison rules | Versioned protocol, formulas, distinct deployment/execution cohorts |
| P7.2 | todo | Define public run schema | Validate and freeze [public-benchmark-run-v1](../formats/public-benchmark-run-v1.md) and [JSON Schema](../formats/public-benchmark-run-v1.schema.json) with positive/negative fixtures for native, container, VM, WebOS, browser, mobile and remote |
| P7.3 | todo | Map current harness to schema | Field compatibility matrix; missing data remains missing |
| P7.4 | todo | Add local manifest/trace emitter | Offline deterministic output, artifact digests, raw timing, no inference changes |
| P7.5 | todo | Add privacy sanitizer/export preview | Allowlist and redaction tests for host/user/serial/path/IP/token/prompt/response |
| P7.6 | todo | Add offline validator | Schema/preset/hash/range/duplicate/formula/identity tests fail closed |
| P7.7 | todo | Design GitHub PR submission/trusted CI | Artifact-only PR, trusted base validator, no contributor code execution |
| P7.8 | todo | Define trust labels/moderation | Submitted/protocol-valid/reproduced/attested semantics and human review |
| P7.9 | todo | Build deterministic dataset generator | Accepted records only, stable output, provenance links, duplicate handling |
| P7.10 | todo | Build static benchmark explorer | Filters, cohorts, sample counts, distributions, run pages, downloadable data |
| P7.11 | todo | Define agent trace suite | Licensed fixtures, deterministic fake tools, safe replay and task assertions |
| P7.12 | todo | Matched deployment-mode baseline | Native tuned/portable/container/VM; same host/model/workload; repeated A/B, raw traces |
| P7.13 | todo | Build product/marketing site | Brand, true support labels, docs/downloads and evidence-backed claims |
| P7.14 | todo | Prototype CSR architecture | Framework comparison, no-backend shell, responsive/accessibility/bundle/worker report |
| P7.15 | todo | Prototype explicit local-service pairing | Short-lived token, loopback, origin/CSRF tests, least privilege; no local scanning |
| P7.16 | todo | Browser WASM/WebGPU feasibility | Small model/operator slice, quality parity, browser matrix, memory/load/latency |
| P7.17 | todo | Define WebOS provider/service contract | Mock then installed image; API version/ownership/local-only workflow |
| P7.18 | todo | Public launch/security/privacy gate | Signed artifacts/data, SBOM, policies, moderation owner, support/maintenance plan |

## Recommended order

1. P7.0–P7.3: ownership and contracts; no runtime changes.
2. P7.4–P7.8: local run artifacts, sanitizer, validator and submission.
3. P7.9–P7.10: deterministic dataset and public explorer.
4. P7.11–P7.12: agent workloads and deployment comparisons.
5. P7.13: marketing site after claims are auditable.
6. P7.14–P7.16: CSR and browser provider POC.
7. P7.17: WebOS integration only after actual image/device/service evidence.
8. P7.18: launch after security, privacy and operational readiness.

## Dependencies and boundaries

P0/P1/P2 establish runtime/hardware evidence. P3 owns memory/staging and physical safety. P4 owns tuning/profile identity. P5 owns configuration/UX. P6 owns ARM/mobile. PR #5 owns session, #6 TriAttention scorer, #7 runtime research. Reconcile before edits.

ArtCraft-WebOS owns bootloader/kernel/distro/ISO/installer/system services and OS hardware management. llm.asm owns inference runtime and benchmark evidence.

## Non-goals

No custom kernel or OS-less inference for llm.asm. No claim of browser parity or universal hardware. No universal composite ranking. No silent remote fallback or localhost scan. No telemetry/upload without preview/consent. No implementation in this planning PR.

## Completion rule

A working page alone does not complete P7. Completion requires traceable public records, safe validators, explainable cohorts, evidence-backed claims, browser/native separation and accountable operations.
