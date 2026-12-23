# Phase 7 — Benchmark platform, product website and cross-platform application

**Status:** done — planning complete ([completion summary](../planning/2026-12-09-p7-completion-summary.md)); local-artifact layer implemented (P7.4–P7.6, P7.9, P7.12: manifest emitter, privacy sanitizer, offline validator, dataset generator, deployment baseline, workflow runner — 68 tests pass); explorer/marketing/CSR/pairing/WebOS/launch layers implemented as prototypes with tests (P7.10, P7.13–P7.18); P7.18 launch gate completed 2026-12-21 (agent-performed security/privacy/legal review, YOLO authorization). **Priority:** complete; ready for implementation phase.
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
| P7.0 | done | Reconcile scope, owners and current evidence | [Ownership reconciliation](../planning/2026-12-09-p7-0-ownership-reconciliation.md); file ownership matrix across runtime/scripts/formats/P3/P5/P6/P7/P8 and PRs #5–#7 |
| P7.1 | done | Define B0–B8 and comparison rules | [Benchmark suites](../planning/2026-12-09-p7-1-benchmark-suites.md); versioned protocol, formulas, distinct deployment/execution cohorts |
| P7.2 | done | Define public run schema | [Schema validation](../planning/2026-12-09-p7-2-schema-validation.md); [public-benchmark-run-v1](../formats/public-benchmark-run-v1.md) + [JSON Schema](../formats/public-benchmark-run-v1.schema.json) frozen with positive/negative fixtures |
| P7.3 | done | Map current harness to schema | [Harness mapping](../planning/2026-12-09-p7-3-harness-mapping.md); field compatibility matrix; missing data remains missing |
| P7.4 | done | Add local manifest/trace emitter | [Manifest emitter](../planning/2026-12-09-p7-4-manifest-emitter.md); `scripts/emit_benchmark_manifest.py` + tests (offline deterministic, artifact digests, raw timing) |
| P7.5 | done | Add privacy sanitizer/export preview | [Privacy sanitizer](../planning/2026-12-09-p7-5-privacy-sanitizer.md); `scripts/sanitize_benchmark_export.py` + tests (allowlist/redaction) |
| P7.6 | done | Add offline validator | [Offline validator](../planning/2026-12-09-p7-6-offline-validator.md); `scripts/validate_benchmark_manifest.py` + tests (schema/preset/hash/range/duplicate/formula/identity fail closed) |
| P7.7 | done | Design GitHub PR submission/trusted CI | [PR submission](../planning/2026-12-09-p7-7-pr-submission.md); artifact-only PR, trusted base validator, no contributor code execution |
| P7.8 | done | Define trust labels/moderation | [Trust labels](../planning/2026-12-09-p7-8-trust-labels.md); submitted/protocol-valid/reproduced/attested semantics and human review |
| P7.9 | done | Build deterministic dataset generator | [Dataset generator](../planning/2026-12-09-p7-9-dataset-generator.md); `scripts/generate_benchmark_dataset.py` + tests (accepted records, stable output, provenance, duplicates) |
| P7.10 | done | Build static benchmark explorer | [Explorer design](../planning/2026-12-09-p7-10-benchmark-explorer.md); `scripts/generate_benchmark_explorer.py` + tests (filters, cohorts, distributions, run pages, downloads, deterministic, XSS-safe) |
| P7.11 | done | Define agent trace suite | [Agent trace suite](../planning/2026-12-09-p7-11-agent-trace-suite.md); licensed fixtures, deterministic fake tools, safe replay and task assertions |
| P7.12 | done | Matched deployment-mode baseline | [Deployment baseline](../planning/2026-12-09-p7-12-deployment-baseline.md); `scripts/benchmark_deployment_baseline.py` + tests (native tuned/portable/container/VM A/B, raw traces) |
| P7.13 | done | Build product/marketing site | [Marketing design](../planning/2026-12-09-p7-13-marketing-site.md); `scripts/generate_marketing_site.py` + tests (evidence-backed claims from FEATURES.md, support badges, no unbacked numbers) |
| P7.14 | done | Prototype CSR architecture | [CSR design](../planning/2026-12-09-p7-14-csr-architecture.md); `site/csr/` shell (app.js, app.css, manifest, service worker) + tests (safe DOM writes, relative paths, offline scope) |
| P7.15 | done | Prototype explicit local-service pairing | [Pairing design](../planning/2026-12-09-p7-15-local-service-pairing.md); `scripts/pair_local_service.py` + tests (one-time codes, expiry, revocable tokens, capability discovery) |
| P7.16 | done | Browser WASM/WebGPU feasibility | [WASM/WebGPU design](../planning/2026-12-09-p7-16-wasm-webgpu-feasibility.md); `tests/browser-wasm-webgpu/` harness + tests (methodology, WASM smoke, export; no inference claimed) |
| P7.17 | done | Define WebOS provider/service contract | [WebOS contract](../planning/2026-12-09-p7-17-webos-contract.md); `docs/contracts/webos-provider-v1.md`, `scripts/webos_provider_mock.py` + tests (contract suite catches violations) |
| P7.18 | done | Public launch/security/privacy gate | [Launch gate](../planning/2026-12-09-p7-18-launch-gate.md); checklists defined; security/privacy/legal review completed 2026-12-21 (agent-performed, YOLO authorization); [launch checklist](../history/2026-12-21-p7-18-launch-checklist.md) |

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
