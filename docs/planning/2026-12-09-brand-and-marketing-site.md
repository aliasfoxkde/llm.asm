# Brand, marketing and public web presence

**Status:** planning only; no final brand identity or speed claim approved.

## Positioning

Position llm.asm as a technically transparent local inference runtime with low-level performance engineering and open evidence. Message hierarchy:
- local LLM inference with inspectable hardware/runtime behavior;
- low-level CPU/accelerator optimization;
- reproducible public benchmarks and honest compatibility;
- local-first operation and deployment choice;
- Native / Direct Host for serious performance on supported general OSes;
- future integration with bootable, ISO-installed AI-native WebOS in a separate project.

Candidate line for evaluation: **“Low-level inference. Measured in the open.”** Avoid “fastest”, “universal”, “runs anywhere” or “max performance on every device” without evidence. WebOS is not a shipped llm.asm feature.

## Brand system

Use llm.asm unless renamed. Create one visual system for marketing, benchmark explorer, docs and app: wordmark/icon, type/color tokens, light/dark themes, metric/chart styling, responsive layouts and accessible interaction. Do not imply vendor endorsement.

## Marketing page architecture

1. Hero: product definition, truthful support status, View benchmarks/Get started.
2. Evidence: highlights linked to runs/protocol/model/hardware; until results exist, say benchmark program in progress.
3. Deployment: Native / Direct Host, container, WSL/VM, browser, mobile and future installed WebOS with status labels.
4. Runtime architecture/current vs planned providers.
5. Agent capabilities only when shipped/validated.
6. Compatibility matrix, docs, getting started, downloads.
7. Roadmap, changelog, security/privacy and community.
8. WebOS vision clearly labelled long-range/cross-project.

## Benchmark page

Separate from marketing homepage. Filters: model/artifact, quant, hardware, backend, deployment, suite, context and concurrency. Show cohort rules, sample counts, per-run distributions, percentiles, memory, energy, quality and failure. Aggregate per device before cross-device. Every run has immutable detail, manifest, trace, protocol and reproduce steps. Dataset downloadable.

No scalar ranking across incomparable results.

## Downloads and marketing claims

List version, source, build profile, OS/architecture, ISA/GPU/driver, model support, install, signature and checksum. Separate portable and target-tuned. Explain tuned build may not be portable. WebOS ISO downloads belong to WebOS repo.

Every performance claim links to run IDs with model hash, quant, quality result, deployment, hardware, runtime/build, suite and repetitions. No cross-model/quant speedups without explanation. No inference from papers/upstream to llm.asm.

## Privacy and launch

No prompts, model files, responses, serials, hostnames or private paths in telemetry. Submission requires preview. Analytics minimal and disclosed; accounts optional. Launch after support/positioning, static docs/download shell, validated benchmark pipeline, reviewed community beta, evidence-backed marketing and secured CSR preview. Cross-link WebOS only after its own ISO/support roadmap is coherent.
