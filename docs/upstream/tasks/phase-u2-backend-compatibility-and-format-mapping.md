# U2 — Backend, device and model-format compatibility inventory

**Purpose:** turn the PTX/SASS and reference-engine comparison into an evidence-backed matrix that prevents cross-generation and cross-format assumptions.

- [ ] **U2.0 — Inventory upstream 00-engine subsystems at the pinned commit.** Map build system, targets, host runtime, Linux NVRM interface, bare-metal HAL/driver, SASS toolchain, kernel packs, model loader, server and scheduler. **Acceptance:** exact source paths, licenses, dependencies and test coverage are recorded. Do not copy code.
- [ ] **U2.1 — Inventory fork PTX and Volta contracts.** Reuse the existing P2.1 capability scan, GPU guide and P2.8/P2.9 Volta reports. Record module version/target, entrypoints, instruction floors, host API, device guards and documented/tested driver baseline. **Acceptance:** existing evidence is linked; discrepancies are recorded in docs/upstream only, not P2 task files.
- [ ] **U2.2 — Build per-target device matrix.** Include RTX 5060 Ti CC12.0, V100 CC7.0 and Xeon X5675 SAFE_CPU constraints. Separate architectural capability, static module compatibility, actual JIT/launch, model parity, performance and hardware safety. **Acceptance:** every cell has a status and evidence source; unknown remains unknown.
- [ ] **U2.3 — Audit SASS target coverage.** Inspect SM70, SM86, SM89 and SM120 target source, assembler/disassembler support, device classes, copy classes, QMD versions, register constraints and scheduling. **Acceptance:** distinguish toolchain instruction support from kernel coverage, runtime support and model E2E.
- [ ] **U2.4 — Map host-driver boundary.** Compare CUDA Driver API/libcuda module JIT with direct NVRM/Linux and UEFI paths: context/device discovery, memory, DMA, launch, synchronization, telemetry and error propagation. **Acceptance:** identify shareable algorithmic ideas and components requiring independent backend implementations.
- [ ] **U2.5 — Build artifact and quantization matrix.** Compare GGUF read/convert, .asmbin v1/v2/v3/v4, per-tensor quant IDs, row/block layout, FP16 scales, Q4_0/Q4_K/Q8_0, embeddings/LM head, mixed quant flags and adapter sidecars. Inventory support by executable, not repository README. **Acceptance:** separate parser, converter, operator, runtime and E2E status.
- [ ] **U2.6 — Map model-family support by backend.** Cover Qwen3, Qwen3.5 hybrid, Ternary-Bonsai, Inkling, Qwen4 and LFM2.5. Use PR #1/#2 research as pointers and distinguish upstream-only, fork-only, planned and unsupported. **Acceptance:** no architecture support is inherited by resemblance or a shared GGUF reader.
- [ ] **U2.7 — Create provenance/licensing ledger.** For every candidate component, record repository, commit, file path, SPDX/license evidence, attribution, copied/adapted/reimplemented/benchmark-only status and compatibility concern. **Acceptance:** no code import is recommended without license review.
- [ ] **U2.8 — Publish compatibility findings.** Update only docs/upstream in this branch. **Acceptance:** reviewer can identify which target is usable today, what is static-only, what is blocked and what requires new implementation.

## Required evidence labels

Use the strongest achieved label per claim:
- source-inspected;
- static-format/ISA-checked;
- compile-tested;
- JIT/module-loaded;
- isolated-operator parity;
- model-backed slice parity;
- end-to-end logits/token parity;
- quality-evaluated;
- performance-measured.

Never promote a claim because a later stage was demonstrated on a different GPU, model, quantization or driver.
