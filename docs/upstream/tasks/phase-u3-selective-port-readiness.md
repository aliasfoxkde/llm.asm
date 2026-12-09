# U3 — Selective-port architecture decision and readiness

**Purpose:** determine whether any part of the new upstream SASS engine or reference-project algorithms should be adopted, adapted, prototyped or deliberately rejected. U3 is a decision project, not permission to implement a production SASS backend.

- [ ] **U3.0 — Build candidate subsystem ledger.** Evaluate SASS toolchain, selected kernels/algorithms, NVRM/Linux host, UEFI driver stack, CLI/server, scheduler/cache and model loader independently. **Acceptance:** each entry states value, exact source files/SHA, license, dependencies, testability, conflicts and disposition.
- [ ] **U3.1 — Compare keep/adapt/prototype/port/defer/reject options.** Include PTX as primary, selective algorithmic reimplementation, isolated SASS target and wholesale replacement. **Acceptance:** recommendation includes maintenance cost, hardware support window, risk, performance hypothesis and rollback strategy.
- [ ] **U3.2 — Write architecture decision record.** Define a backend boundary only if two genuine implementations exist or a measured proof justifies one. Keep model/artifact, operator, device capability and backend loading contracts separate. **Acceptance:** explicit decision, rejected alternatives, assumptions, evidence and revisit trigger.
- [ ] **U3.3 — Design smallest safe proof of concept.** Candidate proofs: static SASS disassembly/encoding verification, source-based instruction audit or model-format parser compatibility. No hardware submission. **Acceptance:** offline proof cannot alter production backend.
- [ ] **U3.4 — Define first SASS vertical slice only if ADR is go.** Select one supported device/model/operator, one target-specific kernel, one independent oracle, one fallback and explicit acceptance thresholds. **Acceptance:** tests cover target matching, repeated parity, runtime failures, quality and model-level benefit; owner approval is recorded.
- [ ] **U3.5 — Define promotion and abort criteria.** Require reproducible correctness, target coverage, performance beyond noise, safety review, maintenance ownership and clean PTX separation. **Acceptance:** a future implementation branch can be created without modifying current backend contracts.
- [ ] **U3.6 — Close with go/no-go.** If evidence does not justify SASS, record defer/reject and list what would change the decision. **Acceptance:** no artificial implementation scope remains open.

## Hard constraints

- No wholesale upstream merge or source copy.
- No production PTX, NASM, C, server, Makefile or CI changes.
- No GPU context, JIT, module load, kernel launch, benchmark or stress test.
- No T5500 SSH workload during the active CPU pilot and P1.439 gates.
- No Qwen4/Inkling runtime or model-format conversion; those have separate owners.
- Do not report upstream SASS SM70 toolchain support as a V100 inference backend.
