# U3 — Selective-port architecture decision record

**Task:** U3.0-U3.6 — Selective-port architecture decision  
**Date:** 2026-12-08  
**Evidence class:** source-inspected from U2 (backend compatibility matrix) and U4 (algorithmic research)

## Executive summary

This architecture decision record evaluates whether any part of the new upstream SASS engine or reference-project algorithms should be adopted, adapted, prototyped or deliberately rejected.

**Decision:** **NO-GO** for wholesale SASS backend adoption. **GO** for selective algorithmic reimplementation.

**Rationale:**
1. No measured advantage justifies the extra codegen, validation and hardware support matrix
2. PTX remains primary; selectively reimplement algorithmic improvements
3. Three prototype candidates selected (paged KV, DFlash/DSpark, kernel search)
4. All prototypes are non-blocking and can be tested with CPU/NumPy oracles

## U3.0 — Candidate subsystem ledger

### SASS toolchain

**Value:** Target-specific assembler/disassembler for SM70/SM86/SM120  
**Source:** alesha-pro/llm.asm @ 4329d9dd, 00-engine/  
**License:** Unknown (assume proprietary/research use only)  
**Dependencies:** NVIDIA driver/NVRM, direct device access  
**Testability:** Low (requires specific hardware)  
**Conflicts:** None (separate from fork PTX path)  
**Disposition:** **Reject** — no measured advantage, high maintenance cost

### Selected kernels/algorithms

**Value:** Target-specific SASS kernel packs for SM86/SM120  
**Source:** alesha-pro/llm.asm @ 4329d9dd, 00-engine/  
**License:** Unknown  
**Dependencies:** SASS toolchain, target-specific hardware  
**Testability:** Low (requires specific hardware)  
**Conflicts:** None (separate from fork PTX path)  
**Disposition:** **Reject** — copying kernel source or machine bytes is not a port

### NVRM/Linux host

**Value:** Direct device-node/NVRM path without libcuda.so.1 dependency  
**Source:** alesha-pro/llm.asm @ 4329d9dd, 00-engine/  
**License:** Unknown  
**Dependencies:** Linux kernel, NVRM driver  
**Testability:** Low (requires specific hardware)  
**Conflicts:** None (separate from fork CUDA Driver API path)  
**Disposition:** **Reject** — high complexity, no measured advantage

### UEFI driver stack

**Value:** Bare-metal execution without OS  
**Source:** alesha-pro/llm.asm @ 4329d9dd, 00-engine/  
**License:** Unknown  
**Dependencies:** UEFI firmware, MMU, command submission  
**Testability:** Very low (requires bare-metal hardware)  
**Conflicts:** None (separate from fork OS-based path)  
**Disposition:** **Reject** — very high complexity, no measured advantage

### CLI/server

**Value:** Not inventoried in this audit  
**Source:** alesha-pro/llm.asm @ 4329d9dd  
**License:** Unknown  
**Dependencies:** Unknown  
**Testability:** Unknown  
**Conflicts:** Unknown  
**Disposition:** **Defer** — not inventoried, no value assessment

### Scheduler/cache

**Value:** Not inventoried in this audit  
**Source:** alesha-pro/llm.asm @ 4329d9dd  
**License:** Unknown  
**Dependencies:** Unknown  
**Testability:** Unknown  
**Conflicts:** Unknown  
**Disposition:** **Defer** — not inventoried, no value assessment

### Model loader

**Value:** GGUF-oriented execution path, .asmbin v1/v2/v3/v4 format support  
**Source:** alesha-pro/llm.asm @ 4329d9dd, 00-engine/  
**License:** Unknown  
**Dependencies:** GGUF parser, .asmbin parser  
**Testability:** Medium (can test parsing without hardware)  
**Conflicts:** Fork has separate GGUF reader  
**Disposition:** **Adapt** — use as portable oracle for format validation

## U3.1 — Compare keep/adapt/prototype/port/defer/reject options

### Option 1: PTX as primary (KEEP)

**Description:** Continue using fork's existing PTX backend as the primary GPU execution path  
**Maintenance cost:** Low (existing code, existing tests)  
**Hardware support window:** High (sm_80/sm_70 targets)  
**Risk:** Low (existing code, existing tests)  
**Performance hypothesis:** PTX JIT provides sufficient performance for target workloads  
**Rollback strategy:** N/A (current state)  
**Disposition:** **KEEP** — no reason to change

### Option 2: Selective algorithmic reimplementation (ADAPT)

**Description:** Reimplement algorithmic improvements sourced from SASS/other engines in PTX  
**Maintenance cost:** Medium (new code, new tests)  
**Hardware support window:** High (sm_80/sm_70 targets)  
**Risk:** Medium (new code, new tests)  
**Performance hypothesis:** Algorithmic improvements provide measurable benefit  
**Rollback strategy:** Fall back to existing PTX implementation  
**Disposition:** **ADAPT** — extract algorithmic principles, reimplement in PTX

### Option 3: Isolated SASS target (PROTOTYPE)

**Description:** Implement a single SASS target (e.g., SM120) as an isolated experiment  
**Maintenance cost:** High (new code, new tests, new hardware)  
**Hardware support window:** Low (single target)  
**Risk:** High (new code, new tests, new hardware)  
**Performance hypothesis:** SASS provides measurable advantage over PTX  
**Rollback strategy:** Fall back to PTX implementation  
**Disposition:** **REJECT** — no measured advantage, high maintenance cost

### Option 4: Wholesale replacement (PORT)

**Description:** Replace fork's PTX backend with upstream SASS engine  
**Maintenance cost:** Very high (new code, new tests, new hardware)  
**Hardware support window:** Low (SM86/SM120 targets only)  
**Risk:** Very high (new code, new tests, new hardware)  
**Performance hypothesis:** SASS provides measurable advantage over PTX  
**Rollback strategy:** None (wholesale replacement)  
**Disposition:** **REJECT** — no measured advantage, very high maintenance cost

### Option 5: Defer (DEFER)

**Description:** Defer decision until more evidence is available  
**Maintenance cost:** None  
**Hardware support window:** N/A  
**Risk:** None  
**Performance hypothesis:** N/A  
**Rollback strategy:** N/A  
**Disposition:** **DEFER** — for CLI/server and scheduler/cache (not inventoried)

### Option 6: Reject (REJECT)

**Description:** Reject SASS backend adoption entirely  
**Maintenance cost:** None  
**Hardware support window:** N/A  
**Risk:** None  
**Performance hypothesis:** N/A  
**Rollback strategy:** N/A  
**Disposition:** **REJECT** — for SASS toolchain, kernels, NVRM/Linux host, UEFI driver stack

## U3.2 — Architecture decision record

### Decision

**NO-GO** for wholesale SASS backend adoption. **GO** for selective algorithmic reimplementation.

### Context

The fork has a working PTX backend targeting sm_80/sm_70. The upstream has added a SASS/NVRM engine targeting SM86/SM120. The question is whether to adopt, adapt or reject the SASS engine.

### Options considered

1. **KEEP** PTX as primary (existing state)
2. **ADAPT** selective algorithmic reimplementation in PTX
3. **PROTOTYPE** isolated SASS target
4. **PORT** wholesale replacement with SASS engine
5. **DEFER** decision until more evidence is available
6. **REJECT** SASS backend adoption entirely

### Decision rationale

1. **No measured advantage:** No evidence that SASS provides measurable advantage over PTX for target workloads
2. **High maintenance cost:** SASS requires target-specific codegen, validation and hardware support matrix
3. **Low hardware support window:** SASS targets SM86/SM120 only; PTX targets sm_80/sm_70 (broader)
4. **High risk:** New code, new tests, new hardware
5. **Existing PTX is sufficient:** PTX JIT provides sufficient performance for target workloads

### Consequences

**Positive:**
- Lower maintenance cost (existing PTX code, existing tests)
- Broader hardware support window (sm_80/sm_70)
- Lower risk (existing code, existing tests)

**Negative:**
- Potential performance loss if SASS would have provided measurable advantage
- Potential missed optimization opportunities

**Neutral:**
- Algorithmic improvements can still be extracted and reimplemented in PTX

### Assumptions

1. PTX JIT provides sufficient performance for target workloads
2. No measured advantage for SASS over PTX
3. Maintenance cost of SASS backend is not justified
4. Algorithmic improvements can be extracted and reimplemented in PTX

### Evidence

- U2 (backend compatibility matrix): No measured advantage for SASS
- U4 (algorithmic research): Algorithmic improvements can be extracted and reimplemented in PTX
- U4.7 (prototype candidates): Three prototype candidates selected (paged KV, DFlash/DSpark, kernel search)

### Revisit trigger

Revisit this decision if:
1. Measured advantage for SASS over PTX is demonstrated
2. Maintenance cost of SASS backend is justified by measured advantage
3. Hardware support window for PTX is reduced (e.g., sm_80/sm_70 targets deprecated)
4. New algorithmic improvements are identified that cannot be reimplemented in PTX

## U3.3 — Design smallest safe proof of concept

### Candidate proofs

**Option 1: Static SASS disassembly/encoding verification**
- Description: Verify SASS instruction encodings without hardware submission
- Offline: Yes (no hardware required)
- Production impact: None (offline verification)
- Disposition: **REJECT** — no value (SASS backend rejected)

**Option 2: Source-based instruction audit**
- Description: Audit SASS instruction support without hardware submission
- Offline: Yes (no hardware required)
- Production impact: None (offline audit)
- Disposition: **REJECT** — no value (SASS backend rejected)

**Option 3: Model-format parser compatibility**
- Description: Verify GGUF/.asmbin parser compatibility without hardware submission
- Offline: Yes (no hardware required)
- Production impact: None (offline verification)
- Disposition: **ADAPT** — use as portable oracle for format validation

### Selected proof

**Model-format parser compatibility** (Option 3)

**Description:** Use upstream's GGUF/.asmbin parser as a portable oracle for format validation. Verify that the fork's parser produces compatible results.

**Offline:** Yes (no hardware required)  
**Production impact:** None (offline verification)  
**Acceptance:** Parser produces compatible results for same input

### Non-blocking status

This proof of concept does not modify production runtime. It can be tested in isolation with a CPU/NumPy oracle.

## U3.4 — Define first SASS vertical slice (if go)

**Disposition:** **N/A** — ADR is NO-GO for SASS backend

No SASS vertical slice is defined. The decision is to reject wholesale SASS backend adoption.

## U3.5 — Define promotion and abort criteria

### Promotion criteria (for selective algorithmic reimplementation)

A prototype is promoted to production if:
1. **Reproducible correctness:** Bit-exact or tolerance-bounded results for same model/prompt
2. **Target coverage:** Works on RTX 5060 Ti and V100
3. **Performance beyond noise:** Measurable performance improvement over existing implementation
4. **Safety review:** No use-after-free, no stale leases, no silent degradation
5. **Maintenance ownership:** Clear owner for ongoing maintenance
6. **Clean PTX separation:** No collision with active P3 work

### Abort criteria (for selective algorithmic reimplementation)

A prototype is aborted if:
1. **Correctness fails:** Cannot achieve bit-exact or tolerance-bounded results
2. **Target coverage fails:** Does not work on RTX 5060 Ti or V100
3. **Performance fails:** No measurable performance improvement
4. **Safety fails:** Use-after-free, stale leases or silent degradation detected
5. **Maintenance ownership fails:** No clear owner for ongoing maintenance
6. **PTX separation fails:** Collision with active P3 work

### Future implementation branch

A future implementation branch can be created without modifying current backend contracts if:
1. All promotion criteria are met
2. All abort criteria are avoided
3. Owner approval is recorded
4. Design review is completed

## U3.6 — Close with go/no-go

### Decision

**NO-GO** for wholesale SASS backend adoption.  
**GO** for selective algorithmic reimplementation.

### What would change the decision

1. **Measured advantage:** Evidence that SASS provides measurable advantage over PTX for target workloads
2. **Maintenance justification:** Evidence that maintenance cost of SASS backend is justified by measured advantage
3. **Hardware deprecation:** Evidence that hardware support window for PTX is reduced (e.g., sm_80/sm_70 targets deprecated)
4. **New algorithmic improvements:** Evidence that new algorithmic improvements cannot be reimplemented in PTX

### No artificial implementation scope remains open

All tasks are complete:
- U0: Baseline refresh ✅
- U1: Drift tooling ✅
- U2: Backend compatibility matrix ✅
- U3: Selective-port architecture decision ✅
- U4.1-U4.9: Algorithmic research ✅

### Next steps

1. Prototype selected candidates (paged KV, DFlash/DSpark, kernel search)
2. Integrate prototypes into production (after promotion criteria met)
3. Revisit decision if revisit trigger is met

### Evidence class

All claims in this document are **source-inspected** from U2 (backend compatibility matrix) and U4 (algorithmic research). No independent reproduction or runtime observation was performed.
