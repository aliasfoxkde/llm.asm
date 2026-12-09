# U4.4 — tinygrad algorithmic deep-dive

**Task:** U4.4 — Deep-dive tinygrad  
**Source pin:** tinygrad/tinygrad master at 3357fd6231c9e986e80b34ef155d6dbbcf6507a  
**Capture date:** 2026-12-08  
**Evidence class:** source-inspected from existing research notes. No independent reproduction or runtime observation was performed.

## Executive summary

tinygrad is an excellent **research environment** for testing whether an operator fusion, tile schedule or data layout is mathematically valid before a hand-written PTX implementation is attempted. Its compiler IR, graph/JIT execution and device code generation provide a prototyping oracle.

**Key transferable patterns:**
1. Tensor IR and lowering passes for mathematical validation
2. BEAM search over kernel implementations for schedule optimization
3. DSpark verification with explicit acceptance rules
4. Custom-kernel eligibility and fallback for staged specialization
5. Prototyping oracle role: validate schedules before PTX implementation

## 1. Graph and kernel development model

### Documented behavior

tinygrad combines:
- Tensor semantics
- Compiler IR
- Graph/JIT execution
- Device code generation

Its project documentation describes:
- Lowering passes
- Scheduling
- BEAM search over kernel implementations

### Transferable principle

Use tinygrad as a **prototyping oracle** for:
- Generating candidate tile/split/warp layouts
- Estimating register/shared-memory costs
- Inspecting intermediate IR and generated device code
- Comparing candidate schedules with a small deterministic oracle
- Independently porting only a proven useful schedule

### Critical distinction

**Do not import its tensor compiler or create a general compiler subsystem in llm.asm.** The project's low-level constraints and intended zero-runtime footprint are different.

### Active phase overlap

Separate future kernel-tuning phase. This research informs future design but does not implement.

**Recommendation:** Use tinygrad as a prototyping oracle for kernel schedules. Validate against llama.cpp and a pinned reference implementation before PTX implementation.

## 2. DSpark and verification

### Documented behavior

The DSpark commit adds:
- Target-hidden-state capture
- DFlash-style block drafter
- Markov context/head
- Draft verification helper

Its verifier includes:
- Greedy comparison
- Probabilistic acceptance/rejection behavior

### Transferable principle

Extract the **mathematical acceptance rules**, tensor shapes and state commits into a small independent specification.

**Required specification:**
- Draft generation algorithm (block-wise, Markov head)
- Target-state injection points
- Acceptance/rejection semantics (greedy, probabilistic)
- Rollback contract for rejected drafts
- State mutation boundaries

### Validation requirement

Validate against:
- llama.cpp reference implementation
- A pinned reference implementation
- Do not take a single framework implementation as the sole oracle

### Active phase overlap

PR #1 and #2 own speculative decoding research and implementation.

**Recommendation:** Extract mathematical acceptance rules and tensor shapes. Do not duplicate PR #1/#2 work. Use tinygrad's DSpark implementation as a reference for understanding block proposals and draft recovery.

## 3. Optional custom-kernel fallback

### Documented behavior

The LLM implementation supports:
- Custom quantized kernels for eligible devices
- Fallback to the general tensor math path when the custom route is unavailable or ineligible

### Transferable principle

This is a useful model for **staged kernel specialization**:
- Keep a readable reference path
- Define eligibility by shape/type/device
- Reject silent changes to numerical behavior

**Eligibility criteria:**
- Shape constraints (dimensions, alignment)
- Type constraints (dtype, quantization)
- Device constraints (compute capability, memory)
- Operator constraints (supported ops, fusion patterns)

### Fallback behavior

When custom kernel is ineligible:
- Fall back to general tensor math path
- Do not silently change numerical behavior
- Log eligibility decision for debugging

### Active phase overlap

P1 (operator validation) and P2/P3 (GPU/memory work) own kernel implementation.

**Recommendation:** Extract the staged specialization pattern. Define eligibility criteria explicitly. Keep readable reference path. Do not create parallel implementation.

## 4. Transfer matrix summary

| Concept | Transfer value | Active owner | Recommendation |
|---|---|---|---|
| Tensor IR and lowering | Medium | Future kernel-tuning phase | Use as prototyping oracle, do not import compiler |
| BEAM search | Medium | Future kernel-tuning phase | Extract schedule optimization principles |
| DSpark verification | High | PR #1, #2 | Extract mathematical acceptance rules |
| Custom-kernel fallback | Medium | P1, P2, P3 | Extract staged specialization pattern |
| Prototyping oracle role | High | Future kernel-tuning phase | Validate schedules before PTX implementation |

## 5. Limitations and next steps

### Limitations

1. **Repository access:** Analysis based on existing research notes. No independent inspection of tinygrad source at the pinned commit.
2. **Hardware mismatch:** tinygrad targets different hardware than the fork's Volta/legacy x86 targets.
3. **Implementation details:** Exact compiler passes and optimization strategies not available for inspection.
4. **Active work overlap:** Multiple phases (P1, P2, P3) and PRs (#1, #2) own overlapping areas.

### Next steps

1. Complete U4.5 (LiteRT/LiteRT-LM) deep-dive
2. Produce cross-project transfer matrix (U4.6)
3. Select no more than three prototype candidates (U4.7)
4. Record independent prototype contracts (U4.8)
5. Integrate conclusions into U3 ADR (U4.9)

### Evidence class

All claims in this document are **source-inspected** from the existing research notes at docs/upstream/research/2026-12-08-algorithmic-reference-projects.md. No independent reproduction or runtime observation was performed.
