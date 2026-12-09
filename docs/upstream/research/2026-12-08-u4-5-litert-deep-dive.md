# U4.5 — LiteRT/LiteRT-LM algorithmic deep-dive

**Task:** U4.5 — Deep-dive LiteRT/LiteRT-LM  
**Source pins:** LiteRT at c66332f44f779162a453d791abd465a11b8fbbdb; LiteRT-LM at a06adfc2a74c3d7dc6aa8ed7ab6cdf862610297a  
**Capture date:** 2026-12-08  
**Evidence class:** source-inspected from existing research notes. No independent reproduction or runtime observation was performed.

## Executive summary

LiteRT and LiteRT-LM provide **future mobile and accelerator boundaries**. LiteRT is a general edge inference runtime with CPU, GPU and accelerator delegates. LiteRT-LM is the separate LLM orchestration and execution layer built on LiteRT.

**Key transferable patterns:**
1. Out-of-tree accelerator plugin pattern with stable C ABI
2. Capability detection must be explicit and model/operator-specific
3. Accelerator-specific compilation isolated from runtime dispatch
4. ABI versions and optional function tables must fail safely
5. Unsupported operations should take a tested fallback rather than partially executing

## 1. Keep the projects distinct

### Critical distinction

**Do not infer LLM support, tokenizer, conversation, speculative decoding or MoE runtime capability from the LiteRT core repository alone.**

LiteRT:
- General edge inference runtime
- CPU, GPU and accelerator delegates
- Model compilation and partitioning

LiteRT-LM:
- Separate LLM orchestration and execution layer
- Built on LiteRT
- LLM-specific features (tokenizer, conversation, speculative decoding)

### Transferable principle

Maintain separate maturity fields for:
- Core runtime capabilities
- LLM-specific capabilities
- Accelerator delegate coverage
- Model/operator support

**Recommendation:** Treat LiteRT-LM as an external comparison harness, not a substitute for native llm.asm portability work.

## 2. Out-of-tree accelerator plugin pattern

### Documented behavior

LiteRT separates model compilation/partitioning from on-device execution using two plugin surfaces:

**Compiler plugin:**
- Inspects graph ops/tensors
- Selects supported subgraphs
- Produces vendor executable content

**Dispatch library:**
- Creates device contexts
- Declares buffer requirements
- Binds buffers/sync fences
- Executes the compiled subgraphs

### Stable C ABI

LiteRT uses a stable C ABI with:
- Versioned, append-only callback tables
- Interfaces advertise struct size and version
- Clients check that a function pointer exists within the supported structure size before calling it
- Vendor plugin does not need to link against the LiteRT runtime library directly

### Fallback behavior

Unsupported ops remain in the parent graph for CPU or GPU execution, with buffer and synchronization handoff at partition boundaries.

### Transferable principles

1. **Capability detection must be explicit and model/operator-specific**
   - Do not assume delegate coverage from SoC brand
   - Verify exact operator coverage per model
   - Test fallback paths explicitly

2. **Accelerator-specific compilation should be isolated from runtime dispatch**
   - Separate compilation from execution
   - Clear boundary between vendor code and runtime

3. **ABI versions and optional function tables must fail safely**
   - Check struct size before calling
   - Handle missing function pointers gracefully
   - Version callback tables append-only

4. **Each delegated subgraph needs clear input/output buffer and fence ownership**
   - Explicit buffer lifetime management
   - Synchronization fence ownership
   - No hidden dependencies

5. **Unsupported operations should take a tested fallback rather than partially executing**
   - Fail-closed approach
   - Tested fallback paths
   - No silent degradation

6. **Do not make the application depend on vendor headers across the whole codebase**
   - Isolate vendor dependencies
   - Stable ABI boundary
   - Minimal vendor surface area

### Active phase overlap

P6 mobile feasibility track. This research informs future design but does not implement.

**Recommendation:** Extract the out-of-tree accelerator plugin pattern. Do not add LiteRT as a dependency to the NASM inference path. Use as reference for future mobile backend boundary.

## 3. LiteRT-LM and NPU metadata

### Documented behavior

LiteRT-LM's current source describes:
- NPU executor metadata in the model bundle
- Several hand-written NPU paths disabled unless enabled by bundle metadata or runtime flags

This is a useful **fail-closed approach**:
- NPU-specific greedy sampling, masking, cache updates and PLE acceleration should not be assumed valid for every model/device

### Critical distinction

The code includes Qualcomm LiteRT option headers, but that alone is not proof that a particular Snapdragon handset or all model ops are supported.

### Validation requirement

For the user's Snapdragon 6 Gen 3 / SM6475 target, verify:
- Exact SoC
- QNN SDK
- Android driver
- Available accelerator backend
- Operator coverage
- Supported tensor formats
- Memory sharing
- End-to-end model path

**Treat CPU ARM64 as the initial baseline.**

### Active phase overlap

P6 mobile feasibility track. This research informs future design but does not implement.

**Recommendation:** Use fail-closed approach for NPU metadata. Verify exact SoC/driver/operator coverage before claiming support. Do not infer support from Qualcomm brand or another Snapdragon model.

## 4. Transfer matrix summary

| Concept | Transfer value | Active owner | Recommendation |
|---|---|---|---|
| Out-of-tree accelerator plugin | Medium | P6 mobile feasibility | Extract pattern, do not add dependency |
| Stable C ABI | Medium | P6 mobile feasibility | Extract versioning and fail-safe principles |
| Capability detection | High | P6 mobile feasibility | Extract explicit model/operator-specific detection |
| Fallback behavior | High | P6 mobile feasibility | Extract tested fallback paths |
| NPU metadata | Medium | P6 mobile feasibility | Extract fail-closed approach |

## 5. Limitations and next steps

### Limitations

1. **Repository access:** Analysis based on existing research notes. No independent inspection of LiteRT/LiteRT-LM source at the pinned commits.
2. **Hardware mismatch:** LiteRT targets mobile/accelerator hardware, not the fork's Volta/legacy x86 targets.
3. **Implementation details:** Exact compiler passes and optimization strategies not available for inspection.
4. **Active work overlap:** P6 mobile feasibility track owns overlapping areas.

### Next steps

1. Produce cross-project transfer matrix (U4.6)
2. Select no more than three prototype candidates (U4.7)
3. Record independent prototype contracts (U4.8)
4. Integrate conclusions into U3 ADR (U4.9)

### Evidence class

All claims in this document are **source-inspected** from the existing research notes at docs/upstream/research/2026-12-08-algorithmic-reference-projects.md. No independent reproduction or runtime observation was performed.
