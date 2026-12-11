# U4.3 — llama.cpp algorithmic deep-dive

**Task:** U4.3 — Deep-dive llama.cpp  
**Source pin:** ggml-org/llama.cpp master at 218c576c89c83293a58d2d6169a93c0ec39c8b1a  
**Capture date:** 2026-12-08  
**Evidence class:** source-inspected from existing research notes. No independent reproduction or runtime observation was performed.

## Executive summary

llama.cpp is the most useful **portable implementation/reference** for GGUF semantics, tensor quantization, CPU/GPU fallback, MoE expert caching and a broad set of speculative-decoding methods. Its code and tests can establish independent numerical oracles for the fork's NASM/PTX implementation.

**Key transferable patterns:**
1. GGUF as a defined container format with explicit metadata, tensor types and quantization contracts
2. MoE cache plus CPU share with direct-I/O staging for large models
3. Speculative algorithms as distinct families (DFlash2, DSpark, EAGLE-3, n-gram) with explicit metadata
4. Recent model fixes as a moving architecture signal requiring pin refresh before comparison
5. Portable oracle role: validate fork's arithmetic against llama.cpp's reference implementation

## 1. GGUF and quantization semantics

### Documented behavior

llama.cpp/ggml is the first comparison point for:
- GGUF metadata, tensor type traits, quant block layouts
- Dequantization behavior, row-dot operators
- Model tensor naming and architecture dispatch

Use its code and tests to understand file compatibility and establish independent numerical oracles. Do not assume that a model loading in llama.cpp automatically maps to an equivalent tensor layout or execution graph in this fork.

### Transferable principle

Maintain separate maturity fields for:
- GGUF parsing
- Quant type recognition
- Payload and scale decoding
- Row-dot or matrix operator
- Model loader and tensor-role mapping
- Architecture graph execution
- Tokenizer/template handling
- Adapter semantics
- End-to-end output parity

A tensor type reader is not a model loader. A loader is not an architecture runtime. A layer-local capture harness is not autoregressive inference.

### Active phase overlap

Existing model format work owns artifact schema. This research informs future design but does not implement.

**Recommendation:** Use llama.cpp as a portable oracle for GGUF semantics and quantization validation. Establish independent numerical oracles before implementing fork-specific operators.

## 2. MoE cache plus CPU share and direct-I/O staging

### Documented behavior

The recent MoE direct-I/O change describes a hybrid cache-miss path:
- GPU cache hits execute on the device
- An optional CPU share computes some host-resident misses while the GPU computes hits
- Remaining misses are uploaded to the device
- For models larger than RAM, the reader can use direct/unbuffered I/O into a ring of pinned slots
- Multiple read threads fill slots and uploads begin as soon as a slot is ready, overlapping storage reads and PCIe transfers
- Direct I/O is selected only in the regime where pageable mmap faults become more expensive than the direct path, and it can be forced for experiments

The documented threshold is tied to model memory relative to available RAM/cgroup memory. The 64 MiB-per-GPU pinned ring and eight-reader policy are implementation choices for that project, not values to copy blindly.

### Transferable design principles

**State ownership:**
- GPU cache owner: device memory manager (hit/miss tracking)
- CPU share owner: host memory manager (resident expert tracking)
- Direct-I/O ring owner: storage reader (pinned slot lifecycle)
- Upload scheduler owner: PCIe transfer manager (slot-ready queue)

**Synchronization boundaries:**
- Cache hit/miss decision: after routing, before execution
- CPU share execution: concurrent with GPU hit computation
- Slot-ready signal: after direct-I/O completion, before upload start
- Upload completion: after PCIe transfer, before expert consumption

**Failure paths:**
- Cache miss with no CPU share: upload to device, wait for completion
- Direct-I/O failure: fallback to pageable mmap, retry
- Upload failure: retry with backoff, mark expert unavailable
- Ring exhaustion: block until slot available, timeout policy

### Numerical correctness concern

CPU/GPU overlap can change numerical summation order if:
- CPU and GPU compute different experts for the same visit
- Results are combined in different order than sequential execution
- Floating-point accumulation differs between CPU and GPU paths

**Mitigation:**
- Ensure each visit's expert computation is deterministic regardless of placement
- Use fixed accumulation order within each expert
- Validate that CPU and GPU paths produce bit-exact or tolerance-bounded results for the same expert

### Active phase overlap

P3.13 (staging/promotion) owns implementation. This research informs future design.

**Recommendation:** Extract the hybrid cache-miss path and direct-I/O staging as design reference. Do not create parallel implementation. Compare with existing P3 evidence before proposing changes. The 64 MiB ring and eight-reader policy are llama.cpp-specific; derive fork values from measured hardware characteristics.

## 3. Speculative algorithms are distinct

### Documented methods

The current llama.cpp speculative guide distinguishes:
- **Standalone draft models:** Separate small model generates drafts
- **EAGLE-3 drafts:** Uses target hidden states for draft generation
- **DFlash block diffusion:** Block-wise diffusion-based drafting
- **DFlash2:** Local convolution and candidate selector
- **DSpark:** Semi-autoregressive Markov head
- **LiliCorr:** Candidate scoring method
- **n-gram and suffix lookup:** Pattern-based drafting from context

### Critical distinction

DFlash2's selector and DSpark's Markov head are **different learned mechanisms**. They require different head metadata, verification and sampling logic. The guide documents probabilistic draft sampling via rejection sampling. The target model must remain distribution-correct even when draft tokens are accepted or rejected.

### Transferable principle

The fork must not implement all speculative families behind a single ambiguous "draft" interface. Define explicit algorithm IDs and draft metadata schemas.

**Required metadata per algorithm:**
- Algorithm ID (dflash2, dspark, eagle3, ngram, etc.)
- Draft model architecture and weights
- Head metadata (selector weights, Markov parameters, etc.)
- Verification method (greedy, probabilistic, rejection sampling)
- State injection points (hidden states, KV cache, recurrent state)
- Acceptance/rejection semantics
- Rollback contract for rejected drafts

### Active phase overlap

PR #1 and #2 own speculative decoding research and implementation.

**Recommendation:** Extract the requirement for explicit algorithm families and metadata schemas. Do not duplicate PR #1/#2 work. Use llama.cpp's guide as a reference for distinguishing methods.

## 4. Recent model fixes as a moving architecture signal

### Documented behavior

The pinned current history includes a Qwen4 experimental fused-QKV fix. This is a reminder that model tensor grouping and source semantics evolve; refresh upstream and pin model revisions before comparing a format or operator path.

### Transferable principle

Do not assume a Qwen4 architecture stays fixed because an earlier checkpoint parsed. Model implementations evolve:
- Tensor grouping and fusion patterns change
- Operator semantics may be refined
- Quantization layouts may be adjusted
- Architecture dispatch logic may be updated

**Validation requirement:**
- Pin exact model revision before comparing format or operator paths
- Refresh upstream when investigating model support
- Record model revision, tensor roles and source paths for every comparison
- Distinguish "parsed successfully" from "executes correctly" from "produces quality output"

### Active phase overlap

P1 (Inkling operator validation) and P7 (runtime integration) own model execution. PR #1/#2 own model research.

**Recommendation:** Always pin model revisions before comparison. Use llama.cpp's recent fixes as a signal that model semantics are not static.

## 5. Portable oracle role

### Why llama.cpp matters for this fork

llama.cpp provides:
1. **Reference implementation:** Well-tested CPU/GPU inference with broad model support
2. **Numerical oracles:** Independent validation of arithmetic correctness
3. **Format reference:** GGUF semantics, quantization layouts, tensor naming
4. **Algorithm reference:** Speculative decoding methods, MoE caching, CPU/GPU fallback
5. **Test coverage:** Extensive test suite for operators, models and end-to-end inference

### How to use as an oracle

**For arithmetic validation:**
- Run llama.cpp on the same model, prompt and sampling parameters
- Compare logits, token sequences and quality metrics
- Use tolerance-bounded comparison for floating-point differences
- Investigate top-1 flips with near-ties (reference top-2 gap)

**For format validation:**
- Parse the same GGUF file in both implementations
- Compare tensor names, dimensions, types and offsets
- Validate quantization payloads and scales
- Check tokenizer and template handling

**For algorithm validation:**
- Implement the same speculative method in both
- Compare draft acceptance rates and output distributions
- Validate state injection and rollback semantics
- Check probabilistic sampling correctness

### Limitations as an oracle

- **Hardware mismatch:** llama.cpp targets different GPUs/CPUs than the fork
- **Implementation differences:** Different optimization strategies may produce different rounding
- **Model support gaps:** Not all fork-specific models may be supported in llama.cpp
- **Performance differences:** Throughput/latency comparisons require matched conditions

### Active phase overlap

P1 (operator validation) and P2/P3 (GPU/memory work) can use llama.cpp as a reference. This workstream does not implement oracles.

**Recommendation:** Establish llama.cpp as a portable oracle for arithmetic and format validation. Use it to cross-check fork implementations before promoting to production.

## 6. Transfer matrix summary

| Concept | Transfer value | Active owner | Recommendation |
|---|---|---|---|
| GGUF semantics | High | Model format work | Use as portable oracle for format validation |
| Quantization layouts | High | Quantization work | Establish independent numerical oracles |
| MoE cache + CPU share | Medium | P3.13 | Extract design reference, no parallel implementation |
| Direct-I/O staging | Medium | P3.13 | Derive fork values from measured hardware |
| Speculative families | High | PR #1, #2 | Extract explicit algorithm IDs and metadata schemas |
| Model fix signal | Medium | P1, P7, PR #1/#2 | Always pin model revisions before comparison |
| Portable oracle role | High | P1, P2, P3 | Use for arithmetic and format validation |

## 7. Limitations and next steps

### Limitations

1. **Repository access:** Analysis based on existing research notes. No independent inspection of llama.cpp source at the pinned commit.
2. **Hardware mismatch:** llama.cpp targets different hardware than the fork's Volta/legacy x86 targets.
3. **Implementation details:** Exact kernel implementations and optimization strategies not available for inspection.
4. **Active work overlap:** Multiple phases (P1, P2, P3, P7) and PRs (#1, #2) own overlapping areas.

### Next steps

1. Complete U4.4 (tinygrad) and U4.5 (LiteRT) deep-dives
2. Produce cross-project transfer matrix (U4.6)
3. Select no more than three prototype candidates (U4.7)
4. Record independent prototype contracts (U4.8)
5. Integrate conclusions into U3 ADR (U4.9)

### Evidence class

All claims in this document are **source-inspected** from the existing research notes at docs/upstream/research/2026-12-08-algorithmic-reference-projects.md. No independent reproduction or runtime observation was performed.
