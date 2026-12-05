# Inkling CPU runtime boundary and delivery gates

- **Date:** 2026-12-05
- **Status:** design complete; implementation remains gated by the acceptance sequence below
- **Task:** P1.140
- **Scope:** define an isolated CPU path for the pinned Inkling2Loop model while preserving the existing Qwen3 `.asmbin` path.

## Boundary

Keep Inkling model selection and execution separate from the existing Qwen3 loader and forward pass. The current `.asmbin` v3 descriptor IDs encode a fixed Qwen3 topology; they must not be repurposed to imply Inkling support. The Inkling input boundary is the pinned GGUF plus its validated metadata sidecar. GGUF remains the source of tensor payloads and raw GGML type IDs; the sidecar supplies independently checked names, shapes, ranges, and provenance only.

The CPU implementation is divided into independently checkable modules:

1. **Model contract:** architecture/config, tokenizer/template/stop IDs, loop bounds/pass count, attention and expert metadata, tensor inventory and adapter/base identity. Reject unknown values and inconsistent records before allocating model state.
2. **Tensor source:** bounded GGUF reads and source-format decoders. Preserve raw type identity; never reinterpret an unsupported quant as Q4/Q8. Each decoder has synthetic and actual-payload oracle evidence before graph use.
3. **Graph and state:** Inkling-specific graph scheduling maps physical layers to visits, aliases shared weights, and owns pass-specific KV/convolution state. The Qwen3 direct layer loop remains untouched.
4. **CPU operators:** scalar correctness path first, with each stateful and numerical operator covered by fixed tensor/vector oracles. ISA-specific optimization is a later, separately gated implementation detail.
5. **Adapter and output:** optional LoRA is a distinct load/apply mode with base identity and all 192 tensor mappings checked. Produce deterministic logits and token output suitable for comparison to the pinned upstream fixture.

The seam between the shared GGUF reader and Inkling graph owns validated tensor views; the graph must not parse file bytes or infer layout from names. The CLI selects the architecture after metadata validation and dispatches to the corresponding runtime. Serving and existing Qwen3 flags retain their current behavior.

## Ordered implementation gates

| Stage | Deliverable | Required oracle / exit condition |
|---|---|---|
| A. Contract parser | Inkling-specific descriptor/config object from pinned GGUF metadata and sidecar | Valid base and adapter metadata accepted; malformed architecture, topology, offsets, duplicate names, type/shape mismatch and unsupported fields reject. No payload conversion or execution. |
| B. Graph/state harness | Pure CPU visit plan and allocated-state layout | Pinned 24-layer / 3-pass topology produces 48 visits and distinct recurrent/cache slots; weight aliases and resets are asserted; P1.17/P1.18 vectors remain the reference. |
| C. Tensor views and source decoders | Per-record views from the GGUF reader, then decoder registration only for proven source types | Every consumed tensor maps to exact pinned name/type/shape/range; decoder output agrees with independent oracle for synthetic and actual payload hashes. |
| D. Operator slices | Scalar operators integrated into the Inkling graph in source-defined order | Controller, attention, convolution/recurrent state, residual mixing and top-8 routing each pass deterministic intermediate tensor comparisons against pinned upstream instrumentation or independently transcribed equations. No partial model-support claim. |
| E. Minimal end-to-end base | CPU prompt path through tokenizer, all 24 physical layers and three passes | Exact fixture token IDs and reset/repeat behavior; complete next-token top-logit parity against pinned upstream base fixture at declared tolerance. This is the first runtime support gate. |
| F. Adapter mode | Apply pinned Pi LoRA on the same base runtime | Exact base revision compatibility evidence, 192 tensor mapping/scaling checks, and independent adapter top-logit parity. Base mode continues to pass. |
| G. Quality and performance | Broader prompt/task quality screen, then CPU benchmarks on Fedora and T5500 | Predeclared quality thresholds pass; raw fixed-token benchmark captures affinity, threads, build, model hashes and memory. T5500 result requires target-side rerun; Fedora cannot substitute for it. |

## Evidence status update — 2026-12-05

| Stage | Current evidence | Remaining acceptance gap |
|---|---|---|
| A. Contract parser | P1.141 validates the pinned 704-record inventory, sidecar, tokenizer/input contract, adapter metadata and export parity. | Runtime loader integration remains unimplemented. |
| B. Graph/state harness | P1.17 models the pinned 24-layer/3-pass visit plan, 48 state slots, shared physical weights and pass isolation. | No executable Inkling graph consumes those visits or allocates the actual model state. |
| C. Tensor views/decoders | P1.144–P1.148 validate all 704 GGUF tensor records and actual payload decode hashes, including the full Q5_K `output.weight`. P1.164–P1.171 validate one actual row, capture the model-derived activation, then run the assembly Q8_K quantizer and Q5_K matvec over all 200,058 unpadded output rows against pinned upstream logits. | P1.172 adds a typed C row-range view boundary that accepts caller-validated Q5_K metadata and bounded payloads. P1.173–P1.174 validate every observed Q5_K matrix multiply through it for the fixed prompt. No GGUF/sidecar loader or graph yet binds the validated catalog to this API, and P1.175 confirms the graph uses 15 GGML source types across 785 named matrix uses; Q6_K is the largest non-F32 category with 119 uses across 49 tensors. Other quantized tensor formats still lack Inkling runtime decoder/graph registration. P1.171 validates the output head only; graph code still does not bind the validated typed tensor views into model-specific layer projections or recurrent state. |
| D. Operator slices | P1.150–P1.162 provide scalar controller, residual-mix, convolution/state, attention/sink, MoE/SITU, Q/K clipping and attention-output/residual equations with independent C traces. P1.173–P1.185 validate actual quantized projection uses and indexed expert projections. P1.192–P1.203 validate all four recurrent convolution roles against captures, bind roles and visits to C dispatch, check chunk/reset continuity, and exercise layer-11 shared state across all three passes. P1.205 validates model-backed layer-11 Q clipping/tau; P1.206 audits R capture feasibility; P1.207 validates BF16 R projection/clipping; P1.208 maps and captures relative-table and sink nodes at slots 11/29/41. | Controller/residual mixing, relative-bias and sink arithmetic/subtraction, softmax/attention, K clipping, QKV gating, and MoE/SITU routing/aggregation remain uncomposed with model intermediates in one graph visit. Current model captures are CPU oracle slices, not an executable graph. P1.209 validates table/sink arithmetic; P1.210 will validate their subtraction. Stage D is still not passed. |
| E. Minimal base inference | No `llm.asm` Inkling graph or end-to-end logits run. | Tokenizer-to-graph execution through 24 physical layers/three passes and top-logit parity against the pinned fixture. |
| F. Adapter | P1.138 validates exported adapter tensor payload parity only. | Runtime base compatibility and LoRA application/parity are unimplemented. |
| G. Quality/performance | P1.126/127 provide Qwen3 CPU baselines only; upstream llama.cpp has the Inkling reference baseline. | No `llm.asm` Inkling quality or performance result; target refresh remains gated by T5500 reachability and GPU safety/occupancy. |

P1.165 established a source-backed activation bridge using the pinned upstream layer-input API. The final RMS-normalized state at logical layer 48 was captured from the fixed prompt. P1.171 then used baseline-safe assembly Q8_K activation quantization and streamed every unpadded Q5_K output vocabulary row in bounded blocks; P1.172 repeated the projection through the typed row-range API. The resulting softcapped logits match pinned upstream within `4.01e-5`. Even a complete head projection will not pass Stage D: that gate still requires actual multidimensional attention/MoE/state operator contracts and graph integration.

Do not start a speculative optimized kernel before its operator stage has an oracle. Do not begin GPU, Volta stress or hybrid scheduling from these CPU gates; those require their own P0 safety and architecture prerequisites.

## Risks and constraints

- The exact training-time base revision is not pinned in the public adapter recipe. The public base file fingerprint is stable across the examined snapshots, but that does not establish the exact training job revision. Record this as an unresolved compatibility fact until a source-backed resolution exists.
- The pinned source tensors include formats beyond current native `.asmbin`; an available generic reader decoder is not equivalent to graph execution support. Enable only formats proven for every tensor the graph consumes.
- T5500 remote access is currently unavailable. Develop and validate CPU-only stages on Fedora, then repeat the supported binary and parity path on X5675 when reachable; do not report cross-target completion early.
- Existing Qwen3 behavior is the regression guard. Every stage that changes shared code must run its current CPU and serving regressions before merge.
- Model payloads need not be copied into the repository. Keep immutable manifests and hashes; use bounded temporary reads for oracle work.

## Evidence and links

- [P1.139 runtime readiness](../history/2026-12-05-p1-139-inkling-runtime-readiness.md)
- [Inkling2Loop runtime gap and source-backed acceptance contract](../research/2026-12-04-inkling2loop-runtime-gap.md)
- [P1.132 metadata sidecar format](../formats/inkling-sidecar-v1.md)
- [P1.138 PEFT/vLLM tensor parity](../history/2026-12-05-p1-138-adapter-export-parity.md)
- [Pinned model input contract](../history/2026-12-05-p1-128-inkling-model-input-contract.md)
