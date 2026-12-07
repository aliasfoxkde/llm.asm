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
| C. Tensor views/decoders | P1.144–P1.148 validate all 704 GGUF records and actual payload decode hashes; P1.164–P1.174 validate the Q5_K output head and observed uses; P1.175 maps 1,073 graph matrix operations; P1.176–P1.185 validate Q6_K/Q4_K and IQ4_NL indexed routes. P1.245–P1.249 add and validate a baseline-safe IQ3_XXS×Q8_K row/range/indexed C API across 192 routes and 442,368 outputs. | The validated tensor catalog remains metadata-only with `runtime_executable=false`; no GGUF/sidecar loader binds payloads to the operator APIs. Multiple source formats and layer roles lack native runtime registration. P1.249 proves an oracle operator, not model loading or graph scheduling. |
| D. Operator slices | P1.150–P1.162 provide scalar equation references; P1.173–P1.249 add model-backed projection and recurrent/operator slices, including all IQ3_XXS gate/up routes at layer 11. P1.251 adds a scalar C SITU operator matching all three captures; P1.252 composes indexed IQ3_XXS projection and C SITU over all three layer-11 visits. P1.192–P1.203 bind recurrent convolution APIs to captured roles/visits. | These remain standalone CPU oracle slices; there is no executable Inkling graph composing tensor loading, attention/state, expert routing, SITU/down projection and output. Stage D is not passed. P1.253 confirms the activation and route contract; P1.254 composes actual IQ3_XXS, SITU and IQ4_NL tensors across 192 routes and three visits; P1.255 confirms weighted outputs must be reduced in top-k selection-position order (descending biased-score rank), not numeric expert-ID order, before recurrent convolution; P1.256 implements and validates top-k ordered weighted reduction; P1.257 composes actual C down-projection outputs through weighted aggregation; P1.258 connects actual gate/up, SITU, down projection, top-k weighted aggregation and role/visit-bound recurrent convolution at layer 11; P1.259 confirms remaining Stage D gap is joining independent attention/state and FFN slices with a host graph/scheduler. P1.260 bridges composed FFN output to pinned `ffn_out`; P1.261 will define the one-visit attention/state plus FFN host integration harness. |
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


## 2026-12-06 connector audit update

P1.265 composes the later-pass state-mix/control/RMS evidence with the validated C FFN branch in one deterministic invocation, but it still validates separate pinned captures rather than executing a physical layer. P1.266 initially described the payload gap too broadly; P1.270 confirms that Python `InklingTensorCatalog`/`VerifiedTensorPayloads` validate all 704 records and provide bounded raw reads. The missing layer is a C/runtime binder from those validated descriptors and buffer lifetimes to operator views, plus a graph scheduler. P1.267/P1.268 subsequently add shared C loop-control and RMS/weight operators. The next bounded implementation is P1.267: a checked baseline-safe C elementwise controller validated against actual P1.263 F32 operands at slots 29/41. This does not pass the loader/runtime, full-model, GPU, adapter, or quality/performance gates.

P1.270 sets the next narrow connector gate: bind only the actual layer-11 IQ3_XXS and IQ4_NL tensors through the validated catalog/reader, retain the payload buffers across C view use, and re-run existing parity. This does not make the whole model runtime executable.

## P1.360 typed tensor-to-operator integration contract — 2026-12-07

P1.359 confirmed the current C BF16 API receives a caller-constructed `inkling_bf16_tensor_range`; the only in-tree caller is a benchmark. The Python catalog validates tensor identity/ranges and the verified reader owns bounded reads, but it deliberately does not claim executable runtime status. A safe first production seam therefore needs an explicit owner between those systems.

### Contract

1. **GGUF/catalog authority:** retain the existing pinned source hash, architecture metadata, tensor inventory and sidecar checks. A catalog record alone is not a payload pointer. Unsupported type IDs and shape/layout mismatches fail before operator invocation.
2. **Payload lifetime:** the future model context owns the read-only mapping or copied row payload for the entire operator call. No tensor-view pointer may outlive that context, and the source file must remain immutable while mapped (device/inode/size identity alone does not detect in-place content changes). Range offsets and byte lengths are overflow-checked against the GGUF file size before view construction.
3. **Typed view construction:** the binder creates `inkling_bf16_tensor_range` only for a source record with raw GGML type 30, rank 2, exact GGUF dimensions `[input_width, output_rows]`, exact BF16 byte length, and a bounded row subrange. The existing operator remains responsible for its own shape/range contract checks; it does not parse GGUF or trust a tensor name as layout.
4. **Graph callback ownership:** an Inkling-specific callback selects the catalog record from a validated graph descriptor, constructs the typed view, calls the generic CPU operator, and propagates a nonzero status without committing partial model state. Qwen3 loader/graph code is not modified to pretend that Inkling tensors fit its `.asmbin` descriptors.
5. **Dispatch and fallback:** the generic API remains the sole dispatch choice; AVX2 requires linked NASM plus CPU/OS support, while SSE2 remains the baseline. The production-linked baseline object must pass `audit_isa.py --no-avx`; AVX instructions stay isolated in the optional NASM object.
6. **First acceptance harness:** one pinned layer-0 BF16 projection must load its actual payload through the same catalog/range owner, construct the view, invoke the callback, and match both the saved upstream callback and existing standalone operator output within the established `1e-5` bound. Guard bytes, malformed type/rank/shape/range, stale model hash, missing payload and callback failure must reject without modifying output/state. Run on Ryzen and X5675; no generation or model support claim follows from this slice.

### Explicit non-goals

This contract does not define complete graph scheduling, tokenization, recurrent state, other quant decoders, adapter execution, generation, semantic quality, GPU execution or hybrid scheduling. Those remain gated by P1.140 stages A–G and P0/P2 prerequisites. See [P1.359 reachability audit](../history/2026-12-07-p1-359-bf16-production-reachability.md).
