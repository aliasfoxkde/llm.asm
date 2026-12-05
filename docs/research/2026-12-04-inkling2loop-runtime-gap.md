# Inkling2Loop runtime gap and acceptance contract

- **Date:** 2026-12-04
- **Status:** source-backed design contract; no `llm.asm` model implementation started
- **Task IDs:** P0.11b, P0.11c, P0.13a, P1.17, P1.18 and P1.19 complete; quant-format compatibility is next
- **Question:** What does the pinned Inkling2Loop reference runtime actually do, and what must be proven before this Qwen3-focused fork can claim Inkling CPU support?

## Summary

The T5500 reference runs establish that upstream llama.cpp v1.1.0 can load the pinned Inkling IQ3_S base and apply the pinned GGUF Pi LoRA on X5675 CPU. This fork still has no Inkling2Loop runtime. Its current model path expects a direct layer loop, fixed dense Qwen3-style attention/MLP tensors, and `.asmbin` Q8/Q4/F32 payloads. Inkling2Loop adds a 3-pass shared core with cross-pass message controllers, pass-specific KV and convolution state, custom relative/sink attention, and sigmoid top-8 MoE. These are model semantics, not kernel tuning parameters.

The pinned upstream build now has deterministic base/adapter token and top-k logits fixtures, and the official IQ3_S tensor metadata is independently cross-checked. The next safe task is a pure CPU reference for physical-layer to per-pass state-slot mapping. RTX and V100 work remains gated by P0.10 and P0.7.

## Pinned facts

The model manifest pins `thinkingmachines/Inkling-2-Mini` revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, architecture `inkling2_loop`, and a quantized IQ3_S GGUF from `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF` revision `f0da1097633dd7c2f5733e4077cff861be122245`. The IQ3_S artifact hash, 11,425,259,648-byte size, adapter revision/hash, and local T5500 runtime result are recorded in the [model manifest](../history/evidence/2026-12-04-inkling-model-manifest.json) and [P0.11a baseline](../history/2026-12-04-p0-11-inkling-reference-baseline.md).

The pinned config reports 24 physical layers, hidden size 2,304, intermediate size 1,152, 24 query heads / 8 KV heads of dimension 128, 128 experts with top-8 routing, no shared experts, a 1,024-token local window, and 201,024 padded vocabulary entries. The loop metadata is `[6,18)`, 3 fixed passes, gate rank 64, with attention residual block size 6. The three passes each revisit layers 6–17; thus the graph has 48 layer visits and the reference allocates 48 KV/recurrent cache slots (`24 + (3 - 1) * 12`). The loop core's physical weights are shared; later pass slots retain separate KV and convolution state.

## Reference semantics

The implementation facts below are from upstream llama.cpp **commit `171527522610996f5f0acf12334e185156ca8f44`**, the same source used for the CPU runs:

1. [Loop metadata validation, virtual cache slots, and tensor loading](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2-loop.cpp#L7-L70) validates the fixed/variable loop count, start/end boundaries, block alignment and gate rank; it creates distinct cache slots for repeated visits while aliasing shared physical weights.
2. [Loop graph construction](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2-loop.cpp#L76-L122) runs the prelude once, starts each pass from the prelude output, builds a bank from the previous pass, injects message controls into later passes, then runs the suffix once.
3. [Cross-pass control](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp#L254-L265) concatenates current state and message, RMS-normalizes with epsilon `1e-6`, projects through a rank-64 bottleneck, applies `tanh` gain/forget gates, and computes `(1 - forget) * current + gain * message`. Separate controls affect Q, K, V and FFN inputs.
4. [Layer graph](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp#L267-L426) uses recurrent convolution history/state, local and full-attention variants, Q/K/V/R projections, relative bias and attention sinks, log-scaled positions, QKV gating, residual-block mixing, and sigmoid-gated top-k MoE. A Qwen3 dense MLP is not equivalent.
5. The reference adapter check explicitly loaded **192 LoRA tensors** at scale 1.0 and generated a three-token fragment with the quantized IQ3_S base. It does not establish adapter quality or compatibility with the original unquantized checkpoint. See [P0.15a evidence](../history/2026-12-04-p0-15a-pi-adapter-reference-validation.md).

## Gap against this fork

| Area | Current fork evidence | Inkling requirement / gap |
|---|---|---|
| Model selection | [Exporter](../../scripts/export_weights.py#L514) is described and parameterized for Qwen3; [GGUF Q2 converter](../../scripts/gguf_q2_to_asmbin.py#L152) rejects any architecture other than `qwen3`. | Detect `inkling2_loop`, parse and validate loop/attention/MoE metadata, and fail closed on unsupported variants. |
| Compute graph | [CPU forward](../../shared/transformer.asm#L1058) iterates `CTX_N_LAYERS` directly and implements the fork's Qwen3-style projections, attention, SwiGLU dense MLP and residual path. | Add pass order, prior-pass messages, recurrent convolution, relative/sink attention, residual-block mixing and top-8 expert routing with tensor-level parity. |
| Runtime state | Current Qwen3 path owns one ordinary KV layer slot per layer; no loop-slot remapping or convolution history is present in that forward path. | Map 24 physical layers to 48 visits; share only weights and isolate all per-pass attention/recurrent state. Test prompt prefill, decode and cache reset independently. |
| Quantized weights | `.asmbin` v3 has Q8_0, Q4_0 and F32 descriptors; the pinned reference input is IQ3_S. | IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS and IQ1_S pass actual generic-reader parity ([P1.65](../history/2026-12-04-p1-65-iq3-s-reader-actual-tensors.md), [P1.69](../history/2026-12-04-p1-69-iq3-xxs-reader-actual-tensors.md), [P1.73](../history/2026-12-04-p1-73-iq2-xxs-reader-actual-tensors.md), [P1.77](../history/2026-12-04-p1-77-iq2-xs-reader-actual-tensors.md), [P1.81](../history/2026-12-04-p1-81-iq1-s-reader-actual-tensors.md)). IQ2_S has standalone source-backed decoding and synthetic oracle parity ([P1.82](../history/2026-12-04-p1-82-iq2-s-decoder.md)); actual tensor validation is next. Conversion and measured quality remain. Do not reinterpret these formats as Q4/Q8. |
| Tokenization/template | P1.124–P1.129 pin tokenizer/template hashes, match the eight-token raw prompt fixture, parse and render one HF template turn, and show that `add_generation_prompt` has no effect for this template. P1.130 verifies EOS/EOT 200006 and message-end 200010 in both GGUF variants. | A future runtime must honor this exact template and stop behavior. Pinned llama.cpp warns that EOS is absent from EOG, then inserts configured EOS/EOT IDs into the EOG set; the warning is not evidence that EOS is ignored. No independent `llm.asm` or llama.cpp rendered-chat token comparison has been run. |
| LoRA | No LoRA load/apply path exists in the current `.asmbin`/forward contract. | Load the pinned adapter, verify all 192 tensor mappings, scaling, and base compatibility; compare base and adapter independently. |
| Quality evidence | Existing P1.13/P1.14 quality evidence is Qwen3-specific. The 4-token Inkling adapter sample is not a semantic test. | Establish source-pinned base and adapter logits/token goldens, then compare logit error and a task/perplexity screen before claiming support. |

## Acceptance contract before implementation

- Preserve an upstream-generated deterministic tokenization fixture and final-logit reference for both base and adapter, with pinned model/adapter hashes, exact prompt, token IDs, context, sampling, runtime commit, backend, and output bytes.
- Add an Inkling-specific model/container schema with validation for architecture, physical layer count, loop range/count/rank, attention pattern, expert routing, quant types, vocabulary, tokenizer, and maximum context. Unsupported/missing fields must be rejected before inference.
- [x] Add deterministic CPU tests for layer-slot mapping, fixed pass count, prelude/core/suffix boundaries and pass-isolated KV/conv state ([P1.17](../history/2026-12-04-p1-17-inkling-loop-state-reference.md)).
- [x] Add deterministic CPU tests for cross-pass bank selection and rank-gate math ([P1.18](../history/2026-12-04-p1-18-inkling-control-reference.md)).
- [x] Validate actual loop controller/query tensor names and shapes against pinned source and IQ3_S metadata ([P1.19](../history/2026-12-04-p1-19-inkling-loop-tensor-contract.md)).
- Keep P0.7/P0.10 gates closed; the first feature lane is CPU-only and must pass on X5675 without AVX instructions before any accelerator work.
- Keep quality, base-vs-adapter behavior, and quantization acceptance separate. A successful load or a short generated fragment is not model-quality evidence.

The deterministic base and adapter fixtures are preserved in the [P0.11c report](../history/2026-12-04-p0-11c-inkling-reference-fixtures.md). The official IQ3_S metadata cross-check is recorded in [P0.13a](../history/2026-12-04-p0-13a-inkling-iq3s-metadata.md).

## Next task

P1.120–P1.121 completed actual/generic-reader parity for all 704 tensors in both pinned GGUF variants. P1.122 mapped all 699 layer tensors and five global tensors to exact source roles. P1.123 validated 24 GGUF metadata fields in each variant and corrected the chat-template digest. P1.124 confirmed the actual pinned tokenizer returns the same eight IDs as the upstream fixture and parsed the template syntax; it did not render the template. Next is **P1.125: evaluate an isolated tokenizer/template CLI seam** without enabling model weights/graph execution. **P1.61 — attempt a current-branch CPU-only SAFE_CPU baseline on the X5675** when the configured T5500 connection is reachable; it remains blocked before target inventory (see the [P1.61 blocker](../history/2026-12-04-p1-61-t5500-connectivity-blocker.md)). Do not run GPU work: P0.7 physical integration and P0.10 occupancy/safety gates remain closed. P1.60 records the fresh Fedora Qwen3 run; P0.11a remains an upstream Inkling reference.
