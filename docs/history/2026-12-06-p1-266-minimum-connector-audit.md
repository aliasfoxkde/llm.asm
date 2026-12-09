# P1.266 minimum CPU connector audit

## Findings

P1.265 now validates the captured state-mix/control/RMS chain alongside the C expert FFN branch. The command still consumes separate pinned captures and fixed artifact paths; it does not execute a physical Inkling layer.

The existing C APIs are operator-level boundaries. For example, the IQ3_XXS indexed projection and IQ4_NL row projection accept raw payload pointers and caller-provided dimensions; their headers explicitly require the caller to validate model identity and parent tensor offsets. Dispatch and aggregation accept arrays, and the recurrent convolution API accepts caller-owned state/role slices. These APIs do not open GGUF records, resolve names into payloads, allocate Inkling graph state, or schedule layer visits.

Correction from P1.270: the repository does have a Python `InklingTensorCatalog` and `VerifiedTensorPayloads` reader. It validates the complete 704-record metadata chain, full-file SHA256, file identity/mutation, and bounded raw ranges. The accurate remaining gap is that this Python reader is deliberately non-executable and no C/runtime binder connects its descriptors and payload lifetimes to the operator APIs. The existing `.asmbin` path remains Qwen3-specific. At the time of this audit, the repository also had Python reference/orchestration for loop control and RMS but no matching checked C operators in `shared/`.

## Minimum next code slice

P1.267 should implement only the captured elementwise control equation in baseline-safe C:

`output = (cur - forget_gate * cur) + gain_gate * message`

Inputs are the actual P1.263 F32 capture operands at slots 29/41. Acceptance should include exact source-order F32 behavior, shape/count and overlap checks, finite/overflow handling, no partial output on error, an independent scalar reference, and a no-AVX audit. This advances the control-to-normalization branch without claiming GGUF loading, RMS, physical-layer execution, or model inference.

After that, a separate task can add the learned RMS normalization/weight operator and compose both with the FFN branch. GGUF binding, attention/state scheduling, tokenizer/generation, adapter support and all-model quality/performance remain separate gates.

## Evidence

- [P1.265 composed branch validation](2026-12-06-p1-265-multivisit-ffn-branch.md)
- [Runtime boundary plan](../planning/2026-12-05-inkling-cpu-runtime-boundary.md)
- [IQ3_XXS view API](../../shared/inkling_iq3_xxs_q8_k_runtime.h)
- [IQ4_NL view API](../../shared/inkling_iq4_nl_runtime.h)
- [MoE dispatch API](../../shared/inkling_moe_dispatch.h)
- [Recurrent convolution API](../../shared/inkling_conv.h)
- [Loop-control reference](../../scripts/inkling_control_reference.py)
