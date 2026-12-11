# P1.179 — Audit IQ4_NL expert-indexed graph uses

**Date:** 2026-12-05  
**Status:** Complete for indexed-route capture and activation-contract audit; numerical operator parity remains the next task.

## Finding

The P1.175 graph map reports 45 IQ4_NL matrix nodes across 21 tensors. Source-backed operation mapping shows these are all `MUL_MAT_ID`, not ordinary `MUL_MAT`. Each source weight is a rank-3 tensor `[1152, 2304, 128]`; each node chooses among 128 expert matrices using 8 expert IDs per token. The final prompt slot therefore needs per-selected-expert input vectors and IDs before a row operator can be compared to upstream.

The pinned CPU type-traits table pairs IQ4_NL with **Q8_0** (`ggml_vec_dot_iq4_nl_q8_0`), whose blocks cover 32 values. This disproves the earlier Q8_K activation assumption. The attempted Q8_K-only draft was discarded before commit. The next operator must implement the Q8_0 scale/rounding contract and validate selected expert slices; a dense Q8_K matvec would not match this graph path.

## Capture and validation

Extended the pinned llama.cpp callback to capture, for the fixed prompt's final token slot, all expert IDs, each corresponding FP32 input vector, and upstream projection outputs for every observed IQ4_NL `MUL_MAT_ID` node. The capture preserves graph order and repeated physical-layer visits while retaining only the last prompt token's eight route slots.

The verifier checked model SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`, all 45 uses, all 21/21 rank-3 source tensors, shape/type agreement, expected repeated-use counts, 360 selected routes and 111 unique selected experts. All captured activations and outputs are finite, and every expert ID is within `[-1,127]`. This is route metadata and upstream capture only; it does **not** claim numeric operator parity.

## Evidence

- [Raw final-token route trace](evidence/2026-12-05-p1-179-iq4-nl-moe-last-token.tsv)
- [Machine-readable route audit](evidence/2026-12-05-p1-179-iq4-nl-moe-route-audit.json)
- [Capture runtime log](evidence/2026-12-05-p1-179-upstream-capture-runtime.txt) and [build warnings](evidence/2026-12-05-p1-179-capture-build-warnings.txt)
- [Pinned Q8_0 source contract excerpt](evidence/2026-12-05-p1-179-iq4-nl-q8-0-source-contract.txt)
- [Route verifier output](evidence/2026-12-05-p1-179-route-audit-runtime.txt), [parser tests](evidence/2026-12-05-p1-179-parser-tests.txt), and [model/trace hashes](evidence/2026-12-05-p1-179-source-hashes.txt)
- [Capture fixture](../../scripts/reference/inkling_q5_projection_trace.cpp) and [route verifier](../../scripts/verify_inkling_iq4_nl_moe_trace.py)
- Pinned upstream [IQ4_NL CPU type traits](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-cpu/ggml-cpu.c#L389-L393), [IQ4_NL×Q8_0 dot](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-cpu/quants.c#L1302-L1328), and [`MUL_MAT_ID` shape contract](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml.c#L3428-L3448).

## Boundary and next task

P1.179 captures all fixed-prompt IQ4_NL expert routes for the final token on the local CPU reference. It does not compare projected values, implement Q8_0 activation quantization, register an Inkling runtime, execute an adapter, produce tokens, measure performance or use a GPU. Next, P1.180 implements baseline-safe IQ4_NL×Q8_0 row projection and validates the selected expert rows against the captured upstream outputs, including exact Q8_0 quantization behavior.
