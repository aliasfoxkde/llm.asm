# P1.217 — Post-attention residual and FFN-input audit

## Result

Pinned model metadata sets `inkling2_loop.attn_res.block_size` to 6. The graph constructor passes `il` as both `il` and `ip` to `build_layer`. At the three audited graph indices 11, 29, and 41, `ip % 6 == 5`; source therefore adds the current `attn_out` to `inpSA`, then exposes the result as `ffn_inp`.

A model-backed callback audit observed all six named callback nodes:

| Graph index / state slot | `attn_out` | `ffn_inp` | ADD sources |
|---:|---|---|---|
| 11 | `attn_out-11`, F32 `[2304,8]` | `ffn_inp-11`, ADD F32 `[2304,8]` | `l_out-10` + `attn_out-11` |
| 29 | `attn_out-29`, F32 `[2304,8]` | `ffn_inp-29`, ADD F32 `[2304,8]` | `l_out-28` + `attn_out-29` |
| 41 | `attn_out-41`, F32 `[2304,8]` | `ffn_inp-41`, ADD F32 `[2304,8]` | `l_out-40` + `attn_out-41` |

The callback also verified that each `attn_out` tensor pointer is a direct source of its corresponding residual ADD.

## Evidence and method

- Source revision: llama.cpp `171527522610996f5f0acf12334e185156ca8f44`.
- Model SHA256: `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- Source: `src/models/inkling2.cpp:289-310`, `388-399`, `459-469`.
- Model-backed visit/state mapping: P1.188/P1.195; prior layer output and attention state bridge: P1.214–P1.216.
- Capture: `scripts/reference/inkling_ffn_input_audit.cpp`; validator: `scripts/verify_inkling_ffn_input_audit.py`.
- Evidence: [callback trace](evidence/2026-12-05-p1-217-ffn-audit.tsv.gz), [validation JSON](evidence/2026-12-05-p1-217-validation.json), [source excerpt](evidence/2026-12-05-p1-217-source.txt), and [capture log](evidence/2026-12-05-p1-217-capture.log.gz).

## Boundary

This confirms source branch selection and callback/operator wiring only. It does not validate residual arithmetic, the following cross-layer `mix`, full graph inference, generation, adapters, semantic quality, target performance, GPU execution, or hybrid scheduling.

## Next task

P1.218 — capture `l_out-(index-1)`, `attn_out-index`, and `ffn_inp-index` for the same three visits, then validate the F32 residual addition exactly against an independent reference.
