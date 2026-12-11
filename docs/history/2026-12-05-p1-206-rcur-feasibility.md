# P1.206 — Audit relative-position Rcur capture feasibility

- **Status:** complete; selected P1.207 as the next bounded operator task.
- **Date:** 2026-12-05.
- **Source:** pinned llama.cpp `171527522610996f5f0acf12334e185156ca8f44`.
- **Model:** `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, SHA256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- **Execution:** CPU only, one thread, `n_gpu_layers=0`, same fixed eight-token prompt.

## Audit result

The layer-11 relative-position branch is a bounded continuation of P1.205. In pinned `inkling2.cpp`, `Rcur` is projected from `inputs[0]` with `layer.attn_rel`, reshaped to `[relative_length, heads, tokens]`, clipped using `attn_rel_clip`, multiplied by `tau` on full-attention layers, and reported through `cb(Rcur, "Rcur", il)` (source lines 346, 353, 356, and 360–369).

The hash-verified model contract is:

- `blk.11.attn_rel.weight`: BF16 `[2304,384]`, 1,769,472 bytes.
- `blk.11.attn_rel_clip.weight`: F32 `[16,24]`, 1,536 bytes.
- `blk.11.attn_rel_bias.weight`: F32 `[16,1024]`, 65,536 bytes.
- `relative_length=16`, `relative_extent=1024`, `relative_clip=8.0`, `log_scale_floor=8192`, and `log_scale_alpha=0.10000000149011612`.

P1.175 already records three BF16×F32 `MUL_MAT` nodes for `blk.11.attn_rel.weight` with input shape `[2304,8]` and output `[384,8]`. The new CPU callback captures establish accessible post-clip names `Rcur-11`, `Rcur-29`, and `Rcur-41`, mapped to visit slots 11/29/41. Each captures 3,072 F32 values; for positions 0–7, tau is exactly 1 and the callback output exactly equals the captured pre-tau input.

## Evidence and limits

- [Feasibility validation JSON](evidence/2026-12-05-p1-206-rcur-feasibility.json)
- [Pass 0 callback](evidence/2026-12-05-p1-206-rcur-pass0.tsv.gz), [pass 1](evidence/2026-12-05-p1-206-rcur-pass1.tsv.gz), and [pass 2](evidence/2026-12-05-p1-206-rcur-pass2.tsv.gz)
- [P1.175 matrix-node metadata](evidence/2026-12-05-p1-175-upstream-matmul-metadata.tsv)
- Source-backed metadata and tensor inventory: [pinned IQ3_S inventory](evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json)
- `python3 scripts/audit_inkling_rcur_capture.py ...` — passed; model identity and complete BF16/F32 payload hashes checked.

This is a capture-feasibility audit, not an R projection or clipping correctness result. The current repository has no captured raw BF16×F32 R projection result tied to these post-clip callbacks and no independent bounded BF16×F32 reference for this path. Non-identity tau, relative-bias attention, sink normalization, full graph execution, runtime inference, quality, performance, GPU, and hybrid scheduling remain unvalidated.

**Next atomic work:** P1.207 — capture each layer-11 BF16 R projection and its F32 activation, implement an independent bounded BF16×F32 reference, then validate per-channel scaling, relative clipping, and tau against the three `Rcur` callbacks.
