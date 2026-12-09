# P1.205 — Layer-11 Q clipping and tau across core visits

- **Status:** complete for the bounded layer-11 Q operator slice.
- **Date:** 2026-12-05.
- **Source:** pinned llama.cpp `171527522610996f5f0acf12334e185156ca8f44`.
- **Model:** `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, SHA256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- **Execution:** CPU only, one thread, `n_gpu_layers=0`, fixed eight-token prompt `What is 1 + 1?`.

## Result

Captured the post-clip Q tensor and its immediate inputs for the three layer-11 core visits. Their callback names are `Qcur-11`, `Qcur-29`, and `Qcur-41`; these suffixes are the recurrent visit slots, not repeated occurrences of the exact name `Qcur-11`. This was established from the pinned graph callback and the existing visit plan, then confirmed by each exact-name capture. The callback-name audit records the correction to the initial occurrence assumption.

The verifier reads the F32 `[128,24]` `blk.11.attn_q_clip.weight` payload only after verifying the complete model hash. It applies the pinned source order: per-channel multiplication, per-head L2 clipping at `22.627416610717773`, then per-token tau multiplication. The last-token output is compared to the matching P1.174 raw Q5_K projection at each visit:

| Visit slot | Callback | Projection occurrence | Max absolute error after Q clipping |
|---:|---|---:|---:|
| 11 | `Qcur-11` | 0 | `1.907349e-6` |
| 29 | `Qcur-29` | 1 | `9.536743e-7` |
| 41 | `Qcur-41` | 2 | `1.907349e-6` |

For all eight fixture positions, captured tau exactly equals the source formula and is `1.0` because `(position + 1) / 8192 < 1`. The captured output exactly equals the F32 clip input multiplied by captured tau. This fixture validates the tau path's identity case only; it does not exercise non-identity log scaling.

## Evidence and validation

- [Three-pass verifier output](evidence/2026-12-05-p1-205-qcur-validation.json)
- [Pass 0 Qcur capture](evidence/2026-12-05-p1-205-qcur-pass0.tsv.gz), [pass 1](evidence/2026-12-05-p1-205-qcur-pass1.tsv.gz), [pass 2](evidence/2026-12-05-p1-205-qcur-pass2.tsv.gz)
- [Callback-name audit](evidence/2026-12-05-p1-205-callback-name-audit.txt), [failed exact-occurrence probe log](evidence/2026-12-05-p1-205-occurrence1-probe.txt.gz)
- [Capture build log](evidence/2026-12-05-p1-205-capture-build.txt), [pass 0 log](evidence/2026-12-05-p1-205-pass0-capture.txt.gz), [pass 1 log](evidence/2026-12-05-p1-205-pass1-capture.txt.gz), [pass 2 log](evidence/2026-12-05-p1-205-pass2-capture.txt.gz)
- Focused parser/equation tests: `python3 scripts/test_verify_inkling_q_clip_trace.py` — 3 passed.
- Syntax validation: `python3 -m py_compile scripts/verify_inkling_q_clip_trace.py scripts/test_verify_inkling_q_clip_trace.py` — passed.

## Boundary

This validates one model-backed attention preprocessing slice and its three visits. It does not compose K/V, relative-bias attention, sink normalization, QKV gating, residual/controller operations, convolution, or MoE into one graph visit. It makes no full-runtime, generated-quality, adapter, performance, GPU, or hybrid-scheduling claim. The fixed prompt does not exercise non-identity tau.

**Next atomic work:** P1.206 — audit the model-backed relative-position (`Rcur`) path at layer 11 and establish whether the BF16 projection, clipping, and tau can be captured and independently verified across the same three visit slots before extending attention composition.
