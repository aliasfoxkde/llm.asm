# P1.208 — Audit relative-bias table and sink capture feasibility

- **Status:** complete; selected P1.209 for independent arithmetic validation.
- **Date:** 2026-12-05.
- **Source:** pinned llama.cpp `171527522610996f5f0acf12334e185156ca8f44`.
- **Model:** `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, SHA256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- **Execution:** CPU only, one thread, `n_gpu_layers=0`, fixed eight-token prompt.

## Audit result

The pinned `inkling2.cpp` sequence constructs the relative table by padding `attn_rel_bias` from `[16,1024]` to `[16,1025]`, multiplying it by Rcur, reshaping the sink projection to `[1,24,tokens]`, and subtracting that sink value from the table before attention. P1.175 matrix metadata plus direct callback captures identify these layer-11 table matrix nodes:

| Visit slot | Padded weight node | Matrix output node | Matrix output shape |
|---:|---|---|---|
| 11 | `node_2010` | `node_2017` | `[1025,24,8]` |
| 29 | `node_4598` | `node_4605` | `[1025,24,8]` |
| 41 | `node_7703` | `node_7710` | `[1025,24,8]` |

The generic projection callback also captured the BF16 sink projection `blk.11.attn_sink_proj.weight` at occurrences 0/1/2. It records F32 activations `[2304,8]` and outputs `[24,8]`. The audit verified the source tensors and their full model hashes; the captured relative-bias matrix operands equal the original F32 tensor followed by exactly 16 zeros, and each table matmul activation equals the matching P1.206 Rcur output.

During discovery, the first tracer treated `node_2010` as an output name; evidence showed it is the padded matrix input. The generic trace now selects a `MUL_MAT` by source weight name, supports three-dimensional output and reads non-contiguous F32 tensors by logical index. The actual table output names were then captured directly.

## Evidence and validation

- [Relative-bias/sink audit JSON](evidence/2026-12-05-p1-208-relative-sink-audit.json)
- Relative-table [pass 0](evidence/2026-12-05-p1-208-relative-table-pass0.tsv.gz), [pass 1](evidence/2026-12-05-p1-208-relative-table-pass1.tsv.gz), [pass 2](evidence/2026-12-05-p1-208-relative-table-pass2.tsv.gz)
- Sink projection [pass 0](evidence/2026-12-05-p1-208-sink-pass0.tsv.gz), [pass 1](evidence/2026-12-05-p1-208-sink-pass1.tsv.gz), [pass 2](evidence/2026-12-05-p1-208-sink-pass2.tsv.gz)
- [Projection callback build](evidence/2026-12-05-p1-208-projection-capture-build.txt), relative-table [pass 0](evidence/2026-12-05-p1-208-relative-table-pass0-capture.txt.gz)/[pass 1](evidence/2026-12-05-p1-208-relative-table-pass1-capture.txt.gz)/[pass 2](evidence/2026-12-05-p1-208-relative-table-pass2-capture.txt.gz) logs, and sink [pass 0](evidence/2026-12-05-p1-208-sink-pass0-capture.txt.gz)/[pass 1](evidence/2026-12-05-p1-208-sink-pass1-capture.txt.gz)/[pass 2](evidence/2026-12-05-p1-208-sink-pass2-capture.txt.gz) logs; `python3 scripts/audit_inkling_relative_sink_capture.py ...` passed.
- [Focused tests](evidence/2026-12-05-p1-208-tests.txt): `python3 scripts/test_audit_inkling_relative_sink_capture.py` — 2 passed; prior Q and R verifier tests also passed after the callback update.
- [Documentation checks](evidence/2026-12-05-p1-208-docs-check.txt): `make docs-check` — passed.

## Boundary

This proves input/output capture and tensor mapping, not relative-table or sink projection arithmetic. It does not validate table-minus-sink subtraction, softmax, QK attention, QKV gating, graph composition, runtime, quality, or performance. GPU, Volta, and hybrid-scheduling gates remain closed.

**Next atomic work:** P1.209 — validate F32 relative-table multiplication and BF16 sink projection against independent source-compatible references for each visit. Then P1.210 can validate their broadcast subtraction as a separate slice.
