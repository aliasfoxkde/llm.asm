# P1.171 — Assembly-quantized full output projection

**Date:** 2026-12-05  
**Status:** Complete for the captured activation and standalone streamed output projection.

## Scope

Updated the full Q5_K matvec verifier to produce Q8_K blocks using `quantize_q8_k_scalar_safe`. It verifies those packed bytes against the harness's independent C implementation and the Python packer, then supplies the exact assembly-produced blocks to the existing 1,024-row streaming path over the pinned Inkling `output.weight` tensor.

## Verification

- Synthetic row ranges (full range, nonzero start and one-row tail) passed with zero assembly/C error.
- Revalidated all 200,058 unpadded model output rows in bounded chunks. Assembly and C match exactly across the vector. The 30-point softcapped logits differ from pinned upstream by at most `4.005432e-5` (acceptance `0.005`).
- The verifier checks source model SHA-256, tensor layout, all streamed Q5_K payload bytes, activation capture SHA-256, and upstream logits SHA-256. It also confirms assembly Q8_K bytes match C, Python, and the P1.166 quantization path.
- The existing Qwen3 regression matrix passed on the current Ryzen validation host: SAFE_CPU inference, scalar/threadpool Q8 and Q4, Q4 dequantization, CPU dispatch/gates, and topology checks. [Regression transcript](evidence/2026-12-05-p1-171-qwen3-cpu-regression.txt).
- No full output tensor was materialized; no performance claim was made.

## Evidence

- [Machine-readable result](evidence/2026-12-05-p1-171-assembly-quantized-matvec.json)
- [Runtime transcript](evidence/2026-12-05-p1-171-assembly-quantized-matvec-runtime.txt)
- [Full-matvec verifier](../../scripts/test_q5_k_q8_k_matvec.py)
- [Quantizer task evidence](2026-12-05-p1-170-q8-k-quantizer.md)

## Boundary and next task

This validates one captured model activation through the standalone quantizer and output projection, not Inkling graph execution, adapter application, token generation, or end-to-end model quality. Next atomic work should establish a supported Inkling CPU execution path by satisfying the existing runtime/format prerequisites; speculative graph wiring remains out of scope until tensor/operator coverage is mapped and safety prerequisites pass. GPU and hybrid runtime gates remain closed.
