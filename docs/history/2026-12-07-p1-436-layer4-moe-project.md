# P1.436 — Composed layer-4 expert FFN

**Date:** 2026-12-07. **Result:** project-owned CPU operators compose the selected layer-4 expert FFN and match every captured intermediate within the declared `1e-3` bound.

The verifier connects project IQ2_XXS×Q8_K gate/up NASM/C projection, C SiTU, IQ4_NL×Q8_0 down projection and ordered route aggregation for all 64 routes and 33 unique expert slices. It checks gate/up, SiTU, down, weighted route output and final MoE output against the pinned P1.433 graph capture. Gate/up, down, weighted output and final aggregation match bitwise. SiTU maximum absolute error is `2.86102294921875e-6` on the Ryzen host and `1.430511474609375e-6` on T5500; this small difference is consistent with host `tanhf` rounding. Both are far below `1e-3`.

`make test-inkling-layer4-moe-ffn-project` passed after a fresh T5500 CPU capture. The no-AVX audit passed for IQ2_XXS, IQ4_NL, SiTU and aggregation libraries. Local and T5500 results carry identical model/source, capture, activation, weight-export and runtime identities. The comparison allows bounded floating-point variation rather than requiring byte-identical JSON. T5500 verification was pinned to CPU0 with CUDA hidden and OpenMP/OpenBLAS/MKL thread settings set to one. Hardware snapshot: Xeon X5675, 6 cores/12 threads; V100 GPU0 14,855 MiB allocated and 0% utilization; GPU1 0 MiB and 0% utilization. No GPU compute occurred.

The Python programs are offline orchestration and evidence checking. The composed numerical path uses the project-owned C/NASM operator libraries. This is a fixed graph slice, not complete Inkling inference, model generation, GPU execution or a performance measurement.

Evidence: [Ryzen validation](evidence/2026-12-07-p1-436-validation-local.json), [T5500 validation](evidence/2026-12-07-p1-436-validation-t5500.json), [T5500 hardware state](evidence/2026-12-07-p1-436-t5500-state.txt), [project composition verifier](../../scripts/verify_inkling_layer4_moe_ffn_project.py), and [bounded host comparator](../../scripts/compare_inkling_layer4_moe_ffn_validation.py).
