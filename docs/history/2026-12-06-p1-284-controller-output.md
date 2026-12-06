# P1.284 computed controller output

## Result

The scalar and standalone-dot matvecs left a controller-output gap even though their computed gate errors were small. The capture build uses `GGML_LLAMAFILE=ON`; for contiguous F32 batched matmul, the pinned `ggml_compute_forward_mul_mat` tries `llamafile_sgemm` before its general vector-dot path. At the eight-token prompt batch, the F32 branch dispatches to AVX `tinyBLAS`.

Added a baseline-safe runtime dispatcher for `inkling_f32_matvec_apply` and a private AVX2/FMA helper that follows the pinned `tinyBLAS` eight-lane single-accumulator reduction order. The existing scalar double-accumulation path remains available and is exercised with `INKLING_FORCE_SCALAR`. On the Ryzen 7 5700U capture host, catalog-bound ctrl_down/gain/forget weights and `tanhf` reproduce all gates bytewise at slots 29 and 41; the C controller output using captured current/message inputs also matches all 18,432 values per visit bytewise.

The captured-down diagnostic confirms the arithmetic boundary: using the reference ctrl_down output also reproduces the gates and controller output bytewise. After matching the tinyBLAS order, the computed ctrl_down result itself matches the capture bytewise, removing that discrepancy.

## Evidence

- [Machine-readable validation](evidence/2026-12-06-p1-284-validation.json)
- [Build and ISA audit](evidence/2026-12-06-p1-284-build.txt)
- [Quality checks](evidence/2026-12-06-p1-284-quality.txt)
- [Controller composition test](../../scripts/test_inkling_controller_output.py)
- [Matvec dispatcher](../../shared/inkling_f32_matvec.c) and [AVX2/FMA helper](../../shared/inkling_f32_matvec_avx2.c)
- Pinned upstream [matmul dispatcher](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-cpu/ggml-cpu.c#L1340-L1360) and [tinyBLAS F32 path](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-cpu/llamafile/sgemm.cpp#L4344-L4378).

## Boundary

The controller current/message vectors and recurrent state inputs remain captured; this is not full Inkling inference. No GPU execution or performance benchmark is claimed. T5500 at `192.168.0.203` remains unreachable.
