# P0.17a — aggregate and bare-metal build repair

**Date:** 2026-12-08  
**Status:** build/link acceptance passed; bare-metal execution not tested.

## Finding and repair

The repository's default `make all` failed while linking the bare-metal OS. The target omitted shared `math_scalar` and `tensor_metadata` objects required by `transformer.asm`, and the bare-metal SMP dispatcher did not export the `tp_matmul_q4_0` symbol used for Q4_0 tensors.

The Makefile now compiles and links those required objects. The bare-metal SMP path has a Q4_0 mode that skips Q8_0 activation quantization and sends Q4_0 row ranges to `matmul_q4_0_range`; both BSP and AP workers use the same deterministic row partition and wait protocol as Q8_0.

## Validation

- Default `make all` passed, producing Linux inference, bare-metal ELF32/ELF64 images and the training executable.
- `make BUILD=build-fastq8-off FAST_Q8=0 all` passed with an isolated build directory.
- `make os-check` passed: the OS image is a static 32-bit ELF with no dynamic section.
- `make test-math` passed all pure assembly math/SIMD checks.
- `make test-q4-kernel` passed six shapes and twelve row ranges with maximum absolute error `1.4125835e-6`; the same test passed with `FAST_Q8=0` in the isolated build.
- No `qemu-system-x86_64` executable is available, so neither the OS boot path nor the new Q4_0 SMP execution was runtime-tested. Build/link success does not establish boot or runtime correctness.

This repair restores the repository's aggregate build. It does not change Qwen4/Inkling model support or the P0.7/P0.10 GPU safety gates.
