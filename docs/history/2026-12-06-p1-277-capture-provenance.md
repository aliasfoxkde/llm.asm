# P1.277 state-mix capture build provenance

## Result

P1.263's build record identifies a local pinned ggml CPU capture with `n_threads=1` and `n_threads_batch=1`. The actual local host is an AMD Ryzen 7 5700U (x86_64, 16 online logical CPUs); its exposed flags include AVX2, FMA, and F16C. The captured library's CMake cache has `GGML_NATIVE=ON`, Release mode, and `GGML_AVX`, `GGML_AVX2`, `GGML_AVX512`, and `GGML_FMA` options off. However the generated ggml-cpu compile flags include `-O3 -march=native -fopenmp`, so native compiler feature macros enable the host SIMD path despite those explicit feature toggles being off. The capture wrapper itself was compiled with `g++ -O2` and linked against the pinned native-built libraries.

The P1.263 capture command ran with one thread, so parallel scheduling does not explain its output ordering. The host's native CPU path does explain why a baseline-safe, non-vectorized scalar C implementation need not reproduce the capture's exact F32 product/reduction order. The CMake cache, compile flags, host feature list, compiler version, and binary hashes are preserved in the machine-readable build evidence.

## Conclusion

Capture hardware and compile configuration are identified. P1.276's scalar fallback correction remains valid for the portable baseline. Bitwise match with the Ryzen AVX2/FMA capture still requires a separately validated target-specific path; the baseline scalar operator and FFN parity gate remain unchanged.

## Evidence

- [Capture build and host inventory](evidence/2026-12-06-p1-277-capture-build.txt)
- [P1.263 source capture command](evidence/2026-12-06-p1-263-build.txt)
- [Pinned scalar/SIMD arithmetic analysis](../research/2026-12-06-pinned-ggml-state-mix-arithmetic.md)
- [P1.276 chain validation](evidence/2026-12-06-p1-276-chain-validation.json)

## Next atomic task

P1.278 — implement an independently tested AVX2/FMA state-mix score and weighted-reduction path that matches the pinned ggml operation order on supported x86 hosts, selected only after runtime ISA detection. Keep the scalar baseline as fallback, verify both paths against independent references, audit emitted instructions, and keep the FFN branch gate until end-to-end capture parity passes.
