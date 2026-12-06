# P1.278 native state mix through the CPU FFN branch

## Result

Added an x86 AVX2/FMA score dot kernel in its own translation unit and a baseline-compiled runtime dispatcher. The dispatched score dot reproduces pinned ggml's F32 FMA accumulation and reduction order. Softmax now follows the upstream sequence: F32 score scaling, `expf`, double sum, F32 reciprocal, and F32 multiply. The three-state weighted reduction follows the native ggml FMA scalar-tail order. The portable scalar path remains available and is forced independently in tests.

On the captured AMD Ryzen 7 5700U path, all 48 probabilities and 36,864 state-mix outputs at slots 29/41 are byte-identical to the pinned upstream CPU capture. Feeding those computed mixtures into the C controller yields byte-identical controller outputs. The C RMS and catalog-loaded FFN norm stages also remain bitwise exact. The computed normalized arrays then pass through the existing C FFN branch with 192 routes and the established projection, aggregation, convolution, and state/replay gates.

## Validation

- [State-mix validation](evidence/2026-12-06-p1-278-state-mix-validation.json) records exact native-path capture parity, forced scalar fallback arithmetic, failure atomicity, and instruction checks.
- [Full FFN branch validation](evidence/2026-12-06-p1-278-ffn-validation.json) records 55,296 bridge values and the complete established CPU C branch result.
- [Build record](evidence/2026-12-06-p1-278-build.txt)
- [Quality record](evidence/2026-12-06-p1-278-quality.txt)
- [Implementation](../../shared/inkling_state_mix.c), [AVX2/FMA unit](../../shared/inkling_state_mix_avx2.c), and [composition harness](../../scripts/verify_inkling_control_norm_ffn_branch.py)

## Scope boundary

The AVX2/FMA helper is selected only after runtime CPU feature checks; the baseline dispatcher object has no VEX/AVX instructions. The forced scalar fallback is independently tested. This still does not execute a full Inkling layer or model: state stack, controller gates/message, router choices/weights, and recurrent references remain capture-fed. No T5500 or GPU benchmark was possible because `192.168.0.203` is unreachable.

## Next atomic task

P1.279 — bind `blk.11.ffn_res_query.weight` through `InklingTensorCatalog` and `VerifiedTensorPayloads`, compare its raw F32 payload bytewise with the captured query at slots 29/41, and rerun the AVX2/FMA state-mix plus C FFN branch.
