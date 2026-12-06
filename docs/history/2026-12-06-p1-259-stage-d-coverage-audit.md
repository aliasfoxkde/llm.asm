# P1.259 — Stage D connected operator coverage audit

## Coverage reached

The layer-11 FFN expert branch now has a connected CPU operator chain from
captured normalized FFN activations through actual IQ3_XXS gate/up projection,
SITU, IQ4_NL down projection, selected router weighting, top-k ordered
aggregation and the visit-bound recurrent convolution. The chain covers
visits 11/29/41, with independent numerical references, source-capture bridges,
state-slot isolation, chunk parity and replay checks. P1.258 records a maximum
convolution output error of `2.8404e-6`.

Other Stage D evidence remains a set of separately validated slices: attention
relative-position and fused-attention arithmetic, attention projection and
convolution, residual mixing, recurrent loop score/softmax/state mix, router
selection, and state visitation. No executable Inkling graph currently joins
these attention/state/FFN slices into physical-layer scheduling and full model
input/output. Tensor loading also remains disconnected: the GGUF catalog is
metadata-only and the `.asmbin` runtime remains Qwen3-specific. Thus Stage D
and runtime gates C/E remain open; adapter and quality/performance gates F/G
remain unpassed.

## Hardware refresh

A fresh read-only SSH probe to `192.168.0.203` timed out on TCP/22. No remote
command or GPU workload ran. The historical Qwen4 GPU1 baseline is still
pre-reboot, and its captured 188 W sample continues to fail the configured
150 W gate. Do not schedule further GPU load until a successful passive
hardware and power-limit recheck satisfies the repository gate.

## Next atomic work

P1.260 subsequently bridges the composed C FFN path to the captured `ffn_out`.
P1.261 subsequently adds a one-command hash-pinned FFN branch harness. P1.262
finds the later-pass mix inputs/output are not captured at slots 29/41; P1.263
will capture and validate that missing same-run bridge before a broader
one-visit harness is designed. Full loop, generation, GPU and performance
claims remain gated.

## Evidence

- [P1.258 expert-to-convolution composition](2026-12-06-p1-258-down-aggregate-convolution.md)
- [P1.250 runtime seam audit](2026-12-06-p1-250-iq3-xxs-runtime-seam-audit.md)
- [Runtime boundary plan](../planning/2026-12-05-inkling-cpu-runtime-boundary.md)
- [Feature matrix](../FEATURES.md)
- [Direct-IP SSH probe](evidence/2026-12-06-p1-259-ssh-192.168.0.203.txt)
