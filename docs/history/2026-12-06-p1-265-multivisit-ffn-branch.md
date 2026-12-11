# P1.265 composed later-pass mix and CPU FFN branch validation

## Result

Added one deterministic command that validates the P1.263 later-pass state-mix capture, checks the exact control-output to P1.225 RMS-input bridge from P1.264, and replays the complete P1.261 C FFN branch checks.

The run passes at slots 29 and 41. F64 mix errors are at most `3.42e-6`; 36,864 control values match RMS inputs bytewise. The C branch validates 55,296 normalized inputs and 192 expert routes, with maximum scalar convolution error `2.8404e-6` (<`1e-4`) and captured `ffn_out` error `5.2744e-4` (<`0.005`). Existing state-slice/slot isolation, bulk/chunk parity and reset replay gates pass, as does the no-AVX aggregation audit.

## Evidence

- [Combined validation JSON](evidence/2026-12-06-p1-265-validation.json)
- [Command and artifacts](evidence/2026-12-06-p1-265-build.txt)
- [Quality log](evidence/2026-12-06-p1-265-quality.txt)
- [Harness](../../scripts/verify_inkling_multivisit_ffn_branch.py)

## Scope boundary

The command cross-validates separately captured pinned tensors in one invocation. It does not execute an Inkling physical layer as one graph, implement a full loader/runtime, generate text, benchmark performance, or run a GPU workload. P1.266 audits remaining executable graph seams and defines a smallest one-visit connector before implementation.
