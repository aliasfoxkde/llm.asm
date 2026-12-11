# P2.14a — Refresh the published GPU support boundaries

**Date:** 2026-12-08  
**Status:** scoped documentation update complete; P2.14 remains partial.

Updated the feature matrix and GPU kernel capability table to align public claims with current evidence:

- Normal PTX runtime requires CC8.0+; only devices with documented validation are called supported.
- V100 CC7.0 is experimental and limited to bounded Qwen3-0.6B Q8_0 execution; Qwen4, Inkling, KV8/KV16, ternary full-model and multi-GPU claims remain out of scope.
- The T5500 route selects GPU1 by its UUID and points to module/operator/model repeat evidence.
- The current Fedora RTX runtime remains unverified while P0.10 occupancy gate is active.
- The five repeated Volta runs establish matching output for one fixed prompt, not quiet-host throughput or broad reliability.

The documentation checks pass. P2.14 remains partial until the RTX baseline and broader Volta regression matrix are complete. See [feature matrix](../FEATURES.md), [kernel capability knowledge](../knowledge/gpu-kernel-capability.md), and [P2.13 route/repeat evidence](2026-12-08-p2-13a-gpu-uuid-route.md).
