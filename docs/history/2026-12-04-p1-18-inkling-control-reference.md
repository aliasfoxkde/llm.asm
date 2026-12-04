# P1.18 — CPU-only Inkling cross-pass/controller reference

- **Date:** 2026-12-04
- **Task IDs:** P1.18 complete; model tensor binding and inference remain unimplemented
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `87ba509`
- **End commit:** `fa870da` (cross-pass/controller reference, tests and P1.18 task state)
- **Skills:** repository `task-execution` and `docs-maintenance`
- **Tools:** pinned-source SSH reads, Python 3.13 `unittest`, `py_compile`, shell, Git
- **Scope:** encode upstream cross-pass message-bank, depth-attention and low-rank controller math using synthetic vectors only.

## Result

Added [a pure Python mathematical reference](../../scripts/inkling_control_reference.py) for three source-defined behaviors in pinned llama.cpp commit `171527522610996f5f0acf12334e185156ca8f44`:

- Every core pass restarts from the saved prelude output.
- The prior-pass message bank skips the first core block output and keeps the prior pass output as a separate entry. Depth mixing RMS-normalizes each state, applies query attention with `1/sqrt(hidden_size)` score scaling, softmaxes, and returns the weighted state sum.
- Each controller RMS-normalizes `cur` and `message` separately, concatenates them, projects through its rank bottleneck, applies tanh gain and forget projections, then computes `cur * (1 - forget) + message * gain`.

The reference rejects mismatched dimensions, empty banks, invalid passes and malformed controller matrices. Five deterministic synthetic tests cover pass restart, bank selection, a fixed depth-attention vector, a fixed rank-gate output, and fail-closed inputs. The P1.17 state-slot tests still pass.

## Limits

No model tensor was loaded into these functions; no actual Inkling activation or final-logit parity was measured. These are small CPU mathematics oracles, not `llm.asm` inference or quality evidence. No assembly kernel, model loader, GPU or hybrid scheduler was changed or run.

**Next atomic task:** P1.19 — validate that the pinned IQ3_S controller/query tensor names, shapes, types and loop-layer coverage match the upstream contract, using the existing metadata inventories only.
