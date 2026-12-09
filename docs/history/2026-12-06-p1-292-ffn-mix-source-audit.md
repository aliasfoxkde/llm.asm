# P1.292 — main FFN residual-mix source audit

## Result

The pinned graph builds the main FFN residual mix from `mix_stack({cur})` and, when `blocks` is non-empty, concatenates `mix_stack(blocks)` before it. `mix_stack` RMS-normalizes `list.back()` with epsilon `1e-6` and recursively concatenates the earlier list. Thus a two-element `blocks` vector is ordered as `blocks[-1]`, `blocks[-2]`, then `cur` in the final three-state stack.

P1.263 records a normalized `[2304,3,8,1]` state stack at slots 29/41. The source and capture agree on three states; the next raw connector consists of the two block tensors and current state before their individual RMS normalizations. `blk.11.ffn_res_query.weight` is catalog-bound as F32 `(2304,)`.

## Evidence

- [Machine-readable audit](evidence/2026-12-06-p1-292-audit.json)
- [Quality checks](evidence/2026-12-06-p1-292-quality.txt)
- [Audit script](../../scripts/audit_inkling_ffn_mix_sources.py)
- Pinned [Inkling2 graph](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp)

## Boundary and next work

The raw main FFN state tensors are not captured yet. P1.293 will capture the three sources and validate C RMS reconstruction against the existing normalized stack. No full runtime, GPU, or performance result is claimed; T5500 at `192.168.0.203` remains unreachable.
