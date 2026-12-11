# P1.280 remaining loop-controller connector audit

## Result

The P1.263 trace still supplies 18,432 values per visit for `mixed_cur`, `forget_gate`, `gain_gate`, and `message`. P1.278 now computes `mixed_cur` from a catalog-backed query and captured normalized state stack; the C controller consumes captured gate/message arrays.

The verified layer-11 catalog contains three F32 controller matrices:

| Tensor | Shape | Bytes |
|---|---:|---:|
| `blk.11.loop_ffn_ctrl_gain.weight` | `(64, 2304)` | 589,824 |
| `blk.11.loop_ffn_ctrl_forget.weight` | `(64, 2304)` | 589,824 |
| `blk.11.loop_ffn_ctrl_down.weight` | `(4608, 64)` | 1,179,648 |

The pinned graph first concatenates current state and message, RMS-normalizes the 4,608 values per token, projects through `loop_ffn_ctrl_down`, then projects through gain/forget matrices and applies `tanh`. The current trace contains only the resulting gates/message, not the normalized concat input or 64-value down-projection output. No checked C F32 row-matvec operator is present in `shared/`.

P1.281 is therefore a reference-capture task for the normalized controller input and down-projection output at slots 29/41. That establishes the exact data contract before adding a C matrix operator or binding the 1.125 MiB down-projection payload.

## Evidence

- [Machine-readable audit](evidence/2026-12-06-p1-280-audit.json)
- [Build record](evidence/2026-12-06-p1-280-build.txt)
- [Quality record](evidence/2026-12-06-p1-280-quality.txt)
- [Pinned graph implementation](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp#L255-L266)
- [Verified catalog map](evidence/2026-12-06-p1-272-tensor-map.json)
- [Controller capture](evidence/2026-12-06-p1-263-multivisit.tsv.gz)

## Boundary

This audit does not implement controller projections, full layer inference, GPU execution, or performance measurements. The T5500 at `192.168.0.203` remains unreachable.
