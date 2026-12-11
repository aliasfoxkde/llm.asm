# P1.286 loop-message input audit

## Result

The pinned `inkling2.cpp` graph shows that a loop controller message is produced by `mix(bank, bank_out, loop.msg_query)`. That mix normalizes the prior-pass bank states, computes query scores/softmax, and returns four query outputs; the FFN controller selects `LOOP_CTRL_FFN` from the combined message tensor. The loop graph constructs `bank` from prior-pass block outputs and passes `bank_out` separately.

The verified catalog contains `blk.11.loop_msg_query.weight` as F32 with GGUF shape `(2304,4)`, 36,864 bytes. The pinned loop metadata is core layers `[6,18)`, three passes, controller rank 64.

P1.263 captures 18,432 message output values at slots 29/41. It also captures the normalized `(2304,3,8,1)` state stack for the later FFN residual mix; source ancestry shows that this is a different graph branch from the loop-message mix. Therefore the smallest next replacement is a capture of the normalized prior-pass bank state stack used by `loop.msg_query`, followed by a catalog-bound message query and state-mix composition.

## Evidence

- [Machine-readable audit](evidence/2026-12-06-p1-286-audit.json)
- [Quality checks](evidence/2026-12-06-p1-286-quality.txt)
- [Audit script](../../scripts/audit_inkling_controller_message.py)
- Pinned [mix/control graph](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2.cpp#L180-L263) and [loop bank construction](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/inkling2-loop.cpp#L94-L116).

## Boundary

The message-mix input stack is not captured or computed yet. No full runtime, GPU, or performance result is claimed. T5500 at `192.168.0.203` remains unreachable.
