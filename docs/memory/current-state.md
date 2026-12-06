## 2026-12-06 P1.286 update

- P1.286 pinned graph audit shows FFN loop message comes from `mix(bank, bank_out, loop.msg_query)`. Catalog query `blk.11.loop_msg_query.weight` is F32 `(2304,4)`/36,864 bytes. P1.263 message output is captured, but its `(2304,3,8,1)` state stack belongs to a separate main FFN mix. Next P1.287 captures the normalized prior-pass bank stack and validates a computed message.
- P1.285 computes layer-11 state mix, controller concat, gates and controller output, then passes C RMS/catalog weight into the established FFN branch. Controller/RMS/weighted arrays match bytewise; 192-route projection/aggregation/convolution and replay checks pass for 55,296 inputs.
- T5500 at `192.168.0.203` remains unreachable (`No route to host`); no fresh Qwen4/GPU1 baseline can be captured. Do not use a hostname alias.
- This is a connected CPU branch, not full Inkling inference or a performance baseline. Message-mix bank, normalized state stack, later routing and recurrent inputs remain capture-fed.
