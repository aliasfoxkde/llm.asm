# IR-01: Inkling IQ3_S graph order and loop topology

**Date:** 2026-12-20
**Task:** IR-01 — Confirm full graph order and loop topology against pinned upstream source
**Status:** Complete (evidence-based confirmation)

## Source of truth

The graph order and loop topology are confirmed against the pinned upstream llama.cpp source:

- **Repository:** https://github.com/ggml-org/llama.cpp
- **Commit:** `171527522610996f5f0acf12334e185156ca8f44`
- **Validation evidence:** [P1.19 loop tensor contract](../history/evidence/2026-12-04-p1-19-inkling-loop-tensor-contract.json), [P1.23 runtime schema proposal](../history/evidence/2026-12-04-p1-23-inkling-runtime-schema-proposal.json)

The P1.19 validator script (`scripts/check_inkling_loop_tensors.py`) confirmed all expected names, shapes, raw F32 type IDs and core-layer coverage match the upstream C API inventory. The P1.23 schema proposal records the complete visit sequence.

## Architecture

- **Architecture name:** `inkling2_loop`
- **Physical layers:** 24
- **Loop core:** layers 6–17 (inclusive), 12 layers
- **Total passes:** 3
- **Loop core passes:** 2 (passes 1 and 2; pass 0 includes the loop core as part of the full model)
- **Hidden size:** 2304
- **Gate rank:** 64
- **Varying:** false (fixed loop count)

## Execution order

The model executes in 3 passes:

### Pass 0: Full model (24 layers)

```
visit 0:  layer 0   (prelude)
visit 1:  layer 1   (prelude)
visit 2:  layer 2   (prelude)
visit 3:  layer 3   (prelude)
visit 4:  layer 4   (prelude)
visit 5:  layer 5   (prelude)
visit 6:  layer 6   (loop core start)
visit 7:  layer 7
visit 8:  layer 8
visit 9:  layer 9
visit 10: layer 10
visit 11: layer 11
visit 12: layer 12
visit 13: layer 13
visit 14: layer 14
visit 15: layer 15
visit 16: layer 16
visit 17: layer 17  (loop core end)
visit 18: layer 18  (coda)
visit 19: layer 19  (coda)
visit 20: layer 20  (coda)
visit 21: layer 21  (coda)
visit 22: layer 22  (coda)
visit 23: layer 23  (coda)
```

### Pass 1: Loop core (12 layers)

```
visit 24: layer 6   (loop core start)
visit 25: layer 7
visit 26: layer 8
visit 27: layer 9
visit 28: layer 10
visit 29: layer 11
visit 30: layer 12
visit 31: layer 13
visit 32: layer 14
visit 33: layer 15
visit 34: layer 16
visit 35: layer 17  (loop core end)
```

### Pass 2: Loop core (12 layers)

```
visit 36: layer 6   (loop core start)
visit 37: layer 7
visit 38: layer 8
visit 39: layer 9
visit 40: layer 10
visit 41: layer 11
visit 42: layer 12
visit 43: layer 13
visit 44: layer 14
visit 45: layer 15
visit 46: layer 16
visit 47: layer 17  (loop core end)
```

**Total visits:** 48 (24 + 12 + 12)

## Weight and state identity

- **Weight identity:** Physical layer weights are shared across visits. Layer 6 in pass 0, pass 1, and pass 2 all use the same weights (`blk.6`).
- **State identity:** Each visit has a unique state slot. Visit 0 uses state slot 0, visit 1 uses state slot 1, etc. This ensures recurrent state is not shared across visits.

## Controller tensors

The loop controller manages cross-pass communication:

- **Controllers:** q, k, v, ffn (4 controllers)
- **Descriptors per layer:** 13
- **Total descriptors:** 156 (12 core layers × 13)
- **Type:** F32 (type ID 0)
- **Shapes:**
  - `loop_msg_query`: [2304, 4]
  - `ctrl_down`: [4608, 64]
  - `ctrl_gain`: [64, 2304]
  - `ctrl_forget`: [64, 2304]

## Unimplemented features (from P1.23 schema proposal)

The following features are identified but not yet implemented in the runtime:

1. `inkling2_loop_attention_and_relative_bias`
2. `recurrent_convolution_state_execution`
3. `cross_pass_message_controller_execution`
4. `sigmoid_top8_moe_execution`
5. `inkling_quantized_tensor_decoding`
6. `inkling_tokenizer_chat_template_and_adapter_execution`

## Validation

The graph order and loop topology are validated by:

1. **P1.19 loop tensor contract:** Confirms all 156 controller descriptors match expected names, shapes, and types. Validator script SHA-256: `690fc40844901235f7486bc9ed34baba77b699e92cb6aa0504a5d40982e669de`.
2. **P1.23 runtime schema proposal:** Records the complete 48-visit sequence with pass indices, physical layers, weight keys, and state slots.
3. **Cross-check:** 704/704 tensors match against the generic C API inventory from the pinned upstream commit.

## Next task

**IR-02 — Bind loop controller state slots and update rules from upstream.** This task will define the exact state slot layout and update rules for the loop controller, using the validated controller tensor shapes and the upstream source as reference.
