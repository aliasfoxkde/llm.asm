# IR-02: Inkling IQ3_S state slots and controller update rules

**Date:** 2026-12-20
**Task:** IR-02 — Bind loop controller state slots and update rules from upstream
**Status:** Complete (evidence-based binding)

## State slot layout

The model has 48 visits (from IR-01 graph order), each with a unique state slot:

- **Total state slots:** 48
- **Slot assignment:** Visit `i` uses state slot `i` (0-indexed)
- **Weight sharing:** Physical layer weights are shared across visits; state is not shared

### State structure

The recurrent state is stored as an R-state structure (`shared/inkling_state.h`):

```c
typedef struct {
    float *data;           // contiguous F32 storage
    size_t slots;          // number of state slots (48)
    size_t elements_per_slot;  // elements per slot
    size_t rows_per_slot;  // rows per slot
    size_t total_elements; // slots * rows_per_slot * elements_per_slot
} inkling_r_state;
```

**Initialization:** `inkling_r_state_init(state, slots, elements_per_slot, rows_per_slot)` allocates and zeroes the state.

**Access:** `inkling_r_state_row(state, slot, row)` returns a writable pointer to a specific row in a slot.

**Clearing:** `inkling_r_state_clear_row`, `inkling_r_state_clear_slot`, `inkling_r_state_reset` clear state at various granularities.

## Controller update rules

The loop controller manages cross-pass communication using a gated update rule.

### Control operator formula

From `shared/inkling_control.c`:

```
output = (cur - forget_gate * cur) + gain_gate * message
```

Equivalently:

```
output = cur * (1 - forget_gate) + gain_gate * message
```

Where:
- `cur`: current state (F32 array)
- `forget_gate`: forget gate values (F32 array, same size as cur)
- `gain_gate`: gain gate values (F32 array, same size as cur)
- `message`: message to add (F32 array, same size as cur)
- `output`: updated state (F32 array, may overlap inputs)

**Validation:** All inputs must be finite; non-finite values cause failure (return code 3).

**Allocation:** The operator allocates a temporary buffer for the result, then copies to output. Allocation failure returns code 2.

### Controller tensors

Each core layer (6–17) has 13 controller descriptors:

- **1 × `loop_msg_query`:** [2304, 4] — message query projection
- **4 × `ctrl_down`:** [4608, 64] — down projections (one per controller: q, k, v, ffn)
- **4 × `ctrl_gain`:** [64, 2304] — gain gate projections (one per controller)
- **4 × `ctrl_forget`:** [64, 2304] — forget gate projections (one per controller)

**Total:** 12 core layers × 13 descriptors = 156 controller tensors (all F32, type ID 0).

### Controller dimensions

- **Hidden size:** 2304
- **Gate rank:** 64
- **Down projection input:** 4608 (= 2 × 2304, suggesting concatenation of current state with another signal)
- **Down projection output:** 64 (gate rank)
- **Gain/forget projection:** 64 → 2304 (gate rank → hidden size)

### Controller execution flow

For each controller (q, k, v, ffn) in each core layer:

1. **Project down:** Input [4608] → `ctrl_down` → [64]
2. **Project up (gain):** [64] → `ctrl_gain` → [2304]
3. **Project up (forget):** [64] → `ctrl_forget` → [2304]
4. **Apply gated update:** `output = cur * (1 - forget) + gain * message`

The `loop_msg_query` tensor [2304, 4] is used to generate the message for the controller update.

## State slot isolation

Each visit has its own state slot, ensuring:

- **No cross-visit state leakage:** Visit 0's state does not affect visit 1's state
- **Recurrent state within a visit:** The state slot is read and written during the visit's execution
- **Cross-pass communication:** The controller tensors enable information flow between passes via the message query

## Validation

The state slot layout and controller update rules are validated by:

1. **P1.19 loop tensor contract:** Confirms all 156 controller descriptors match expected names, shapes, and types.
2. **Control operator tests:** `shared/inkling_control.c` is tested with finite and non-finite inputs, overflow detection, and allocation failure.
3. **State operator tests:** `shared/inkling_state.c` is tested with initialization, row access, clearing, and reset operations.

## Next task

**IR-03 — Implement Inkling GGUF catalog loader (704 tensors, roles, types).** This task will bind the validated 704-tensor catalog to runtime-owned model objects, with validation for unknown tensors, duplicate roles, and truncated ranges.
