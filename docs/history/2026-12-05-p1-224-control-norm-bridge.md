# P1.224 control-to-FFN-normalization graph bridge

## Scope

Audited the normalization input boundary for the layer-11 FFN at state slots 11, 29 and 41, and bridged the later control outputs captured by P1.223 to the post-control normalization graph captured by P1.220.

## Result

- The three graph visits map to `norm-11`, `norm-29` and `norm-41`, each with an F32 input of `[2304,8,1,1]`.
- Slot 11 enters normalization through a `RESHAPE` of the unwrapped mix result.
- Slots 29 and 41 enter normalization through `ADD` roots whose first source is `SUB` and second source is `MUL`, consistent with the control wrapper.
- Their graph node labels (`node_4653`, `node_7758`) match the corresponding P1.223 captured control output labels and op/type/shape contracts.
- Because the captures were produced in separate executions, this is a deterministic node-label bridge, not pointer identity evidence. The source callback mapping is independently documented in P1.219; this task does not validate normalization arithmetic.

## Reproduction

Run `scripts/verify_inkling_ffn_control_norm_bridge.py` using the model and P1.220/P1.223 traces. The command and result are preserved in [verification evidence](evidence/2026-12-05-p1-224-verify.txt); the machine-readable result is [validation JSON](evidence/2026-12-05-p1-224-validation.json).

## Boundary and next work

This closes only the control-to-normalization graph mapping. RMS arithmetic, learned norm-weight application, FFN/MoE, full inference, quality, performance, GPU, and hybrid scheduling remain unvalidated. Next: P1.225 — capture the post-control RMS normalization input/output and independently validate the RMS operation at slots 11/29/41.
