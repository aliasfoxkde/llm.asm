# P1.229 MoE router sigmoid validation

## Scope

Captured the layer-11 router logits and probabilities at state slots 11, 29 and 41, then validated the configured sigmoid gate against a stable F64 reference.

## Result

- The pinned Inkling source configures `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID`; the graph uses `GGML_OP_UNARY` with `GGML_UNARY_OP_SIGMOID`.
- Each visit has 1,024 F32 logits/probabilities shaped `[128,8,1,1]`; logits match P1.228 bitwise.
- Maximum error against stable F64 sigmoid is `4.005e-8`, `5.019e-8`, and `5.134e-8` at slots 11/29/41, all below `5e-7`. All values are in `[0,1]`.

## Boundary and next work

This validates sigmoid probabilities only. The source then adds `ffn_exp_probs_b` for selection bias before expert selection. Bias addition, top-k selection, expert FFN, full generation, quality, performance, GPU, and hybrid scheduling remain unvalidated. Next: P1.230 — capture and validate router selection-bias addition at slots 11/29/41.
