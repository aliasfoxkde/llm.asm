# P1.227 normalized FFN activation to MoE router audit

## Scope

Audited the layer-11 path from learned FFN norm-weight output into the MoE router projection at state slots 11, 29 and 41.

## Result

- The model-backed upstream callback graph identifies `blk.11.ffn_gate_inp.weight` as the router matrix and emits F32 logits of shape `[128,8,1,1]`.
- At each slot, the router matrix operation's activation source pointer is exactly the preceding learned norm-weight MUL output in the same callback run.
- The activation node labels (`node_2050`, `node_4655`, `node_7760`) match the P1.226 value capture.
- The prompt has eight tokens; the router output has 128 rows. This task maps the input path only and does not validate logits arithmetic, top-k selection, expert projections, or output scatter.

## Reproduction

Use the build/run commands in [audit evidence](evidence/2026-12-05-p1-227-build.txt). The raw trace is [here](evidence/2026-12-05-p1-227-router.tsv); the verifier output is [here](evidence/2026-12-05-p1-227-validation.json).

## Boundary and next work

This validates the normalized activation-to-router graph connection only. Router matrix arithmetic, gate selection, expert execution, full generation, quality, performance, GPU, and hybrid scheduling remain unvalidated. Next: P1.228 — capture and independently validate all 128 router logits at slots 11/29/41.
