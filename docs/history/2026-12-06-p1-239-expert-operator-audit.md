# P1.239 — MoE expert operator coverage audit

## Scope

Audit the pinned Inkling2 expert graph against completed model-backed task evidence and select the next bounded validation.

## Findings

The pinned `llama-graph.cpp` builds merged `ffn_gate_up_exps`, creates gate and up views from its two halves, then selects the `LLM_FFN_SITU` branch. That branch computes `beta * tanh(gate / beta) * sigmoid(gate)`, optionally transforms up as `lb * tanh(up / lb)` when `lb > 0`, multiplies the branches, and feeds the result into `ffn_down_exps`. Inkling2 passes the SITU mode and reads `situ_beta` and `situ_linear_beta` from model metadata. The pinned IQ3_S model metadata values are 4.0 and 25.0.

P1.179–P1.185 cover indexed IQ4_NL/Q8_0 projection machinery and route execution. P1.234 validates post-down-projection weighting, P1.235 maps its result to `ffn_out`, P1.237 validates ordered expert aggregation and P1.238 joins the aggregate through convolution. None captures the layer-11 gate/up activation tensors or validates the SITU result against the model graph. Therefore the expert activation boundary remains a substantive gap; existing projection tests do not close it.

## Next atomic task

P1.240 captures merged gate/up projection outputs, the graph split views, and SITU output for layer-11 visits 11/29/41. Validate the view layout and source-ordered F32 formula, plus ancestry from the activation result to the matching down projection. Keep the full model/runtime and performance claims gated.

## Evidence and limits

- [Pinned source and metadata record](evidence/2026-12-06-p1-239-source.txt)
- Pinned upstream source revision: `171527522610996f5f0acf12334e185156ca8f44`.
- Model identity and metadata are pinned in [the official IQ3_S tensor inventory](evidence/2026-12-04-t5500-inkling-iq3s-tensors.json).

This is a source/evidence audit only. No new model run, runtime implementation, generation, quality, performance, GPU or hybrid claim is made.
