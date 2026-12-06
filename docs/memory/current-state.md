## 2026-12-06 P1.280 update

- Loop-control matrices are F32: ctrl_down `(4608,64)`/1.125 MiB, ctrl_gain and ctrl_forget each `(64,2304)`/576 KiB. Existing trace omits normalized concat(cur,message) and the 64-value down projection; no checked C F32 matvec exists. Next P1.281 captures those two intermediates. T5500 IP `192.168.0.203` remains unreachable.

## 2026-12-06 P1.279 update

- Bound `blk.11.ffn_res_query.weight` through the validated catalog/reader (F32, 2,304 values, payload SHA `f32dc0dd…f406d`), bytewise equal to captures at slots 29/41. Native AVX2/FMA state mix and full C FFN branch pass. Remaining captures: normalized state stack, controller gates/message, routing, recurrent references. Next P1.280 audits the smallest source-backed replacement. T5500 IP `192.168.0.203` remains unreachable; no current GPU baseline.

## 2026-12-06 P1.278 update

- P1.278 adds runtime-dispatched AVX2/FMA state mix. On the captured AMD Ryzen 7 5700U, 48 probabilities, 36,864 mixed values, and controller outputs at slots 29/41 match bitwise. Computed mix passes C control→RMS→catalog norm→FFN branch; 192 routes, 55,296 inputs and recurrent checks pass. Full Inkling inference remains unsupported. Next P1.279 binds `blk.11.ffn_res_query.weight` through the verified catalog. T5500 at `192.168.0.203` remains unreachable; no fresh CPU/GPU baseline.

## 2026-12-06 P1.277 update

- P1.263 captures were generated on local AMD Ryzen 7 5700U, one CPU thread, ggml Release `-O3 -march=native -fopenmp`, `GGML_NATIVE=ON`, compiler 14.2.0; host exposes AVX2/FMA/F16C. T5500 direct IP `192.168.0.203` remains unreachable, so this is not the T5500 baseline. Next P1.278 implements runtime-dispatched AVX2/FMA state-mix while retaining scalar fallback and exact FFN parity gate.

## 2026-12-06 P1.276 update

- Pinned ggml scalar `ggml_vec_dot_f32` multiplies F32 operands before widening to double; C state mix now follows that order for scores and weighted reductions and asserts exact scalar-order parity. Model capture residual remains, likely tied to unknown SIMD/build path; P1.277 identifies the capture CPU/ISA/compiler before implementing SIMD parity. Do not relax the FFN bytewise gate.

## 2026-12-06 P1.275 update

- Composed C state mix→controller→RMS→learned norm at slots 29/41. Weighted activations differ from captures by `7.15e-7` and `1.43e-6`; the existing FFN branch requires bytewise equality, so projection was not run and thresholds were not relaxed. Next P1.276 traces pinned upstream CPU reduction order.

## 2026-12-06 P1.274 update

- P1.274 adds C scaled score/softmax/weighted state mixing; 48 probability values and 36,864 mix values pass at slots 29/41, and computed mix feeds the C controller with maximum error `7.62939e-06`. Next P1.275 composes computed mix through control/RMS/catalog norm into the C FFN branch. T5500 direct IP `192.168.0.203` currently returns `No route to host`; no current Qwen4/GPU baseline.

## 2026-12-06 P1.273 update

- P1.273 loads `blk.11.ffn_norm.weight` through the validated catalog and feeds the actual F32 vector to C weighting; raw data matches P1.226 capture bitwise. Full 192-route branch passes. Next P1.274 computes later-pass state mix in C from captured stack/query.

## 2026-12-06 P1.272 update

- P1.272 maps remaining capture inputs and identifies `blk.11.ffn_norm.weight` (F32, 2,304 values, 9,216 bytes) as the smallest next catalog binding. Controller/message projections, router, conv/state references, and attention remain capture-driven. P1.273 binds this norm vector to the C path; next P1.274 implements the captured state-mix operator in C.

## 2026-12-06 P1.271 update

- P1.271 now reads layer-11 IQ3_XXS gate/up and IQ4_NL down payloads through the validated 704-entry catalog and bounded verified reader, retaining buffers through C calls. The full P1.269 branch passes again. Other weights and graph inputs remain capture-driven. P1.272 audits these inputs; next P1.273 binds the single F32 FFN norm vector.

## 2026-12-06 P1.270 update

- P1.270 clarifies that a validated Python catalog/raw payload reader exists for all 704 GGUF tensors, but no C/runtime binding connects these descriptors and buffer lifetimes to operator views; recurrent slot APIs have no full graph scheduler. P1.266 wording was corrected. P1.271 binds the layer-11 IQ3_XXS/IQ4_NL payload pair through the validated reader; next P1.272 audits remaining capture-driven inputs.

## 2026-12-06 P1.269 update

- P1.269 computes later-pass controller/RMS/weight values in C and passes those arrays directly into the IQ3_XXS projection path after exact capture parity. All 192 routes and recurrent checks pass. Remaining model weights/routes/gates/state references are capture-driven. Next P1.270 audits ownership/offsets and visit scheduling for a minimal executable layer connector.

## 2026-12-06 P1.268 update

- P1.268 now runs captured P1.263 operands through C control → RMS → learned norm weight; all RMS/weighted values match P1.225/P1.226 bitwise across slots 29/41. P1.269 passes computed normalized arrays into the C FFN projection and validates through recurrent convolution; next P1.270 audits model payload/state scheduling. No full runtime/performance/GPU claim.

## 2026-12-06 P1.267 update

- P1.267 adds baseline-safe C loop control; all 36,864 outputs at slots 29/41 match the pinned capture exactly. Invalid count, NaN/overflow atomicity, overlap, and no-AVX checks pass. P1.268 implements the C RMS/weight stages; next P1.269 composes the normalized output with the C FFN branch. Full model and GPU remain unsupported/gated.

## 2026-12-06 P1.266 update

- P1.266 confirms there is no GGUF payload binder, Inkling graph scheduler, or shared C control/RMS operator. Operator APIs still require caller-owned validated views. Next P1.267 adds a bounded baseline-safe C controller against P1.263 captures. No full runtime or GPU work.

## 2026-12-06 P1.265 update

- P1.265 combines P1.263 mix math, P1.264 exact control/RMS joins, and the P1.261 C FFN route/convolution/output/state checks in one command. It validates separate pinned captures; there is still no executable physical-layer graph or full runtime. Next P1.266 audits the smallest safe one-visit graph connector.

## 2026-12-06 P1.264 update

- P1.264 confirms 36,864 later-pass control-output values match P1.225 RMS inputs bytewise at slots 29/41. RMS, learned weighting, and C FFN stages are already validated separately; next P1.265 composes those checks with the new capture. T5500 IP `192.168.0.203` is currently unreachable; no GPU work.

## 2026-12-06 P1.262 update

- P1.262 finds P1.221 mix output at slot 11 cannot represent the later-pass `mixed_cur` inputs at slots 29/41 (max differences 9.73839/9.678871). The later-pass state stack/query/probability/mix outputs are missing from one same-run capture; next P1.263 captures and validates that bridge before combining attention/state with the FFN harness.

## 2026-12-06 P1.263 update

- P1.263 now captures later-pass state mixing and control tensors at slots 29/41 in one pinned CPU run. Independent F64 softmax/mix errors are at most `8.17e-8`/`3.42e-6`; mix output matches same-run control input and P1.223 bytewise. Next P1.264 audits control-output → FFN-normalization joins; no full model runtime, generation, performance or GPU claim.

## 2026-12-06 P1.261 update

- P1.261 adds one-command FFN branch validation from P1.226 normalized inputs through actual C expert/down/aggregation/convolution to captured `ffn_out`. 55,296 inputs bridge bitwise; 192 routes pass; max scalar convolution error `2.8404e-6`, captured output error `5.2744e-4`. Attention/loop-state remain separate; next P1.262 audits that join. No full model runtime/benchmark/GPU result.

## 2026-12-06 P1.260 update

- P1.260 compares composed C FFN outputs to the pinned `ffn_out` callback at slots 11/29/41: 55,296 values pass `0.005`, max error `5.2744e-4`. Independent convolution parity and state invariants remain green. Next P1.261 defines the attention/state plus FFN host integration harness; no full runtime, generation, performance or GPU result.

## 2026-12-06 P1.258 update

- P1.258 feeds the actual C down/weighted aggregate into the role/visit-bound recurrent convolution at layer-11 slots 11/29/41. All 55,296 outputs match the independent scalar reference within `2.8404e-6` (`1e-4` tolerance); recurrent history, slice/slot isolation, chunk parity and reset replay pass. P1.259 confirms remaining Stage D gaps are graph/scheduler integration across separate attention/state and FFN slices plus the GGUF loader seam. Next P1.260 scopes a deterministic one-visit host harness. See [report](../history/2026-12-06-p1-258-down-aggregate-convolution.md). Full inference/performance/GPU remain unvalidated; T5500 SSH to `192.168.0.203` is unavailable.

## 2026-12-06 P1.257 update

- P1.257 composes actual layer-11 C IQ3_XXS→SITU→IQ4_NL down outputs through C weighted top-k aggregation across slots 11/29/41. 192 routes and 55,296 aggregate values match the upstream aggregate/recurrent input within `3.8267e-4` max (`0.005` tolerance). The recurrent C convolution has not yet consumed this composed tensor. Next: P1.258. See [report](../history/2026-12-06-p1-257-down-weighted-aggregate-composition.md).

## 2026-12-06 P1.256 update

- P1.256 adds a baseline-safe C operator for scaled router weighting and top-k position ordered reduction. All 192 captured routes and 55,296 outputs match the upstream aggregate and recurrent convolution input bitwise; no-AVX audit and three deterministic tests pass. Next P1.257 will feed P1.254 C down-projection outputs into this operator and the recurrent convolution. See [report](../history/2026-12-06-p1-256-weighted-moe-aggregation.md).

## 2026-12-06 P1.254 update

- P1.254 composes actual layer-11 IQ3_XXS gate/up, C SITU and IQ4_NL down projection across all 192 routes at slots 11/29/41. All 442,368 down outputs pass at max error `2.9953e-4`; SITU remains below `2e-6`, and activation/IDs bridge bitwise. This remains a CPU operator chain without graph runtime or performance claims. P1.255 finds there is no C API for weighted expert reduction; source requires accumulation by top-k selection position (descending biased-score rank), not numeric expert ID, before recurrent convolution. Next P1.256 implements and validates that operator. See [report](../history/2026-12-06-p1-254-iq3-situ-iq4-down-composition.md). T5500 SSH remains unavailable at direct IP; GPU results remain pre-reboot.

## 2026-12-06 P1.253 update

- P1.253 confirms the validated C SITU output feeds the existing IQ4_NL indexed dispatcher directly: F32 activations are quantized to pinned Q8_0, then projected/scattered with token-major route slots. P1.242 already proves activation and expert-ID continuity across slots 11/29/41. P1.254 now runs that edge with actual GGUF weights; no full runtime or performance claim.

## 2026-12-06 P1.252 update

- P1.252 composes indexed IQ3_XXS projection and scalar C SITU across 192 routes and 3 visits. The 221,184 activation outputs match P1.240 within `1.91e-6`; no loader or graph integration is claimed. Next: P1.253 audit SITU-to-IQ4_NL down-projection input/route contracts. T5500 SSH to `192.168.0.203` timed out; GPU1 evidence remains pre-reboot. See [P1.252 report](../history/2026-12-06-p1-252-iq3-situ-composition.md).

## 2026-12-06 P1.242 update

- P1.242 bridges the model-backed layer-11 MoE activation path across independent captures at slots 11/29/41: P1.240 SITU output to P1.185 IQ4_NL route inputs, P1.231 top-k IDs to route IDs, P1.185 route outputs to P1.240 down projection, and P1.240 down projection to P1.234 expert outputs all match bitwise. The full IQ4_NL row projection remains independently assembly/C exact and within upstream tolerance. The remaining gate/up arithmetic gap is the merged IQ3_XXS projection. T5500 remote refresh is currently unavailable at direct IP 192.168.0.203; no post-reboot benchmark was run. Next: P1.243 audit gate/up decoder and projection coverage. See [P1.242 report](../history/2026-12-06-p1-242-situ-down-projection-bridge.md).

## 2026-12-06 P1.241 update

- P1.241 maps the IQ3_S model inventory to projection evidence: 21 IQ4_NL `ffn_down_exps` tensors, 45 indexed nodes and 2,880 active routes are covered; project assembly/C parity is exact and maximum upstream error is `8.16e-4` (< `5e-3`). Layer 11 is included. Next: P1.242 bridge P1.240's model-backed SITU outputs and selected expert IDs to P1.185 route inputs/results. A fresh GPU baseline refresh was attempted by direct IP `192.168.0.203`, but SSH returned `No route to host`; the existing Qwen4 GPU1 baseline is pre-reboot and no new load was started. See [P1.241 audit](../history/2026-12-06-p1-241-down-projection-coverage-audit.md).

## 2026-12-06 P1.240 update

- P1.240 captures model-backed merged expert gate/up, split views, SITU activation and down projection at layer-11 slots 11/29/41. Split views match bitwise; staged F32 SITU formula worst error is `1.91e-6` under `2e-6`. The callback checks activation ancestry into the down projection. The capture ran on upstream CPU with one thread; this is not project-runtime or performance evidence. T5500 reboot inventory is current: 12-thread Xeon X5675, 94 GiB RAM, two idle V100s with 0 MiB allocated and 150 W configured cap. Next: P1.241 audit down-projection format/operator coverage. See [P1.240 report](../history/2026-12-06-p1-240-situ-validation.md) and [P1.239 audit](../history/2026-12-06-p1-239-expert-operator-audit.md).

## 2026-12-06 P1.239 update

- P1.239 audits the pinned Inkling2 expert graph: merged gate/up projection feeds SITU (`beta=4.0`, `linear_beta=25.0`) before down projection; P1.234–P1.238 cover only the latter weighting/aggregation/convolution chain, not gate/up activation. Next: P1.240 capture and validate SITU at slots 11/29/41. T5500 is reachable after reboot at `192.168.0.203`; both V100s currently show 0 MiB allocated, 0% utilization, 150 W configured limit, 46–48 C, and 25–27 W idle. See [audit](../history/2026-12-06-p1-239-expert-operator-audit.md) and [source record](../history/evidence/2026-12-06-p1-239-source.txt).

# Current project state

## 2026-12-06 Inkling connected MoE-to-FFN-convolution validation

- P1.238 connects the P1.237 aggregate to the static FFN convolution oracle at slots 11/29/41. C transition errors versus upstream raw convolution are <=`9.54e-7`; upstream `ffn_out` matches residual addition and `1/sqrt(5)` scaling bitwise. This is connected operator evidence, not full model inference. Next: P1.239 audit remaining uncovered expert execution. See [report](../history/2026-12-06-p1-238-ffn-convolution-composition.md).

## 2026-12-06 Inkling MoE aggregation into convolution input

- P1.237 validates the source-order F32 sum of eight weighted expert outputs bitwise at slots 11/29/41. Each 18,432-value aggregate also bridges bitwise to the matching P1.202 convolution input. GGML storage ordering is pinned by tests. Next: P1.238 validate the static FFN short-convolution equation using this input and the captured history/filter. See [report](../history/2026-12-06-p1-237-moe-aggregate-validation.md).

## 2026-12-06 Inkling FFN recurrent history/write address map

- P1.236 derives the FFN convolution's recurrent history and state write ranges from the pinned source and metadata: 27,648 bytes at offset 52,224 in each 79,872-byte row, with slots 11/29/41 checked against P1.203. This is a static address mapping backed by prior state-owner tests; the upstream graph's `CPY` node is not directly captured. Next: P1.237 ordered expert aggregation into convolution input. See [report](../history/2026-12-06-p1-236-ffn-conv-state-address.md).

## 2026-12-06 Inkling FFN post-convolution bridge

- P1.235 captures the same-run FFN graph at slots 11/29/41 and verifies pointer ancestry from weighted MoE output to `ffn_out`. Each callback emits 18,432 finite F32 values; P1.233 and P1.234 arithmetic bridges pass again. Convolution arithmetic and recurrent-history writes remain open. Next: P1.236 map the convolution history read and state write slice. See [report](../history/2026-12-06-p1-235-ffn-post-convolution-bridge.md).

## 2026-12-06 Inkling router-weight normalization reference

- P1.233 validates selected-weight row sums, epsilon (`1e-20`) and normalized outputs at slots 11/29/41. F64 row-sum error is at most `1.20e-7`; denominator matches F32(sum + epsilon) exactly; normalized outputs match F64 division rounded to F32 bitwise. Next: P1.234 pre-expert activation weighting. See [report](../history/2026-12-06-p1-233-router-weight-normalization.md).

## 2026-12-06 Inkling post-expert router weighting reference

- P1.234 validates the post-expert down-projection output multiplied by normalized router weights scaled by the model's `expert_weights_scale=8`. At slots 11/29/41, all 147,456 products per slot match F32 multiplication bitwise and normalized inputs bridge to P1.233 bitwise. This remains upstream CPU reference evidence. Next: P1.235 weighted output to FFN post-convolution mapping. See [report](../history/2026-12-06-p1-234-moe-weighted-output.md).

## 2026-12-06 Inkling router-weight gather reference

- P1.232 confirms the upstream `GET_ROWS` router-weight operation gathers all 8 selected sigmoid probabilities exactly for each of eight tokens at slots 11/29/41. It links P1.229 probability captures and P1.231 expert IDs bitwise. Weight normalization and expert execution remain unvalidated. Next: P1.233 selected-weight normalization. See [report](../history/2026-12-06-p1-232-router-weight-gather.md).

## 2026-12-06 Inkling router top-k reference

- P1.231 captures upstream CPU top-8 expert IDs from the model-backed biased router scores at slots 11/29/41. All selections are valid for the 128-expert layer; score bridges to P1.230 match bitwise. This remains reference-graph evidence and does not enable Inkling runtime inference. Next: P1.232 selected-ID to router-weight gather mapping. See [report](../history/2026-12-06-p1-231-router-topk-validation.md).

## 2026-12-06 Qwen4 GPU1 reference baseline

- P0.19d ran upstream llama.cpp against the hashed active Qwen4 UD-Q3_K_XL model with GPU0 hidden and six CPU threads pinned to physical cores 0–5. The highest tested setting, 32 offloaded layers, measured 97.632 tok/s prefill and 8.536 tok/s decode; the 30-layer provisional baseline measured 90.880/7.320 tok/s. A deterministic 30-layer server request returned `2`. This is not an `llm.asm` result and does not establish model quality or sidecar support. A 32-layer instantaneous power sample read 188 W against the configured 150 W limit; further load is paused. GPU1 returned to 0 MiB and 0% utilization. See [GPU1 report](../history/2026-12-06-qwen4-t5500-gpu1-baseline.md) and [manifest](../history/evidence/2026-12-06-qwen4-t5500-v100-gpu1-baseline.json).

## 2026-12-06 Qwen4 CPU reference baseline

- P0.19c ran upstream llama.cpp CPU-only on the T5500 against the active, hashed UD-Q3_K_XL shards. Six threads pinned to physical cores 0–5 measured 3.830214 tok/s mean 64-token prefill and 2.442576 tok/s mean 16-token decode; steady pidstat usage averaged 595.24%, peak RSS was 19,561,940 KiB. GPU monitoring observed both V100s at 0% throughout that CPU run. This is not an `llm.asm` benchmark and does not establish GPU safety or Qwen4 quality. P0.7 remains physically blocked despite the later bounded GPU1 reference and current idle allocation. See [report](../history/2026-12-05-qwen4-t5500-cpu-baseline.md), [manifest](../history/evidence/2026-12-05-qwen4-t5500-cpu-baseline.json), and [P0.7b refresh](../history/evidence/2026-12-05-t5500-p0-7b-idle-refresh.txt).

## 2026-12-05 Qwen4 target update

- User selected Qwen4-35B-A3B as the primary future target. T5500 `/data/models/qwen4-test/active` resolves to Unsloth UD-Q3_K_XL shards at cached revision `85a51187d937d87d799be9a10fa30732ee31432c`. A read-only audit captured existing user runs, including two-V100 sweeps, IQ4 MTP decode experiments and 100-question MMLU-Pro snapshots. They are preliminary external-engine results, not `llm.asm` benchmarks or matched Qwen4-vs-Inkling evidence. No Qwen4 support exists in this fork. P0.19b remains blocked by unverified sidecar/generation provenance and P0.7 safety evidence; P0.19c/d are upstream performance references only. See [research](../research/2026-12-05-qwen4-model-target.md) and [audit](../history/evidence/2026-12-05-qwen4-t5500-audit.json).

## 2026-12-05 P1.222 update

- P1.222 validates the three layer-11 RMS-normalized mix states against an independent F64 reference; stack order, P1.218 residual input and P1.221 downstream stack match bitwise. Candidate tensors are snapshotted at evaluation callbacks to avoid ggml buffer reuse. Next is P1.223 loop-control validation. This remains upstream CPU reference evidence, not Inkling runtime functionality. See the [P1.222 report](../history/2026-12-05-p1-222-ffn-stack-validation.md).

## 2026-12-05 P1.223 update

- P1.223 validates later-pass FFN mix control arithmetic at state slots 29 and 41. Captured F32 intermediates and outputs match the source operation sequence bitwise; the independent F64 expression differs by at most `3.152e-6`. This is pinned upstream CPU reference evidence only. Next: P1.224 post-control FFN normalization ancestry audit. See the [P1.223 report](../history/2026-12-05-p1-223-control-validation.md).

## 2026-12-05 P1.224 update

- P1.224 bridges the P1.220 normalization-input graph and P1.223 control capture: later control node labels match the graph roots at slots 29/41; slot 11 is the unwrapped mix reshape. This is a cross-run graph label check, not pointer identity. Next: P1.225 RMS arithmetic capture. See the [P1.224 report](../history/2026-12-05-p1-224-control-norm-bridge.md).

## 2026-12-05 P1.225 update

- P1.225 validates F32 FFN RMS normalization at slots 11/29/41 against F64 with worst error `2.386e-6`; later inputs bridge bitwise to P1.223 control outputs. Learned norm-weight multiplication remains open. Next: P1.226. See the [P1.225 report](../history/2026-12-05-p1-225-ffn-rms-validation.md).

## 2026-12-05 P1.226 update

- P1.226 validates the direct `blk.11.ffn_norm.weight` multiply bitwise for all three core visits. The normalized FFN activation now has validated value evidence through weighted RMS; MoE router/expert work remains open. Next: P1.227 router input audit. See the [P1.226 report](../history/2026-12-05-p1-226-ffn-norm-weight-validation.md).

## 2026-12-05 P1.227 update

- P1.227 confirms by same-run pointer identity that the weighted FFN norm output feeds `blk.11.ffn_gate_inp.weight` router MUL_MAT at slots 11/29/41 (128×8 logits). Next: P1.228 router logit arithmetic. See the [P1.227 report](../history/2026-12-05-p1-227-ffn-router-input-audit.md).

## 2026-12-05 P1.228 update

- P1.228 validates all 3,072 layer-11 router logits at slots 11/29/41 against F64 dense projection; worst error is `1.597e-6` with `1e-5` tolerance. Next: P1.229 gating function/probabilities. See the [P1.228 report](../history/2026-12-05-p1-228-router-logits-validation.md).

## 2026-12-05 P1.229 update

- P1.229 validates sigmoid probabilities from the P1.228 logits at all three slots; worst F64 error is `5.134e-8`. Selection bias and top-k remain open. Next: P1.230 bias addition. See the [P1.229 report](../history/2026-12-05-p1-229-router-sigmoid-validation.md).

## 2026-12-05 P1.230 update

- P1.230 validates `blk.11.exp_probs_b.bias` broadcast addition to router sigmoid probabilities bitwise at all three core slots. Next: P1.231 top-k selection mapping. See the [P1.230 report](../history/2026-12-05-p1-230-router-bias-validation.md).

## 2026-12-05 P1.190 update

- P1.190 adds a baseline-safe C owner for F32 recurrent R state with checked allocation dimensions, zero initialization, row/slot/full reset, bounds checks and destruction. The pinned 48×19968 allocation is 3,833,856 bytes; the Make target and no-AVX audit pass. It remains disconnected from KV storage and model inference. See the [P1.190 report](../history/2026-12-05-p1-190-recurrent-state-buffer.md).

## 2026-12-05 P1.189 update

- P1.189 derived pinned Inkling cache geometry from the exact llama.cpp source revision and GGUF metadata: 48 slots (8 full attention, 40 SWA), 6656 convolution channels, 19968 F32 recurrent-history elements per slot, and 3,833,856 recurrent bytes for one sequence without rollback snapshots. Context-dependent KV bytes remain dependent on selected K/V dtypes and context policy. Nothing was allocated or executed. See the [P1.189 report](../history/2026-12-05-p1-189-state-layout.md) and [source audit](../research/2026-12-05-inkling-state-layout.md).

## 2026-12-05 P1.188 update

- P1.188 binds all 48 metadata-derived visits to validated source tensor descriptors across the pinned model's 24 physical layers. Shared weights alias across loop passes while state-slot IDs remain unique. Topology drift and absent layer tensors reject; no payload, recurrent state or operator is executed. See the [P1.188 report](../history/2026-12-05-p1-188-graph-visit-tensor-binding.md).

## 2026-12-05 local CPU regression run

- CPU-only build and regression targets passed on the visible AMD Ryzen 7 5700U execution container, which is neither benchmark target. This run measures no model throughput. Target Qwen3 CPU and upstream Inkling reference benchmarks remain in prior evidence; fresh T5500 SSH still returns `No route to host`, while GPU execution remains gated. There is no `llm.asm` end-to-end Inkling benchmark. See the [run report](../history/2026-12-05-local-cpu-regression-baseline.md) and [console log](../history/evidence/2026-12-05-local-cpu-regression-baseline.txt).

## 2026-12-05 P1.187 update

- P1.187 derives the fixed Inkling visit/state-slot plan from validated source GGUF metadata. The pinned inventory reproduces all 48 visits and 48 independent slots; missing, mistyped and varying-loop metadata fails closed. The plan does not allocate model state or execute the graph. See the [P1.187 report](../history/2026-12-05-p1-187-loop-metadata-binding.md).

## 2026-12-05 P1.186 update

- P1.186 closes the fail-closed read-only Inkling loading boundary by combining the existing 704-record catalog with full-file identity verification and bounded raw range reads. Added adversarial missing/extra record, rank/shape drift and oversized-range tests; all 13 tensor-view tests pass. This does not implement Inkling loop/state execution, adapters, generation, semantic quality or performance measurement. See the [P1.186 report](../history/2026-12-05-p1-186-inkling-cpu-loading-boundary.md).

## 2026-12-05 P1.185 update

- P1.185 validated all 2,880 active IQ4_NL routes across 8 prompt tokens, 45 indexed nodes and 21 tensors using the pinned IQ3_S model. The range reader verified the full model digest, read 1.87 GB with a 663,552-byte maximum range, matched the C oracle exactly and stayed within `0.0008161` of upstream (limit `0.005`). This remains a standalone operator oracle, not Inkling generation or a performance benchmark. Next P1.186 is the fail-closed CPU model loader. See the [P1.185 report](../history/2026-12-05-p1-185-alltoken-iq4-nl-projection.md).

## 2026-12-05 P1.184 update

- P1.184 introduced bounded expert-range callbacks and validated 720 model-backed routes at token positions 0 and 7. Assembly/C matched exactly; upstream max error was `1.91e-6`, and each range was at most 663,552 bytes. P1.185 extended validation to all eight prompt positions. See the [P1.184 report](../history/2026-12-05-p1-184-model-backed-multitoken-projections.md).

## 2026-12-05 P1.183 update

- P1.183 composes stable route grouping, Q8_0 activation packing, typed IQ4_NL expert-row projection, and output scatter. Synthetic multi-token routes matched an independent C oracle exactly, including repeated experts, inactive slots and malformed-input checks; no AVX instructions were present. P1.184/P1.185 used its bounded callback against the pinned model. Model generation and performance remain unvalidated. See the [P1.183 report](../history/2026-12-05-p1-183-indexed-iq4-nl-projection.md).

## 2026-12-05 P1.182 update

- P1.182 validated the indexed route contract across token positions 0 and 7 from the pinned 8-token prompt capture: 45 `MUL_MAT_ID` nodes, 21 tensors, and 720 active routes. Stable grouping and scatter restored 1,658,880 captured upstream output values exactly; P1.184/P1.185 subsequently recomputed projections for those and all other prompt positions. See the [P1.182 report](../history/2026-12-05-p1-182-multitoken-indexed-dispatch.md).

## 2026-12-05 P1.181 update

- P1.181 added and tested a standalone indexed-expert route grouping/scatter contract. It preserves source expert IDs and within-expert source order, retains original output slots, and zero-fills inactive routes. The contract matches the pinned llama.cpp `MUL_MAT_ID` source loop; tests and no-AVX audit pass. This does not add a model scheduler or runtime. See the [P1.181 report](../history/2026-12-05-p1-181-indexed-expert-dispatch.md).

## 2026-12-05 P1.180 update

- P1.180 added baseline-safe IQ4_NL×Q8_0 expert row projection and Q8_0 packing. All 360 selected routes across 45 indexed graph nodes and 21 tensors validated; assembly/C matched exactly, upstream max error was `7.152557373046875e-7`, and streamed row chunks stayed at or below 663,552 bytes. This remains an oracle, not an Inkling scheduler/runtime. Next P1.181 specifies indexed route dispatch and output placement. See the [P1.180 report](../history/2026-12-05-p1-180-iq4-nl-q8-0-projection.md).

## 2026-12-05 P1.179 update

- P1.179 captured all 45 IQ4_NL `MUL_MAT_ID` graph uses (21 rank-3 expert tensors) for the fixed prompt's last token: 360 active routes and 111 unique experts. Pinned CPU llama.cpp uses Q8_0 activations for IQ4_NL; a Q8_K draft was discarded. Next P1.180 implements Q8_0 packing and validates selected expert rows against upstream. No numeric parity is claimed yet. See the [P1.179 report](../history/2026-12-05-p1-179-iq4-nl-indexed-route-audit.md).

## 2026-12-05 P1.178 update

- P1.178 adds a baseline-safe Q4_K×Q8_K row operator and checked typed range API. Pinned llama.cpp captured 30 uses across all 22 rank-2 Q4_K tensors in the fixed prompt; assembly/C matched exactly and upstream max error was `1.3828277587890625e-5`. This remains a local CPU oracle. Next P1.179 targets IQ4_NL, with 45 mapped graph uses across 21 tensors. See the [P1.178 report](../history/2026-12-05-p1-178-q4-k-graph-projections.md).

## 2026-12-05 P1.177 update

- P1.176 adds a baseline-safe Q6_K×Q8_K row operator. P1.177 extends the pinned llama.cpp graph callback to Q6_K, adds a checked typed Q6_K row-range API, and validates 119 fixed-prompt graph uses across all 49 rank-2 Q6_K tensors. Assembly/C results match exactly; maximum upstream error is `1.3113021850585938e-5`, with payloads streamed in chunks up to 2,580,480 bytes. This remains a local CPU oracle, not an Inkling runtime or performance result. See the [P1.177 report](../history/2026-12-05-p1-177-q6-k-graph-projections.md).
- Next P1.178: use the captured matrix type/use map to select the next unsupported source format with actual graph uses and establish its pinned block and numeric oracle before operator work. T5500 reachability and GPU safety/occupancy gates remain unchanged; target benchmark and end-to-end Inkling runtime gaps remain open.

## 2026-12-05 P1.140 update

- P1.140 defines an isolated Inkling CPU runtime boundary and staged oracle gates while preserving Qwen3 `.asmbin`; no execution support is claimed. See [design](../planning/2026-12-05-inkling-cpu-runtime-boundary.md) and [D-012](../planning/decision-log.md#d-012--isolate-inkling-cpu-execution-from-the-qwen3-runtime).
- P1.141 is a metadata-only contract validator. The first executable acceptance remains full base top-logit parity, then separate adapter parity. T5500 SSH, RTX occupancy and V100 safety gates remain unresolved.
- P1.141 now joins the serialized sidecar to the fixed source inventory hash and its independent validation digest; P1.142 verifies the pinned upstream base/adapter logits fixture files and tokenizer IDs. Both remain evidence-only and do not run `llm.asm` Inkling inference.
- P1.143 adds a tolerance-driven comparator for future `llm.asm` output against the pinned top-k fixture; it has no execution integration.
- P1.144 now exposes validated metadata views for all 704 IQ3_S tensors, preserving raw GGML IDs and offsets; it does not read payloads. P1.145 is bounded, source-verified raw tensor reads.
- P1.145 verified the full 11.4 GB IQ3_S artifact SHA outside Git and read/hash-checked 4 MiB of `output.weight` in 256 KiB chunks; independent `dd` matched. P1.146 decoded all 1.809M Q5_K blocks in actual `output.weight` against compiled upstream C and matched the generic GGUF reader's 463.16M-value F32 hash. P1.147 confirms all 704 local header records match the source inventory and prior per-type decode/reader oracle coverage is complete. P1.148 decoded all 704 local tensors serially and matched their existing oracle hashes with zero mismatches; graph/inference remain unimplemented. Next is P1.149: source and pin operator-level stage-D oracles before graph implementation.
- P1.149 inspected the exact upstream llama.cpp Inkling source revision: equations and order are available, while the checked fixture records only token IDs/final top-k logits and no intermediate tensors. Synthetic scalar operator fixtures P1.150–P1.162 supersede the original missing-equation-oracle gap but do not complete Stage D.
- P1.150 adds deterministic synthetic controller and one-query residual-mix traces checked against literal values and an independent compiled C transcription. This covers scalar primitives only; stage D remains incomplete. P1.151 is next for causal convolution and recurrent-state fixtures.
- P1.151 adds synthetic single-channel static/dynamic causal convolution and history-tail state fixtures, cross-checked by an independent compiled C transcription. No model/graph execution occurred. P1.152 is next for one-head attention score and softmax fixtures including relative bias and sink behavior.
- P1.152 adds synthetic one-head relative-bias and sink-aware attention score/softmax/value fixtures checked by an independent compiled C transcription. P1.155 caught that the first version double-counted the learned sink; it now subtracts learned sink from key biases and adds a zero sink to the denominator. Full graph attention remains unvalidated.
- P1.153 adds a synthetic sigmoid top-k fixture with selection bias, unbiased selected weights, normalization, scaling and weighted output aggregation. Ties are explicitly rejected because the pinned `std::sort` comparator defines no stable tie order. Expert activation/MLP and graph execution remain absent. P1.154 is next for SITU activation.
- P1.154 adds synthetic SITU activation fixtures for bounded gate/up and passthrough-up branches, with independent C agreement. P1.155 composes the residual-mix, controller, conv/state, attention, router and selected SITU primitives using explicit projected inputs; its full trace matches a separate C implementation. It is not a physical layer or model graph. P1.156 is next for Q/K clipping and QKV gating.
- P1.156 adds scalar rowwise Q/K L2 clipping with optional query scale and post-attention sigmoid QKV gating; four focused tests and a 37-test scalar regression pass. P1.157 adds a synthetic gated attention-output projection, post-convolution state update and block-boundary/non-boundary residual branches; 40 combined scalar tests pass. P1.158 documents NVIDIA, oneDNN and Tinygrad strategies for bounded candidate search, CPU dispatch diagnostics, and separating compile/schedule/kernel costs, with explicit non-transferability and hardware gates. P1.159 found `--cpu-info` reports startup capabilities/family but benchmark manifests did not capture it; the current AMD validation host is not either target. P1.160 adds strict raw/parsed CPU dispatch preflight data to baseline and paired CPU benchmark manifests; seven parser and manifest integration tests pass. P1.161 reruns the complete local CPU dispatch/Q4/SAFE_CPU regression successfully, but T5500 route remains absent; DOC.6/.7 are complete, P0.7/P0.10/P0.11 and P1.61 remain blocked, and P2–P5 remain gated. P1.162 composes one-query Q/K clipping, relative-bias attention, QKV gating, projection placeholder, post-convolution state and both residual branches; a 48-test scalar suite passes. P1.163 maps these scalar oracles to Stage D and confirms multidimensional projection/graph-state integration gaps. P1.164 validates a bounded real Q5_K output row against compiled C using a synthetic activation. P1.165 uses pinned upstream llama.cpp's layer-input API to capture the actual final normalized activation at logical layer 48; Python/C output.weight row-0 dots match bitwise, and the softcapped logit matches upstream token 0 within 0.000927. P1.166 streams all 200,058 unpadded output rows in 1,024-row chunks, emulates upstream Q8_K activation quantization, and validates every softcapped logit against pinned CPU llama.cpp: Python/C max error `5.34e-5`, upstream max error `7.63e-6`. P1.167 maps the production seam and confirms current `.asmbin` metadata/loader/matmul support cannot represent or execute Inkling2Loop Q5_K. Existing P1.140 already defines the isolated GGUF/sidecar architecture boundary. No `llm.asm` Inkling graph runtime, semantic quality, target benchmark or GPU result exists. P1.168 adds a baseline-safe scalar Q5_K×Q8_K assembly row operator; synthetic and actual model-derived row parity pass exactly against C, and the softcapped upstream logit error is 1.34e-5. Qwen3 SAFE_CPU/Q4/Q8 regression and no-AVX audits pass. P1.169 streams the assembly Q5_K×Q8_K matvec over all 200,058 unpadded logits; assembly/C error is zero and upstream max error is `4.01e-5`, within `0.005`. Next P1.170: implement baseline-safe assembly Q8_K activation quantization. P0 remote/GPU gates remain blocked.

**Snapshot date:** 2026-12-04  
**Working branch:** planning/inkling-cpu-quant-hybrid-autotune  
**Purpose:** compact resume context. See linked source documents for detail.

## 2026-12-05 continuation

- P1.120/P1.121 completed Python/C actual-reader parity for every tensor in pinned Inkling IQ3_S and IQ3_XXS artifacts (704/704 each); the Q2_0 reader now fails closed when legacy 64/128 group inference is ambiguous. This does not enable conversion or inference.
- P1.122 added an exact non-executable role map for all 704 IQ3_S tensor records against the pinned source contract. P1.123 is metadata validation; P1.61 remains blocked on T5500 route reachability. P0.7/P0.10 GPU gates remain closed.
- P1.123 validated 24 metadata fields on both pinned IQ3_S/IQ3_XXS headers and fixed a one-character error in the chat-template digest after fetching the pinned 6,868-byte source file. P1.124 will validate tokenizer IDs/template syntax against upstream fixture data.
- P1.124 confirmed all eight official tokenizer IDs match the upstream Inkling fixture and the template parses with the Transformers generation marker; template rendering and `llm.asm` execution remain untested.
- Latest validation follow-up: 262 deterministic Python tests pass; PTX tests need `libcuda.so.1`, server response tests need a tokenizer asset. See [validation report](../history/2026-12-05-validation-followup.md).
- Recent pushed commits: P1.120 `c1b1a23`; P1.121 `a63cd39`; work-log correction `d1d2bc9`.

## 2026-12-04 P0 inventory update

- The active target branch is `planning/inkling-cpu-quant-hybrid-autotune`, based on PTX ancestry. See [P0 lineage and evidence](../history/2026-12-04-p0-source-hardware-model-baseline.md).
- Fedora i5-13600K supports the existing AVX2/FMA CPU path; RTX 5060 Ti builds but its runtime test is blocked while the GPU is busy. The latest lock-held sample at 16:06 CDT measured 99% utilization and 15,015/16,311 MiB allocated; the project lock is available.
- T5500 Xeon X5675 has SSE4.2 and no AVX, NASM is absent, and the two V100 devices identify as SXM2. P0.8 topology telemetry now works. P0.13a independently cross-checked all 704 tensors in the official IQ3_S artifact; the earlier 724-tensor IQ3_XS comparison also passes. Physical V100 integration safety remains unresolved; latest telemetry showed about 14.8 GiB allocated per V100 by another `llama-server` process while utilization reported 0%.
- Exact Inkling model and Pi adapter metadata are pinned; local T5500 IQ3_XS GGUF publisher revision is unknown. No trained lookup table tensors were identified in its inventory.
- Codex CLI 0.149.0 exposed local skills in prompt input; root AGENTS.md was explicitly read because automatic injection was not shown by that check.
- P0.18 accepted the inventory with explicit target-specific blockers. Fedora AVX2 and T5500 SAFE_CPU Qwen3 baselines are recorded. A separate official llama.cpp v1.1.0 CPU reference now runs pinned Inkling IQ3_S and Pi-LoRA on T5500 (P0.11a/P0.15a); P0.11c preserves deterministic base/adapter token and top-k logit fixtures. These do not provide Inkling support in `llm.asm`. Project Inkling runtime, idle/locked RTX execution and V100 physical safety remain open.

## P0.11 CPU baseline follow-up

- A pinned Qwen3-0.6B Q8 fixture now has a Fedora AVX2 baseline and an actual T5500 X5675 SAFE_CPU baseline. CPU build/math, 16 server responses, four golden prompts, 27 KV snapshot checks, 470 loader-corruption cases and a one-chunk WikiText PPL check passed; three constrained decode smoke results were 25.90/38.60/36.85 tok/s and are noisy under host load. Evidence is linked from [the 2026-12-04 P0 report](../history/2026-12-04-p0-source-hardware-model-baseline.md) and [baseline knowledge](../knowledge/baselines.md).
- P0.11 remains blocked for complete target coverage: the optimized CPU binary requires AVX2/FMA/F16C, while `llm.asm` SAFE_CPU has been measured on X5675 with Qwen3 only. Upstream llama.cpp v1.1.0 runs pinned Inkling IQ3_S and loads the pinned GGUF Pi adapter on T5500 CPU, but `llm.asm` architecture/adapter support and semantic quality validation remain absent; RTX runtime remains occupied; physical T5500 V100 integration is unverified and the devices have active model allocations. No weights were copied into Git.
- The snapshot harness previously allowed missing models to become a silent 0/0 pass; it now fails on missing required fixtures, and regression requires a nonempty all-passing snapshot summary.
- P1.1–P1.4 and P1.7–P1.10 established optimized AVX2/FMA/F16C inference, the startup ISA gate, provisional i5 Q8 baselines, Q4_0 format/reference/export and v3 metadata. P1.6 dispatch coverage is complete. P1.5a–P1.5e added a separate SAFE_CPU path and actual T5500 Qwen3 baseline; these are Qwen3 fixed-token results, not Inkling validation. P1.11 scalar Q4_0 parity passes the no-AVX audit on Fedora and T5500. P1.12e enabled production v3 Q4 after synthetic matrices pass on AVX2 and SAFE_CPU. P1.13 passed the pinned Qwen3 BF16 quality screen for Q4 embeddings plus Q8 projections; all-Q4 failed. P1.14 paired measurements on actual i5-13600K and X5675 show a 12.1% smaller mixed model, stable near-parity short-context throughput on T5500, and noisy Fedora results with no reliable general speed claim. P1.15 defers new formats; P1.16 documents scope. Inkling base/adapter project runtime and quality, GPU execution and P0 physical safety remain open; the IQ3_XS and IQ3_S metadata inventories are now independently cross-checked. DOC.6–DOC.12 are complete. See [P1.13 Qwen3 report](../history/2026-12-04-p1-13-qwen3-quality-report.md), [P1.14 CPU report](../history/2026-12-04-p1-14-qwen3-cpu-benchmark.md) and [P1.5 safe-backend audit](../history/2026-12-04-p1-5-safe-backend-audit.md).

## Repository

- Working repository: [aliasfoxkde/llm.asm](https://github.com/aliasfoxkde/llm.asm).
- Architectural upstream: [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm).
- PTX CUDA source fork: [ryasrk/llm.asm](https://github.com/ryasrk/llm.asm).
- Current lineage passes through the PTX fork. Adding a remote does not alter GitHub fork-parent metadata.
- Keep origin pointed to the user's fork. Pin source SHAs before porting. Do not migrate or rewrite repository history as part of P0.

## Target systems

| Host | User-provided inventory | Constraint |
|---|---|---|
| Fedora | Intel i5-13600K, RTX 5060 Ti 16GB, 32GB RAM | AVX2 CPU and CC12.0 GPU; verify runtime features |
| Dell T5500 | Intel Xeon X5675, 2× V100 16GB, 96GB RAM reported | SSE4.2-safe CPU, CC7.0 Volta; verify physical power/cooling, RAM and PCIe/P2P |
| Android feasibility target | 2025 Moto G Stylus 5G, Snapdragon 6 Gen 3 / SM6475-AB, Adreno 710, 8GB physical + 8GB virtual RAM reported | Feasibility target only; verify exact handset, CPU features, Vulkan, NDK, thermals and accelerator support |

These are user-provided targets until validated on-device/on-host. Virtual memory is not physical model-resident RAM.

## Technical direction

- Treat alesha-pro as architectural upstream and ryasrk as selected PTX source.
- Preserve existing RTX Q8/ternary path.
- Do not assume X5675 supports AVX2 or CC8+ PTX runs on V100.
- CPU may dispatch GPU work using a VRAM-resident expert; GPU performs the math. CPU execution requires host-accessible weights.
- Use canonical host-resident tables where practical, bounded pinned staging and per-GPU caches; benchmark mapped-host reads against batched transfers.
- Distinguish trained PLE/Engram tables, runtime prompt-lookup caches and DFlash2 state.
- Autotuning is staged, bounded, quality-gated, fingerprinted and reversible.
- Future ARM direction: architecture-neutral interfaces, Linux AArch64/NEON CPU backend, then optional Android Vulkan/QNN exploration. Do not make ARM/mobile a P0–P5 prerequisite.
- Phone-server stretch: small local models and lightweight tasks over an authenticated LAN API; explicit service lifecycle, thermal/power controls and physical RAM budget are mandatory.

## Documentation and AI workflow

- Root README is the concise entrypoint; [docs map](../README.md) is the full documentation map.
- [Task index](../TASKS.md), [feature matrix](../FEATURES.md), [agent instructions](../instructions/AGENT.md), [handoff template](../instructions/handoff-template.md) and [AI workflow](../instructions/AI-WORKFLOW.md) are canonical.
- Four repository skills are authored under [.agents/skills](../../.agents/skills/README.md); Codex CLI 0.149.0 exposed them and three applicable skills were read and used. Root `AGENTS.md` was explicitly read because auto-injection was not shown in the client diagnostic; see DOC.6–DOC.7 and the [P0 report](../history/2026-12-04-p0-source-hardware-model-baseline.md).
- Actual target tool availability is recorded in the [tools inventory](../tools/inventory.md) and P0 host manifests (DOC.8–DOC.9).
- DOC.1–DOC.12 and P1.1–P1.16 are complete or explicitly deferred. P0.8 and P0.13 are now complete; P0 remains accepted with physical V100 safety, RTX runtime, Inkling runtime and target-coverage blockers. P2.1 source inventory is complete: the normal GPU module requires CC8.0, so the T5500 CC7.0 V100 needs a distinct path. P2.2 lock-protected, read-only inventory diagnostics and reports are complete; P0.19d adds an upstream GPU1 baseline, but project GPU load tests remain gated. P3–P5 remain gated; P6 is future/stretch.

## Immediate next actions

1. Wait for an idle RTX window to begin P2.3 under the repository GPU lock; do not load kernels while P0.10 remains closed.
2. Resolve P0.7 with verified carrier, auxiliary power, PSU/cabling, cooling and chassis documentation before any V100 load test.
3. Complete P1.37: define the exact source-backed execution contract for all Inkling layer families and stateful operators. P1.36 found the CPU model path is not specified; no full conversion/runtime work is ready. P1.35 reconciles 15 types / 704 tensors: 535 F32/BF16, 11 Q8_0 fully checked, 3 Q2_0 behind the Qwen3-only guard, and 155 tensors across 11 missing decoder types. P1.34 matched 40.1M values across all actual Q8_0 tensors to compiled C transcription; P1.33 passed one actual row through assembly matmul; P1.32 repacked one tensor and matched 2.36M values; P1.31 rechecked the artifact hash. P1.30 defines a non-loadable conversion manifest; P1.29 fixes/runs `make test-math`; P1.24 validates 704 metadata records; P1.23 proposes 48 visits; P1.22 proves v3 cannot encode Inkling topology. No project Inkling inference path exists.
4. Do not begin kernel rewrites, Volta stress tests or hybrid scheduling before their prerequisites and safety gates pass.
5. Keep P6 deferred unless the core sequence is complete or the user explicitly reprioritizes it.

- P1.37 completes a source-backed graph-role and stateful-operator contract for the 40 Inkling layer families (699 tensors); deterministic validation keeps it non-executable. Five global tensor records still need exact inventory expansion in P1.38. No runtime/inference support is added.

- P1.38 maps all five Inkling global GGUF tensor records to exact pinned metadata and source loader roles. The complete contract remains metadata-only and non-executable; P1.39 will join all 704 per-record metadata entries to graph roles.

- P1.39 expands and checks exact metadata for every Inkling tensor: all 699 layer records plus five global records match the pinned inventory one-to-one. The graph contract remains non-executable; 155 quantized tensors in 11 formats still lack decoders.

- P1.40 adds an isolated IQ4_NL decoder with deterministic synthetic Python/C parity. The 21 actual Inkling IQ4_NL tensors are not yet decoded; converter/runtime support remains off.

- P1.41 decoded one actual IQ4_NL tensor from the immutable model artifact in bounded chunks; 10,616,832 blocks matched the compiled C transcription bitwise. The slice was stored only in `/tmp`; T5500 SSH DNS failed in this session. Twenty same-format tensors remain unverified.

- P1.42 extends IQ4_NL parity to all 21 actual tensors (4,013,162,496 bytes including P1.41); each block matched the compiled C transcription. Only per-tensor hashes remain. Decoder is still standalone and does not enable GGUF conversion or inference.
- P1.43 wires IQ4_NL into generic GGUF tensor reads; the converter remains Qwen3-only and feature status is reader-only experimental. All 21 actual Inkling IQ4_NL tensors have source-oracle parity, but no full model load/inference exists.
- P1.44 adds a standalone Q4_K decoder with synthetic compiled-C parity. The 22 actual Inkling Q4_K tensors remain unverified; reader/converter integration and model support remain off.
- P1.45 validates actual blk.0.attn_q Q4_K payload (3,981,312 bytes / 27,648 blocks) bitwise against the compiled source transcription. The other 21 Q4_K tensors remain unverified.
- P1.46 completes actual Q4_K payload parity for all 22 tensors (74,317,824 bytes combined with P1.45); only per-tensor hashes and metadata are retained. The decoder remains standalone until P1.47 reader integration.
- P1.47 integrates Q4_K into generic GGUF tensor reads. Feature status is reader-only experimental; model conversion/inference and architecture support remain gated.
- P1.48 adds a standalone Q5_K decoder with synthetic compiled-C parity. The 29 actual Inkling Q5_K tensors remain unverified; reader/converter integration and model support remain off.
- P1.49 validates actual blk.0.attn_k Q5_K payload (1,622,016 bytes / 9,216 blocks) bitwise against the compiled source transcription. The remaining 28 tensors are unverified.
- P1.50 completes actual Q5_K parity for all 29 tensors (415,742,976 bytes with P1.49); only per-tensor hashes and metadata are retained. Reader integration is next.
- P1.51 integrates Q5_K into generic GGUF tensor reads. Feature status is reader-only experimental; model conversion/inference and architecture support remain gated.
- P1.52 adds a standalone Q6_K decoder with synthetic compiled-C parity. The 49 actual Inkling Q6_K tensors remain unverified; reader/converter integration and model support remain off.
- P1.53 validates actual blk.1.attn_k Q6_K payload (1,935,360 bytes / 9,216 blocks) bitwise against the compiled source transcription. The other 48 tensors remain unverified.
- P1.54 completes actual Q6_K parity for all 49 tensors (207,083,520 bytes); only per-tensor hashes/metadata are retained. Reader integration followed in P1.55; Inkling runtime support remains off.
- P1.55 integrates Q6_K type 14 in the generic GGUF reader and marks it experimental/reader-only. Actual generic-reader parity was verified for one pinned tensor in P1.56; converter architecture and full runtime support remain gated.
- P1.56 verifies generic-reader output on actual `blk.1.attn_k.weight`; its decoded hash matches the P1.53 compiled-oracle hash. All-tensor generic-reader parity is P1.57; no model inference or benchmark is implied.
- P1.57 verifies generic-reader output for all 49 actual Q6_K tensors (207,083,520 bytes) against payload and decoded hashes from oracle evidence. Q6_K remains reader-only experimental; conversion/runtime support is not implied.
- P1.58 passes 27 focused GGUF read/repack/conversion-manifest/export-metadata regression tests; see P1.59 for full actual quant generic-reader hash checks. Inkling runtime support remains off.
- P1.59 validates all 72 actual IQ4_NL/Q4_K/Q5_K tensors (4,503,223,296 bytes) through the generic reader against compiled-oracle payload/output hashes. Reader status remains experimental; no conversion or inference claim.
- P1.60 refreshes the Fedora CPU Qwen3 baseline from current branch commit 6c5f289. Five measured runs yielded 24.22 tok/s median decode and 28.09 tok/s median prefill under shared host/GPU load; four golden prompts, seven architecture variants, 27 snapshot checks, and one-chunk PPL pass. Treat throughput as contended review data, not an isolated performance comparison. No GPU activity was run. An extended Fedora CPU suite also passed SAFE_CPU synthetic inference, AVX2/scalar/threadpool Q4 and Q8, math/sampler, metadata, topology and Q4 dequant checks; see [P1.60 test log](../history/evidence/2026-12-04-p1-60-fedora-cpu-feature-suite.txt).

- P1.61 current-branch T5500 SAFE_CPU refresh is blocked before target inventory: configured `t5500` resolved to `192.168.0.203`, but SSH returned `No route to host`; no files or workload were staged. Retry after network route restoration; P0.7/P0.10 GPU gates remain closed. See [P1.61 evidence](../history/2026-12-04-p1-61-t5500-connectivity-blocker.md).

- P1.62 adds an isolated IQ3_S block decoder from pinned llama.cpp source; five compiled C/Python tests pass bitwise. It is not integrated into GGUF reads/conversion/runtime. P1.63 is actual four-tensor parity. P1.61 remains blocked before T5500 inventory by `No route to host`. See [P1.62 evidence](../history/2026-12-04-p1-62-iq3-s-decoder.md).

- P1.63 verified all four actual IQ3_S tensors from the pinned 11.4GB artifact in bounded HTTP ranges: 1.168GB total, 10,616,832 blocks, bitwise Python/C parity; only hashes/metadata retained. P1.64 generic reader integration is next. The decoder is not converter or `llm.asm` runtime support. P1.61 remains blocked on T5500 reachability. See [P1.63 evidence](../history/2026-12-04-p1-63-actual-iq3-s-tensors.md).

- P1.64 adds IQ3_S type 21 to `GGUF.read_f32`; 39 focused reader/conversion compatibility tests pass and the converter remains Qwen3-only. P1.65 will verify all four actual IQ3_S tensors through this reader in bounded chunks. No Inkling conversion or runtime support is implied. See [P1.64 report](../history/2026-12-04-p1-64-iq3-s-reader-integration.md).

- P1.65 verifies all four actual IQ3_S tensors through `GGUF.read_f32` in bounded chunks: all payload and decoded-F32 hashes match P1.63's compiled-oracle evidence; 41 compatibility tests pass. Only hashes/metadata were retained. IQ3_S remains reader-only; no conversion, `llm.asm` inference, adapter quality, performance or GPU behavior is established. P1.66 is a standalone IQ3_XXS decoder task. P1.61 still awaits T5500 route restoration; P0.7/P0.10 GPU gates remain closed. See [P1.65 report](../history/2026-12-04-p1-65-iq3-s-reader-actual-tensors.md).

- P1.66 adds standalone IQ3_XXS type 18 decode based on the pinned llama.cpp source. Five Python/C tests pass bitwise over directed and seeded synthetic blocks; block layout and lookup table hashes are recorded. No actual tensor or reader/converter/runtime path is covered. P1.67 is actual tensor validation. See [P1.66 report](../history/2026-12-04-p1-66-iq3-xxs-decoder.md).

- P1.67 establishes the pinned IQ3_XXS artifact has two type-18 tensors and validates both (520,224,768 bytes) with bitwise Python/C parity; payloads were not retained. P1.68 integrates type 18 in `GGUF.read_f32`, with 52 reader/conversion regression tests passing; the converter remains Qwen3-only. P1.69 will verify actual tensors through the reader. The metadata parser needed to bypass an unsupported type ID 42 and the 32 MiB header request temporarily included about 20 MiB of payload; the temporary file was deleted. See [P1.67](../history/2026-12-04-p1-67-iq3-xxs-actual-tensors.md) and [P1.68](../history/2026-12-04-p1-68-iq3-xxs-reader-integration.md).

- P1.69 validates both actual IQ3_XXS tensors through `GGUF.read_f32`; payload and output hashes equal P1.67's compiled-oracle results. 53 tests pass. IQ3_XXS is now generic-reader validated but still has no conversion/runtime support. P1.70 begins standalone IQ2_XXS decoding. See [P1.69 report](../history/2026-12-04-p1-69-iq3-xxs-reader-actual-tensors.md).

- P1.70 adds standalone IQ2_XXS type 16 decode using pinned llama.cpp tables and block formula. Five directed/seeded Python/C tests pass bitwise. It is not integrated into generic GGUF reads. P1.71 validated all six actual type-16 tensors. See [P1.70 report](../history/2026-12-04-p1-70-iq2-xxs-decoder.md).
- P1.71 parsed the exact GGUF header range ending at the artifact data offset (no tensor bytes included), found six IQ2_XXS tensors, and validated all six with bitwise Python/C parity: 1,051,066,368 bytes / 15,925,248 blocks. The pinned whole-file hash was not recomputed. P1.72 will integrate generic-reader support; no model runtime or conversion claim. See [P1.71 report](../history/2026-12-04-p1-71-iq2-xxs-actual-tensors.md).

- P1.72 integrates IQ2_XXS type 16 in `GGUF.read_f32`; P1.73 verifies all six actual tensors through that path, with payload/output hashes equal to P1.71 oracle evidence. 64 tests pass. IQ2_XXS remains reader-only, without converter/runtime or quality claims. P1.74 is standalone IQ2_XS decoding. See [P1.73 report](../history/2026-12-04-p1-73-iq2-xxs-reader-actual-tensors.md).
- P1.74 adds standalone IQ2_XS type 17 decoding from pinned llama.cpp block formula and tables. Five directed/seeded Python/C tests pass bitwise; no actual tensors or reader path are validated yet. P1.75 covers the six type-17 tensors in the pinned artifact. See [P1.74 report](../history/2026-12-04-p1-74-iq2-xs-decoder.md).
- P1.75 parsed the exact GGUF header range without payload bytes, found six IQ2_XS tensors, and validated all six with bitwise Python/C parity: 1,178,468,352 bytes / 15,925,248 blocks. The whole-artifact hash remains pinned, not recomputed. P1.76 integrates generic-reader support. See [P1.75 report](../history/2026-12-04-p1-75-iq2-xs-actual-tensors.md).
- P1.76 integrates IQ2_XS type 17 in `GGUF.read_f32`; P1.77 verifies all six actual tensors through the reader, with payload and F32 hashes matching P1.75. 75 tests pass. IQ2_XS is reader-only; converter/runtime and semantic quality remain unvalidated. P1.78 is IQ1_S standalone decoding. See [P1.77 report](../history/2026-12-04-p1-77-iq2-xs-reader-actual-tensors.md).
- P1.78 adds standalone IQ1_S type 19 decode with the pinned signed grid and ±0.125 delta. Five directed/seeded Python/C tests pass bitwise; no actual tensor or reader path is covered. P1.79 covers the three type-19 tensors. See [P1.78 report](../history/2026-12-04-p1-78-iq1-s-decoder.md).
- P1.79 validates all three actual IQ1_S tensors (398,131,200 bytes) with bitwise Python/C parity; only hashes and metadata were retained. P1.80 integrates generic-reader support. The whole artifact hash remains pinned, not recomputed. See [P1.79 report](../history/2026-12-04-p1-79-iq1-s-actual-tensors.md).
- P1.80 integrates IQ1_S type 19 in `GGUF.read_f32`; P1.81 validates all three actual tensors through the reader with hashes matching P1.79. 86 tests pass. IQ1_S remains reader-only; no converter/runtime or quality claim. P1.82 begins standalone IQ2_S. See [P1.81 report](../history/2026-12-04-p1-81-iq1-s-reader-actual-tensors.md).
- P1.82 adds standalone IQ2_S type 22 decoding with the pinned 82-byte block formula and 1,024-entry grid. P1.83 validates all six actual tensors (1,305,870,336 bytes) with bitwise Python/C parity; 80 related tests pass. P1.84 adds synthetic generic-reader dispatch coverage and preserves the converter architecture gate; P1.85 validates all six tensors through the reader with hashes matching P1.83 (1,305,870,336 bytes); 82 GGUF/reader tests pass. Converter/runtime and quality remain unvalidated. See [P1.85 report](../history/2026-12-04-p1-85-iq2-s-reader-actual-tensors.md).

- P1.86 adds standalone IQ4_XS type-23 decoding from the pinned 136-byte block layout using the IQ4_NL codebook; five synthetic Python/C tests pass bitwise. Actual tensors and reader integration remain next. See [P1.86 report](../history/2026-12-04-p1-86-iq4-xs-decoder.md).

- P1.87 validates all 37 actual IQ4_XS tensors (116,563,968 bytes) against the standalone Python/C oracle with bitwise parity; generic-reader integration is next. See [P1.87 report](../history/2026-12-04-p1-87-iq4-xs-actual-tensors.md).

- P1.88 adds IQ4_XS type-23 generic-reader dispatch with synthetic shape/alignment/truncation checks; 89 GGUF plus 5 runtime schema tests pass. Actual reader parity follows in P1.89.

- P1.89 validates all 37 actual IQ4_XS tensors through `GGUF.read_f32`; input/output hashes match P1.87 across 116,563,968 bytes; 89 GGUF tests plus one range verifier test pass. P1.90 will reconcile decoder coverage and remaining converter/runtime gates.

- P1.90 reconciles the IQ3_S and IQ3_XXS 704-tensor artifacts separately: both contain the same 15 GGML type IDs but counts differ by variant. Decoder/reader code exists for all 15; actual tensor parity is complete for only selected types within each variant. Full Inkling conversion/runtime and hardware gates remain blocked. See [P1.90 report](../history/2026-12-04-p1-90-quant-coverage.md).

- P1.91 validates the ten IQ4_XS tensors in the IQ3_S variant (30,081,024 bytes) with Python/C bitwise parity; P1.92 will validate the same tensors through the generic reader.

- P1.92 validates all ten IQ4_XS tensors in the IQ3_S artifact variant through `GGUF.read_f32`; hashes match P1.91. The type-23 payloads now have standalone-oracle and reader parity across both pinned variants (47 tensors total). P1.93 proceeds to IQ2_XS in the IQ3_S variant.

- P1.93 validates both IQ2_XS tensors in the IQ3_S artifact variant with Python/C bitwise parity across 392,822,784 bytes; P1.94 will verify generic-reader hash parity.

- P1.94 validates both IQ2_XS tensors in the IQ3_S variant through `GGUF.read_f32`; hashes match P1.93 across 392,822,784 bytes. IQ2_XS has actual decoder and reader parity across both variants (8 tensors total). P1.95 proceeds to IQ1_S in IQ3_S.

- P1.95 validates all three IQ1_S tensors in the IQ3_S artifact variant through standalone Python/C bitwise parity across 398,131,200 bytes; P1.96 will validate them through the generic reader.

- P1.96 validates all three IQ1_S tensors in the IQ3_S variant through `GGUF.read_f32`; hashes match P1.95 across 398,131,200 bytes. IQ1_S parity now covers both artifact variants in decoder and reader paths (6 tensors total). P1.97 proceeds to IQ2_S in IQ3_S.

- P1.97 validates all three IQ2_S tensors in the IQ3_S artifact variant with Python/C bitwise parity across 652,935,168 bytes; P1.98 will validate generic-reader parity.

- P1.98 validates all three IQ2_S tensors in the IQ3_S variant through `GGUF.read_f32`; hashes match P1.97 across 652,935,168 bytes. IQ2_S decoder and reader parity now cover both artifacts (9 tensors total). P1.99 proceeds to IQ3_XXS in IQ3_S.

- P1.99 validates all six IQ3_XXS tensors in the IQ3_S artifact variant with Python/C bitwise parity across 1,560,674,304 bytes; P1.100 confirms matching hashes through `GGUF.read_f32`. IQ3_XXS reader parity spans both pinned variants (eight tensors); converter/runtime and hardware gates remain blocked. Next is P1.101, IQ2_XXS parity in the IQ3_S artifact.
- P1.101 validates all six IQ2_XXS tensors in the IQ3_S artifact variant with Python/C bitwise parity across 1,051,066,368 bytes. Next is P1.102, matching these hashes through `GGUF.read_f32`; this does not establish Inkling conversion/runtime support.
- P1.102 confirms the six IQ3_S-variant IQ2_XXS payloads and `GGUF.read_f32` outputs match P1.101 hashes over 1,051,066,368 bytes. IQ2_XXS reader parity now spans both pinned artifacts (12 tensors); converter/runtime and hardware gates remain unresolved. Next is P1.103, IQ4_NL source-oracle parity in the IQ3_S variant.
- P1.103 validates all 57 BF16 tensors in the IQ3_S artifact (972,619,776 bytes) through `GGUF.read_f32`; output bits match direct little-endian BF16 expansion. The coverage map now records P1.34 Q8_0 reader parity and P1.103 BF16 parity. Next P1.104 validates the 478 actual F32 tensors; Inkling runtime and hardware gates remain unresolved.
- P1.104 validates all 478 F32 tensors in the IQ3_S artifact (147,523,584 bytes) through `GGUF.read_f32`; output hashes match direct little-endian identity. The IQ3_S variant now has actual reader parity for 701/704 tensors; the remaining three Q2_0 tensors are architecture-gated. Next is exact metadata inventory for the IQ3_XXS variant before expanding its actual-parity work.
- P1.105 captures and validates all 704 tensor records in the IQ3_XXS artifact from the exact 11,977,856-byte header range; its SHA and 15 per-type counts match pinned P1.83/P1.90 evidence. No tensor payloads were read. Next is P1.106, the five Q8_0 tensors in this variant.
- P1.106 validates all five Q8_0 tensors in the IQ3_XXS artifact variant (12,533,760 bytes) through `GGUF.read_f32` and the compiled C oracle. Next is P1.107, Q4_K actual parity for this variant.
- P1.107 validates all 21 Q4_K tensors in the IQ3_XXS variant (75,644,928 bytes) with Python/C bitwise parity. The two variants now have actual Q4_K parity for all 43 tensors, with reader parity on the IQ3_S variant. Next is P1.108, Q5_K parity in IQ3_XXS.
- P1.108 validates all 29 Q5_K tensors in the IQ3_XXS variant (406,010,880 bytes) with Python/C bitwise parity. Both variants now have actual Q5_K parity for all 58 tensors; generic-reader actual parity remains for the IQ3_S variant. Next is P1.109, Q6_K parity in IQ3_XXS.
- P1.109 validates all 29 Q6_K tensors in the IQ3_XXS variant (106,444,800 bytes) with Python/C bitwise parity. Both variants now have actual Q6_K parity for all 78 tensors; reader parity remains complete for the IQ3_S variant. Next is P1.110, IQ4_NL parity in IQ3_XXS.
- P1.110 validates all 18 IQ4_NL tensors in the IQ3_XXS variant (3,439,853,568 bytes) with Python/C bitwise parity. Both variants now have actual IQ4_NL parity for 39 tensors; the IQ3_S variant also has reader parity. Next is P1.111, the one IQ3_S tensor in the IQ3_XXS artifact.
- P1.111 validates the single IQ3_S tensor in the IQ3_XXS artifact (291,962,880 bytes) against the Python/C oracle.
- P1.112 validates all 57 BF16 tensors in the IQ3_XXS artifact (972,619,776 bytes) through `GGUF.read_f32` against direct expansion. Across both pinned variants all 114 actual BF16 tensors now pass generic-reader parity.
- P1.113 validates all 478 F32 tensors in the IQ3_XXS artifact (147,523,584 bytes) through `GGUF.read_f32` against direct identity. Across both variants all 956 actual F32 tensors pass generic-reader parity. P1.114 begins Q4_K generic-reader parity for the IQ3_XXS artifact.
- P1.114 validates all 21 Q4_K tensors in the IQ3_XXS artifact (75,644,928 bytes) through `GGUF.read_f32`, matching P1.107 payload and standalone decoded hashes. Q4_K generic-reader parity now covers all 43 tensors across both variants. P1.115 is next: Q5_K reader parity on IQ3_XXS.
- P1.115 validates all 29 Q5_K tensors in the IQ3_XXS artifact (406,010,880 bytes) through `GGUF.read_f32`, matching P1.108 payload and standalone decoded hashes. Q5_K generic-reader parity now covers all 58 tensors across both variants. P1.116 is next: Q6_K reader parity on IQ3_XXS.
- P1.116 validates all 29 Q6_K tensors in the IQ3_XXS artifact (106,444,800 bytes) through `GGUF.read_f32`, matching P1.109 payload and standalone decoded hashes. Q6_K generic-reader parity now covers all 78 tensors across both variants. P1.117 is next: IQ4_NL reader parity on IQ3_XXS.
- P1.117 validates all 18 IQ4_NL tensors in the IQ3_XXS artifact (3,439,853,568 bytes) through `GGUF.read_f32`, matching P1.110 payload and standalone decoded hashes. IQ4_NL generic-reader parity now covers all 39 tensors across both variants. P1.118 is next: IQ3_S reader parity on IQ3_XXS.
- P1.118 validates the sole IQ3_S tensor in the IQ3_XXS artifact through `GGUF.read_f32`, matching P1.111. All five IQ3_S tensors across both artifacts now pass actual and reader parity.
- P1.119 reconciles actual-reader parity: 701/704 IQ3_S and 698/704 IQ3_XXS tensors pass. The exact IQ3_XXS header now preserves `general.architecture=inkling2_loop`. Only Q2_0 (3/6 tensors) lacks actual reader parity; the converter asserts Qwen3 and relies on Qwen3-specific mappings. The assertion remains unchanged until a separate Inkling conversion/runtime path and source-backed parity tests exist.
- P1.125 assessed the tokenizer/template seam: API server templates are selectable, but native inference still uses the Qwen3 `.asmbin` tokenizer/model path. A label-only Inkling selector would misstate support, so no runtime change was made. P1.126 captured a clean current-head Fedora Qwen3 Q8 CPU baseline (decode median 34.16 tok/s, prefill median 36.26 tok/s) and passed 16/16 model-backed server tests with explicit pinned assets; the filtered Python suite passed 279 tests, while the unfiltered suite had three documented environment errors (missing `libcuda.so.1` and default server assets). P1.127 scored four pinned WikiText chunks at PPL 18.7969 ± 2.0518 on the same current-head model/binary; this is not comparable to the earlier, differently exported Q8 artifact. P1.128 binds the pinned Inkling runtime proposal to tokenizer/template hashes and token fixture IDs in a tested non-executable contract. P1.129 renders a pinned chat turn with Transformers 5.2.0 and confirms direct tokenizer parity; the pinned template ignores `add_generation_prompt`, emits no assistant prefix, and was not compared to llama.cpp rendering. P1.130 confirms both GGUF variants use EOS/EOT ID 200006 (`<|content_model_end_sampling|>`) while message-end ID 200010 is distinct; pinned llama.cpp adds missing EOS/EOT IDs to its EOG stop set. P1.131 joins the 704 source-role map, both architecture metadata checks, tokenizer/template evidence and stop-token records in an offline preflight; it still forbids conversion. P1.132 specifies a separate v1 JSON sidecar and emits a 704-record metadata-only IQ3_S source map; schema and fail-closed builder tests pass. P1.133 independently validates its 704 serialized records and rejects tampering/version/source drift. P1.134 reconciles the pinned Pi adapter config and 192 vLLM factor records; it finds `revision: null` and an unproven PEFT tensor crosswalk, so adapter execution remains gated. P1.135 confirms all four vLLM target names match the inventoried families (48 factors each). Both configs leave `revision: null`, and the canonical PEFT q/k/v/o crosswalk remains unproven, so adapter execution remains gated. P1.136 found identical base weight LFS object IDs across five public revisions at or before adapter publication, but the config's `revision: null` leaves the exact training commit unknown. The canonical PEFT q/k/v/o crosswalk remains unproven, so adapter execution is gated. P1.137 confirms the released training recipe and PEFT config do not pin the base revision, so the exact training commit remains unknown. The canonical PEFT q/k/v/o crosswalk remains unproven and adapter execution is gated. P1.138 compared the pinned PEFT and vLLM adapter artifacts and proved all 192 tensor payloads identical with a four-family name mapping; no model was loaded. `llm.asm` still has no Inkling or adapter runtime. P1.139 defines a full one-prompt CPU top-logit parity run (base, then adapter) as the first executable Inkling milestone; no integrated runtime exists. Next is P1.140, design a separate CPU runtime boundary and staged plan; T5500 reachability and GPU safety gates remain unresolved.
1. P0.1 — Confirm repository state; proceed through [Phase 0](../tasks/phase-0-source-hardware-model-baseline.md).
2. In parallel, complete DOC.6–DOC.7 by checking root instructions and skill discovery in the intended agent client.
3. Do not begin quantization, Volta ports or hybrid scheduling before P0 inventory and baseline gates.
4. Keep P6 deferred unless the core sequence is complete or the user explicitly reprioritizes it.


## Project separation and benchmark provenance

- llm.asm is the project documented here. Its benchmark claims must come from this repository's own controlled runs and artifacts.
- The user separately maintains a llama.cpp fork/project and benchmark session. Those results are external comparative context, not llm.asm measurements.
- Reported separate-project results (2026-12-04): T5500 with 2× V100 16GB ~200 tok/s aggregate; Modal H100 at c8 >1,050 tok/s aggregate; Modal H200 at c8 ~1,340 tok/s aggregate; RTX PRO 6000 worse in that comparison; cloud prefill reported ~29k, exact metric to be clarified.
- Fedora RTX 5060 Ti 16GB approaching the T5500 two-V100 ~200 tok/s is a hypothesis to test, not an established baseline.
- See [cross-project benchmark context](../research/2026-12-04-cross-project-benchmark-context.md). Do not merge these results into [llm.asm historical baselines](../knowledge/baselines.md).
- The roadmap remains actively evolving. MaxInfra is a possible future name only; no rename is approved.
