# Archived project memory chronology

This file preserves the prior append-only contents of `docs/memory/current-state.md` before that page was restored to a compact, current-state summary on 2026-12-08. Historical task claims remain evidence pointers, not current status; consult the phase checklist and linked reports for acceptance.

---

## 2026-12-06 P1.294 update

- P1.287 captures the normalized prior-pass bank stack, message scores/probabilities, and four-query output at slots 29/41. The catalog-bound `blk.11.loop_msg_query.weight` query 3 and separate pairwise C state-mix API reproduce the selected message bytewise; the original C reduction remains unchanged.
- P1.288 feeds that computed message into the existing controller/FFN CPU branch. Message/controller/RMS/weighted bridge results match bytewise; 55,296 input values and existing route/projection/aggregation/convolution/replay gates pass.
- P1.289 source audit maps the normalized two-state message stack to one prior-pass bank tensor and `bank_out`, each independently RMS-normalized at epsilon `1e-6`. P1.290 should capture those two raw tensors and validate C RMS reconstruction.
- P1.290 captures the raw bank and `bank_out` tensors at slots 29/41. Baseline-safe C RMS reconstructs the P1.287 normalized stack bytewise. P1.263, P1.281 and P1.287 artifacts remain unchanged.
- P1.291 takes the raw-state sidecar without the normalized message sidecar, computes RMS plus the pairwise loop message, and feeds it into the controller/FFN branch. Message/controller/RMS/weighted outputs and 55,296 bridge values match bytewise; downstream route/projection/aggregation/convolution/replay gates pass.
- P1.292 traces the main FFN residual-mix stack: normalized states are `blocks[-1]`, `blocks[-2]`, then `cur`, each RMSNorm epsilon `1e-6`. Next P1.293 captures those three raw values and reconstructs the normalized stack.
- P1.293 captures the three raw main FFN states; baseline-safe C RMS reconstructs the P1.263 stack bytewise for both slots. P1.294 should compute the main state mix directly from these raw states and use it in the connected FFN branch.
- P1.294 computes both main FFN and loop-message state mixes from raw captures, feeds them into the controller/FFN branch, and passes bytewise controller/RMS/norm/55,296-value bridge plus route/projection/aggregation/convolution/replay gates.
- P1.285 computes layer-11 state mix, controller concat, gates and controller output, then passes C RMS/catalog weight into the established FFN branch. Controller/RMS/weighted arrays match bytewise; 192-route projection/aggregation/convolution and replay checks pass for 55,296 inputs.
- T5500 is reachable over SSH at `192.168.0.203` after its 2026-12-06 reboot. Its active Qwen4 shards still point to UD-Q3_K_XL; GPU1 is idle and passed a small CUDA availability smoke. See the P0.19e artifact. Do not use a hostname alias. The earlier measured upstream Qwen4 baseline remains the latest throughput result; P0.7 still blocks expanded load due to the unresolved 188 W sample.
- The current result is still not full Inkling inference or a performance baseline. Later route and recurrent values remain captured; P1.295 should audit the next remaining input.
## 2026-12-06 P1.295 update

- P1.295 traced the remaining router selection boundary to descending `ggml_argsort_top_k` over biased F32 scores. All 24 captured token rows have finite, distinct values, and top-8 results reproduce the reference IDs.
- Next atomic task P1.296: implement baseline-safe CPU top-k from score rows and compare exact IDs. The router-score producer, raw activations, expert math, and recurrent updates remain capture-fed; no full runtime or performance baseline is established.
- The 2026-12-06 T5500 reboot temporarily interrupted SSH; the host recovered at `192.168.0.203`. The post-reboot hardware and GPU1 smoke is recorded under P0.19e. No new model throughput benchmark was run.

## 2026-12-06 P1.296 update

- P1.296 added a portable scalar C top-k kernel. Computed IDs exactly match all 192 pinned expert selections across state slots 11/29/41, with deterministic lower-ID ties and non-finite rejection.
- Router score rows remain capture-fed. P1.297 should connect computed IDs into the route/FFN verifier and keep captured IDs as an independent oracle.

## 2026-12-06 P1.297 update

- P1.297's opt-in computed top-k path now feeds CPU-selected IDs into the indexed expert projection and weighted aggregation. All 192 IDs match the pinned route captures, and the composed controller/FFN/projection/aggregation/convolution/replay gates pass.
- The original default capture-fed route mode remains intact and passed its regression run. Scores are still capture-fed; P1.298 should audit deriving them from current activations and model tensors.

## 2026-12-06 P1.298 update

- P1.298 confirmed layer-11 router logits come from `build_lora_mm(gate_inp, cur)`. The F32 `[2304,128]` catalog matrix payload matches all three upstream captures bitwise, and the activation is the same-run FFN norm-weight output.
- P1.299 should compute logits from the current branch activation and catalog payload, record numeric error against reference logits, and keep probabilities/selection bias out of scope until logits are accepted.

## 2026-12-06 P1.299 update

- P1.299 computes 128 router logits/token from the branch activation and catalog-bound F32 router matrix. Across all 3,072 logits, maximum absolute error is 1.4305115e-6 against the reference, within 1e-5. Baseline ISA checks and the full existing CPU FFN branch pass.
- Sigmoid probabilities and selection bias remain captured. P1.300 should derive sigmoid probabilities from these computed logits and compare to the reference before integrating the bias add.

## 2026-12-06 P1.300 update

- P1.300 computes the pinned GGML CPU sigmoid from computed router logits. All 3,072 probabilities are within 1.1920929e-7 maximum absolute error against P1.229, below the 5e-7 acceptance threshold; the scalar C kernel passed synthetic failure and overlap tests and the ISA audit.
- Selection bias remains capture-fed. P1.301 should bind `blk.11.exp_probs_b` and compute the biased scores from computed probabilities before routing.

## 2026-12-06 P1.301 update

- P1.301 adds catalog-bound `blk.11.exp_probs_b.bias` to computed sigmoid probabilities. All 3,072 biased scores are within 1.1920929e-7 maximum absolute error against P1.230; catalog bias matches callback captures bitwise.
- P1.302 should feed these computed biased score rows to baseline C top-k and use the resulting IDs in the expert branch.

## 2026-12-06 P1.302 and T5500 refresh

- P1.302 computes router logits → sigmoid probabilities → model-bound bias → C top-8. All 192 selected IDs match P1.231 and the computed IDs drive the CPU expert branch; 55,296 bridge values and projection/aggregation/convolution/replay gates pass. Positive minimum eighth/ninth score margins are recorded for slots 11/29/41.
- P1.303 gathers the selected probabilities from computed rows with computed IDs; all 192 values match P1.232 within `1.1921e-7` max error. P1.304 should audit exact pinned normalization reduction/rounding semantics before implementing a normalizer; downstream aggregation still uses captured normalized weights.
- T5500 is again reachable at `192.168.0.203` after reboot. The active model is UD-Q3_K_XL and GPU1 passed a small CUDA smoke; prior upstream Qwen4 CPU/GPU throughput remains the latest benchmark. P1.61's connectivity blocker is cleared and its CPU-only refresh is next. P0.7 still blocks expanded V100 load because the observed 188 W sample exceeds the configured 150 W reading.
- P1.61 is now complete: current-branch X5675 SAFE_CPU Qwen3 medians are 0.78/2.84/3.68/6.03 tok/s at 1/4/6/12 threads, all reproducing the prior output hash. The run used `nice 19`, hid CUDA, and left both GPUs idle. See the P1.61 report and manifest. P1.303 is the next router atomic task.

## 2026-12-06 P1.304 update

- P1.304 pins selected-router normalization to the upstream Linux CPU implementation: sequential double accumulation over F32 row values, one F32 sum cast, F32 scale/bias with `1e-20`, then F32 division. All sums, denominators, normalized values, and P1.232 gathered inputs match bitwise at slots 11/29/41. Source and capture hashes are in `docs/history/evidence/2026-12-06-p1-304-validation.json`.
- GPU1 at `192.168.0.203` was idle (0 MiB, no compute process) during this turn; GPU0 remained in use by the user's llama-server. Next atomic task: implement and test the baseline CPU normalizer; preserve the P0.7 V100 load gate.

## 2026-12-06 P1.305 update

- P1.305 adds the baseline scalar C router-weight normalizer. Computed router logits → probabilities → bias → top-k → gather → normalize passes for 192 values at slots 11/29/41. Results match the pinned arithmetic oracle bitwise and P1.233 captures within `5.9605e-8` maximum absolute error. Synthetic failure/alias tests and the integrated no-VEX/AVX audit pass.
- At the P1.305 checkpoint, normalized outputs were validation-only. P1.306's follow-up below connects them to the weighted aggregation path. T5500 GPU1 was already free at the last check; GPU0 remains the user's workload, and P0.7 still blocks expanded V100 load.

## 2026-12-06 P1.306 update

- P1.306 connected computed normalized router values to the weighted aggregate, applying the P1.234 model-pinned `expert_weights_scale=8.0`. Computed route → normalize → scale → aggregate passed at slots 11/29/41 for 192 routes and 55,296 outputs; maximum aggregate error was `3.82863e-4`, below `0.005`. Convolution/replay checks also passed. The initial unscaled attempt failed and exposed the required graph scale; that correction and evidence are recorded in the P1.306 report.
- Raw upstream layer-state inputs remain capture-fed; the expert projection/aggregation chain is computed from the validated FFN branch activation. Next atomic work is to audit the remaining raw state producers. GPU1 was available but unused; P0.7 power evidence and CC7.0/PTX8.0 incompatibility remain blockers for expanded V100 tests.

## 2026-12-06 P1.307 update

- P1.306 computes the expert projection/aggregation/convolution chain from a validated branch activation; it does not compute the raw upstream residual-state producers. P1.307 pinned those producers: `blocks` saves residual streams at attention-residual block boundaries, intermediate layers add input residual and attention output, and the FFN mixer normalizes/query-mixes the stack. See the source audit and P1.293 evidence.
- T5500 at `192.168.0.203` became unreachable again (`No route to host`, ping timeout). GPU1 was empty at the last inventory before that reboot. P1.308 later computed the nearest current residual sum; see the following update.

## 2026-12-06 P1.308 update

- P1.308 adds a checked scalar C F32 residual add. At slots 29/41, P1.218's `l_out-28/40 + attn_out-29/41` computes the P1.293 `ffn_inp-29/41` current raw state bitwise for 36,864 values. Prior-layer and attention operands remain captured; P1.309 should inject this computed current state into the FFN mix stack.
- T5500 remains unreachable over direct IP at the latest attempt. GPU1 status is therefore unverified since the reboot; no process was killed and no GPU workload was launched.

## 2026-12-06 P1.309 update

- P1.309 feeds the computed current residual into the three-state FFN mix. It matches the P1.293 raw current state bitwise, then the normalized stack, state mix, controller/RMS/weighting, router path, expert branch, aggregation and convolution/replay checks all pass at slots 29/41. The two block states and residual operands remain captured. See the P1.309 validation manifest.
- P1.310 should audit the two remaining captured block-state producers. The T5500 remains unreachable by direct IP; GPU1 is unverified since reboot.

## 2026-12-06 P1.310 update

- P1.310 pins the remaining raw state sources to token embedding plus token RMSNorm for the initial block state, and `l_out-5` for the next block state. The static captured block states match across recurrent visits 29/41. Audit evidence is in `docs/history/evidence/2026-12-06-p1-310-audit.json`.
- The smallest next connector is the eight-row BF16 token embedding gather and source-compatible RMSNorm/weight multiply. No embedding payload was read for P1.310. T5500 was reachable by direct IP; the GPU1 Qwen4 replica was stopped at the user's standing direction, and passive telemetry showed 0 MiB/0% with a 150 W cap. GPU0 remained running. No V100 kernel was launched because project PTX requires CC8.0 and P0.7 physical integration remains unresolved; see the P1.310 GPU-state evidence.

## 2026-12-06 P1.311 update

- P1.311 added an SSE2 assembly gather/widen path for BF16 token rows and computed token RMSNorm plus learned norm weighting with the existing baseline-safe C operators. For the pinned eight-token fixture, all 18,432 results match `block_previous_raw_state` at slots 29/41 bitwise. Full local and T5500 model SHA-256 checks match the pinned artifact.
- P1.312 should feed that computed initial state into the downstream FFN mix instead of the capture. GPU1 remains idle; P0.7 and the current PTX/CC7.0 mismatch still prohibit project GPU kernels.

## 2026-12-06 P1.312 update

- P1.312 replaces the captured initial token block state with the SSE2-gathered BF16 embedding → RMSNorm → norm-weight result and also keeps P1.309's computed current residual. At slots 29/41, the state mix, controller path, computed routing and expert branch through aggregation/convolution/replay all pass. Evidence is in `docs/history/evidence/2026-12-06-p1-312-validation.json`.
- P1.312 took about 16.5 minutes and reported roughly 68 GB process read volume for the 11.4 GB model, due to nested full-file checks/range reads. Share a verified model reader before adding more stages. Next: audit `l_out-5` for P1.313. GPU1 remains idle; no V100 kernel run because of P0.7 and CC7.0 incompatibility.

## 2026-12-06 P1.313 update

- P1.313 pins the layer-5 source equation to `l_out-5 = (l_out-4 + attn_out-5) + ffn_out-5`, with sequential F32 additions. The source audit and existing evidence hash checks pass; report and manifest are in the P1.313 history entry.
- P1.314 should capture those three raw operands at the existing graph visits, then reconstruct `l_out-5` and compare it with P1.293. This remains source-connector work, not full model execution. GPU1 stays idle under the unresolved P0.7 physical and CC7.0 compatibility gates.

## 2026-12-06 P1.314 update

- The optional reference capture now emits the layer-5 operands and source ancestry at slots 29/41. Two baseline-safe C residual additions reconstruct the P1.293 `l_out-5` oracle bitwise, and the five established sidecars remain unchanged. See `docs/history/evidence/2026-12-06-p1-314-validation.json`.
- P1.315 should supply that computed `l_out-5` to the existing CPU FFN state mix instead of its capture. This is still a connected branch, not full Inkling inference. GPU1 remains idle under the P0.7 and V100 compute-capability gates.

## 2026-12-06 P1.315 update

- P1.315 replaces `block_last_raw_state` with the computed two-add `l_out-5` in the integrated CPU branch. The initial state, current residual, layer-5 state, downstream controller/router/expert path, aggregation, convolution and replay pass at the recorded visits. Evidence is in `docs/history/evidence/2026-12-06-p1-315-validation.json`.
- Next: audit the source of `l_out-4` in P1.316. This branch is not full inference or a benchmark; GPU1 remains gated and idle.

## 2026-12-06 P1.316 update

- P1.316 confirms `l_out-4 = (l_out-3 + attn_out-4) + ffn_out-4`; the layer-4 captured output is static across slots 29/41. Layer 4 is sliding-window attention. See the P1.316 audit manifest.
- P1.317 should capture those operands and reconstruct `l_out-4` bitwise. No GPU or performance work was run.

## 2026-12-06 P1.317 update

- The pinned capture now emits layer-4 operands and ancestry at slots 29/41. Sequential C residual additions reconstruct P1.314's `l_out-4` bitwise; existing sidecars remain unchanged. See `docs/history/evidence/2026-12-06-p1-317-validation.json`.
- P1.318 should substitute computed `l_out-4` into layer-5 reconstruction, then rerun downstream CPU branch gates. This remains short of full inference or GPU work.

## 2026-12-06 P1.318 update

- P1.318 computes both layer-4 and layer-5 residual states, validates the layer-4 result against the layer-5 captured operand, and feeds computed layer-5 state into the FFN mix. All existing connected CPU router/expert/convolution/replay gates pass. See `docs/history/evidence/2026-12-06-p1-318-validation.json`.
- P1.319 should audit `l_out-3` and its layer metadata. Full inference, GPU and performance remain unvalidated.

## 2026-12-06 P1.319 update

- P1.319 confirms `l_out-3 = (l_out-2 + attn_out-3) + ffn_out-3`; layer 3 is sliding-window attention and the captured state is static across slots 29/41. See the P1.319 audit manifest.
- P1.320 should capture those operands and reconstruct `l_out-3` bitwise. No GPU or performance work was run.

## 2026-12-06 P1.320 update

- The reference capture now emits layer-3 operands and ancestry at slots 29/41. Sequential C residual additions reconstruct P1.317's `l_out-3` oracle bitwise; earlier sidecars remain unchanged. See `docs/history/evidence/2026-12-06-p1-320-validation.json`.
- P1.321 should substitute computed `l_out-3` into the layer-4 and layer-5 reconstruction and rerun CPU branch gates. Full inference and GPU work remain unvalidated.

## 2026-12-06 P1.321 update

- P1.321 now computes layers 3, 4, and 5 as a connected residual chain and feeds `l_out-5` into the CPU FFN mix. Each layer output matches its capture boundary bitwise, and all existing downstream CPU branch gates pass. See `docs/history/evidence/2026-12-06-p1-321-validation.json`.
- P1.322 should audit `l_out-2`. Layer-0-to-2 execution, full runtime, GPU and performance remain unvalidated.

## 2026-12-06 P1.322 update

- P1.322 confirms `l_out-2 = (l_out-1 + attn_out-2) + ffn_out-2`; layer 2 is sliding-window attention and the captured state is static across slots 29/41. See the P1.322 audit manifest.
- P1.323 should capture those operands and reconstruct `l_out-2` bitwise. No GPU or performance work was run.

## 2026-12-06 P1.323 update

- The reference capture now emits layer-2 operands and ancestry at slots 29/41. Sequential C residual additions reconstruct P1.320's `l_out-2` oracle bitwise, with earlier sidecars unchanged. See `docs/history/evidence/2026-12-06-p1-323-validation.json`.
- P1.324 should substitute computed `l_out-2` into the layer-3/4/5 chain and rerun downstream CPU branch gates. Full inference and GPU work remain unvalidated.

## 2026-12-06 P1.324 update

- The verifier now reconstructs layer-2 state and feeds it through computed layers 3–5 into the connected CPU FFN path. All four states match their captured boundaries bitwise at slots 29/41; CPU router, expert, aggregate, convolution and replay checks pass. See `docs/history/evidence/2026-12-06-p1-324-validation.json`.
- This remains deterministic CPU validation, not a throughput benchmark or full inference result. Layer-1 and earlier compute, full runtime, Qwen4 support and GPU execution remain unvalidated.
- P1.325 should audit `l_out-1` ancestry and layer metadata before any further chain extension.

## 2026-12-06 P1.325 update

- Pinned source and P1.323 capture lineage confirm `l_out-1 = (l_out-0 + attn_out-1) + ffn_out-1`; layer 1 is sliding-window attention. See `docs/history/evidence/2026-12-06-p1-325-audit.json`.
- P1.326 should capture `l_out-0`, `attn_out-1`, and `ffn_out-1`, then reconstruct `l_out-1`. Full runtime, GPU and performance remain unvalidated.

## 2026-12-06 P1.326 update

- Captured and reconstructed `l_out-1` using two sequential C residual additions; both 18,432-element visits match P1.323 bitwise, and all earlier sidecars are unchanged. See `docs/history/evidence/2026-12-06-p1-326-validation.json`.
- P1.327 should substitute computed `l_out-1` into the layer-2/3/4/5 CPU chain. No full inference, GPU execution or throughput benchmark has been established.

## 2026-12-06 P1.327 update

- Computed `l_out-1` now feeds the connected layer-2/3/4/5 CPU branch. All five layer outputs match captures bitwise at slots 29/41; downstream router, expert, aggregate, convolution and replay gates pass. See `docs/history/evidence/2026-12-06-p1-327-validation.json`.
- Layer-0 computation, full inference, Qwen4 support, GPU execution and throughput remain unvalidated. P1.328 should audit `l_out-0` and its input ancestry.

## 2026-12-06 P1.328 update

- Pinned source confirms layer 0 begins a residual block: initial token embedding is added to the block-state list, `ffn_inp-0` aliases attention output, and `l_out-0` is the FFN residual add. Token embeddings are BF16 `[2304,201024]`; see `docs/history/evidence/2026-12-06-p1-328-audit.json`.
- P1.329 should capture `ffn_inp-0` and `ffn_out-0` and reconstruct `l_out-0`. Full runtime, GPU and performance remain unvalidated.

## 2026-12-06 P1.329 update

- Captured the layer-0 FFN input/output and reproduced `l_out-0` with one baseline-safe C addition, bitwise at slots 29/41. Existing sidecars are unchanged; see `docs/history/evidence/2026-12-06-p1-329-validation.json`.
- P1.330 should substitute computed `l_out-0` into the connected layer-1/2/3/4/5 branch. No full runtime, GPU or throughput benchmark is established.

## 2026-12-06 P1.330 update

- Computed `l_out-0` now feeds the connected layers 1–5 CPU branch. All six layer outputs match captures bitwise at slots 29/41; downstream router, expert, aggregate, convolution and replay checks pass. See `docs/history/evidence/2026-12-06-p1-330-validation.json`.
- Embedding and layer-0 attention/FFN compute, full inference, Qwen4, GPU execution and throughput remain unvalidated. P1.331 should audit layer-0 operator ancestry.

## 2026-12-06 P1.331 update

- Pinned source and inventory audit verifies layer-0 attention/FFN operator order and all 20 layer-0 tensor contracts. Attention and FFN outputs remain capture-backed. See `docs/history/evidence/2026-12-06-p1-331-audit.json`.
- P1.333 composes the existing baseline-safe Q8_K packer and typed Q4_K row API across the P1.332 eight-token layer-0 Q fixture: 24,576 outputs match upstream within 9.54e-6, assembly/C exactly, and final-token input/Q8 hashes match P1.178. P1.334/P1.335/P1.336 pin, capture and validate the layer-0 K path: this is SWA using `attn_norm.weight` on the initial prompt; raw Q5_K `[2304,1024]` projection precedes convolution. All 8,192 outputs match upstream within 9.54e-6 and assembly/C exactly. P1.337 audits the layer-0 V SWA path: shared `attn_norm`, Q5_K `[2304,1024]`, convolution, reshape and RMSNorm; the non-SWA V norm/conv-projection tensors are absent. P1.338/P1.339 capture and validate V: 8,192 outputs match upstream within 8.11e-6 and assembly/C exactly, with the captured RMSNorm callback. P1.340 audits the layer-0 BF16 relative-position projection: normalized input `[2304,8]`, BF16 weight `[2304,384]`, projection `[384,8]`, reshape/clip then `Rcur-0`; SWA layer 0 skips tau. P1.341 captured the input/raw BF16 projection/Rcur callback on T5500 CPU; P1.342 validates all 3,072 BF16 projection outputs exactly and clipped Rcur within `9.54e-7`; P1.343 adds a baseline-safe scalar BF16 NASM projection with exact C parity on Ryzen 7 5700U and T5500 X5675; P1.344 shows scalar NASM at 6.677 ms/eight tokens (Ryzen) and 15.469 ms (X5675), with CPU-specific C ratios; P1.345 evaluates SSE2 against the saved runs. Graph dispatch, complete runtime, GPU execution and performance remain unvalidated. Graph dispatch, complete runtime, GPU execution and performance remain unvalidated.

## 2026-12-07 requested Qwen4 target update

- User's exact target is ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF plus jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA. Hub revisions and hashes for IQ3_XXS, its shared BF16 n-gram shard, and the default v2 F16 GGUF LoRA are pinned in [Qwen4 target research](../research/2026-12-05-qwen4-model-target.md). T5500's active server uses a different Unsloth UD-Q3_K_XL; the requested files were absent from `/data/models/qwen4-test` and the standard Hugging Face cache paths.
- P0.19f/g are complete: all three payload hashes and the model's second-shard n-gram link match pinned Hub metadata. Upstream llama.cpp `72a780e6a6b5e64aee96379f67765760003d7948` (`b12974`) completed CPU base/adapter request smokes, one bounded eight-layer GPU1 request, and a CPU-only OpenAI-compatible required function call. Details and raw logs are in [P0.19f/g baseline](../history/2026-12-07-qwen4-ista-pi-baseline.md). The adapter card recommends b12992+, but these bounded tests passed on b12974.
- The six-thread CPU-only baseline measured 2.516 tok/s prefill and 1.992 tok/s decode. The bounded GPU1 request peaked at 61 W/47 °C and returned to 0 MiB. The unresolved prior 188 W sample and physical power/carrier records still gate expanded/sustained GPU load. GPU0's hosted server was not touched; use only `192.168.0.203`, never a hostname alias.

## 2026-12-07 P1.345 update

- P1.345 adds a baseline-safe SSE2 BF16 relative projection operator and retains callable scalar NASM. Across the captured layer-0 fixture, SSE2 matches the grouped C oracle exactly, stays within `1.907349e-6` of upstream, and passes guard/range/tail tests. Scalar oracle parity and upstream checks remain intact. No AVX instructions are present.
- Five warmups and 31 rotating paired samples on one CPU thread measured the SSE2 path at 1.696 ms per eight projection set on Ryzen 7 5700U and 3.773 ms on T5500 Xeon X5675; speedups over scalar NASM were 3.752× and 4.087×. These are isolated operator results, not model tok/s. Evidence and raw samples are indexed in `docs/history/2026-12-07-p1-345-bf16-sse2-benchmark.md`.
- T5500 GPU0 remained at 14,855 MiB/0% during the CPU benchmark; GPU1 remained unused. P1.346 is to integrate the validated operator behind the layer-0 projection runtime entry point with scalar reference/fallback and validate the complete callback. Full graph dispatch/model runtime/GPU execution remain unvalidated.

## 2026-12-07 P1.346 update

- The default `inkling_bf16_project_range` C entry point now routes to baseline x86-64 SSE2. The scalar NASM path remains available through `inkling_bf16_project_range_scalar`, and historic scalar benchmark harnesses use it explicitly. No feature detection is needed for SSE2 on the repository's x86-64 target.
- Local and T5500 validation used identical runtime library hashes. Default output matches explicit SSE2 across the 3,072 model-backed projection values; clipped callback error is at most `1.430512e-6`. See `docs/history/2026-12-07-p1-346-default-sse2-integration.md` and its evidence.
- This is an operator API route, not complete graph/runtime integration. P1.347 will test whether multiple activations can reuse each BF16 weight and improve throughput without sacrificing exact kernel/oracle parity.

## 2026-12-07 P1.347 update

- The SSE2 batch4 projection API processes four token-major inputs together while reusing BF16 weights. Exact grouped-C parity, upstream tolerance, guards and synthetic tail widths 1–9 pass on both target CPUs. P1.347 evidence is in `docs/history/2026-12-07-p1-347-bf16-batch4-weight-reuse.md`.
- Paired 31-sample medians for eight projections were 1.262 ms batch4 versus 1.715 ms repeated single-token on Ryzen 7 5700U (1.359×), and 3.016 ms versus 3.772 ms on T5500 Xeon X5675 (1.251×). This is operator-only performance. T5500 GPU0 remained allocated at 14,855 MiB/0%; GPU1 stayed unused.
- P1.348 should provide a checked arbitrary-token-count API using batch4 groups and the SSE2 single-token remainder path. Full Inkling graph/runtime support remains unimplemented.

## 2026-12-07 P1.348 update

- Added a checked variable-token BF16 API that uses four-token weight-reuse groups and the SSE2 single-token path for the remainder. It rejects zero token counts and overflowing input/output byte offsets. Counts 1–9 pass exact fixture parity and output guards on both CPU hosts.
- Validation evidence and implementation limits are in `docs/history/2026-12-07-p1-348-variable-batch-api.md`. This remains a low-level operator API, not full graph/model runtime support. P1.349 will measure batch sizes 1–9 to confirm where grouping improves latency.

## 2026-12-07 P1.349 update

- Batch-size sweeps on Ryzen 7 5700U and T5500 Xeon X5675 confirm that group-of-four weight reuse has no meaningful gain for 1–3 tokens and improves the 4–9 token workloads. The current policy keeps single-token SSE2 for 1–3 and groups of four thereafter. Per-count manifests/raw samples are in `docs/history/2026-12-07-p1-349-batch-size-crossover.md`.
- The sweep is warm-cache CPU microbenchmarking only. P1.350 will test whether reusing weights across eight activations improves over two four-token batches. Full model runtime remains unsupported.

## 2026-12-07 P1.350 update

- An experimental eight-token SSE2 projection reuses each BF16 weight vector across eight activations and passes exact grouped-C parity, upstream tolerance, tail widths 1–9 and guard checks on both CPU hosts. P1.350 evidence is indexed at `docs/history/2026-12-07-p1-350-batch8-weight-reuse.md`.
- In paired 31-sample warm-cache runs, batch8 was 1.096× faster than two batch4 calls on Ryzen and 1.108× faster on T5500. Keep it experimental until P1.351 routes it through the variable-token API and mixed batch sizes are revalidated. This remains operator-only, not model throughput.

## 2026-12-07 P1.351 update

- Variable-token projection now uses batch8 groups, then batch4 groups, then single-token SSE2 remainder. Exact model fixture parity and counts 1–17 pass on both CPU hosts. The integrated eight-token path measures 1.503× repeated-single speed on Ryzen and 1.388× on T5500. See `docs/history/2026-12-07-p1-351-variable-batch8-integration.md` for complete crossover results and evidence.
- This remains an operator-only measurement. P1.352 will characterize cache state before additional tiling changes; complete model graph/runtime remains unsupported.

## 2026-12-07 P1.352 update

- Controlled CLFLUSH runs compare the eight-token variable API with repeated single-token projections. Batch speedups stay 1.474–1.495× on Ryzen and 1.385× on T5500 in warm and cold-weight modes. The 1.77 MB weight matrix is above L2 but below the 4 MiB and 12 MiB L3 caches; cold-start impact is under 1% in this fixture. Details and raw samples: `docs/history/2026-12-07-p1-352-bf16-cache-profile.md`.
- This is not evidence for matrices larger than LLC or sustained cache contention. P1.353 will inspect performance counter access and source-derived load counts.

## 2026-12-07 P1.353 update

- Linux perf hardware CPU events are blocked on the local system (`perf_event_paranoid=3`) and T5500 (`=4`). No system policy was changed. The deterministic source analyzer verifies vector-loop weight loads; its model shows one BF16 matrix operand pass per batch group and an 8× requested-load reduction for eight tokens. This is not physical traffic. See `docs/history/2026-12-07-p1-353-weight-load-analysis.md`.
- P1.354 rejected an isolated AVX2 BF16 batch8 candidate (0.852× SSE2 speed); P1.355 feature-major staging measured 1.359×/1.370× gains. P1.356 added checked generic dispatch; P1.357 ported the staged winner to NASM and measured 1.387×/1.391× direct-kernel speedups, with integrated dispatch at 1.339×/1.346× on Ryzen. P1.358's CLFLUSH-controlled profile measures 1.400× warm and 1.374× cold dispatch speedup on Ryzen; T5500 X5675 lacks AVX2 and matches SSE2 within 0.03%. P1.359 audits the only generic API call site: the benchmark harness; no production model path links or calls it. Full Inkling graph/runtime and model throughput remain unsupported.


## 2026-12-07 P1.361 update

- P1.358 measured the generic NASM dispatch at 1.400× warm and 1.374× CLFLUSH-cold vs explicit SSE2 on Ryzen; T5500 X5675 remains SSE2-only and matches within 0.03%. P1.359 proved the API is not reachable from supported inference. P1.360 recorded the typed loader/view/callback integration contract. P1.361 adds a read-only C BF16 range mapper with device/inode/size, descriptor, range and lifetime checks; strict synthetic mapping tests pass on Ryzen 7 5700U and T5500 X5675. P1.362 will join one pinned payload to the mapper and generic API. No model payload or GPU compute was used.

- P1.362 validated the mapped BF16 batch API on Ryzen and T5500 against all 3,072 pinned projection outputs. The T5500 run hashed the full model via the catalog reader and used that same fd; local used the verified extracted tensor artifact. Generic dispatch errors are `1.24e-5` (AVX2 Ryzen) and `1.91e-6` (SSE2 X5675). P1.363 will compose the layer-0 clipping callback; this remains an operator fixture, not model graph support.

- P1.363 composes the mapped layer-0 BF16 projection with the learned clip/Rcur callback; all 3,072 outputs pass on Ryzen (max `4.77e-6`) and T5500 (max `1.43e-6`). Failure atomicity, explicit lengths, finite checks, aliases and guards have synthetic C coverage. P1.364 audits the remaining join to attention output. This is still an operator callback, not a model graph.

- P1.364 confirms the layer-0 Q/K/V/R captures share the same normalized input bitwise across 18,432 values. P1.365 captures 21 graph roles from one pinned CPU run and validates source links, shapes, all 48 fused-attention callback visits, finite selected values and the exact zero sink. It does not validate attention arithmetic. P1.366 will compare raw same-run layer-0 attention operands/output to the existing dense F64 oracle.
- P1.366 captures raw layer-0 fused-attention inputs/output at the live callback (the GGML mask/index storage is reused later in the decode) and passes all 24,576 outputs against the independent dense F64 oracle with max error `1.91e-6`; table-minus-learned-sink matches exactly. This is fixed-prompt/initial-cache only. Next is same-run gate/product/output-projection/post-convolution validation, not a runtime claim.
- P1.365–P1.369 corrected layer-0 captures now assign prompt positions 0–7 explicitly. Flash dense parity max error is `1.91e-6`, Q6_K×Q8_K projection max error `7.67e-8`, and initial-state SSM_CONV/residual/`attn_out` parity is exact. P1.370 traced the prior mismatch to omitted llama_batch_ext positions; P1.371 reran and validated the corrected chain. Full runtime remains unsupported.
- P1.372 source-audits and validates that the corrected layer-0 `attn_out` and `ffn_inp` callbacks refer to the same tensor and that the block-start branch preserves `cur`; next is capturing the post-join residual mixer and reshape before FFN normalization. This remains a fixed-prompt CPU trace, not full FFN/runtime support.
- P1.373 captures layer-0 residual-mixer scores/states/query/output, reshape and FFN RMSNorm output on the pinned T5500 CPU path. Shapes, finite values, query repetition and reshape preservation pass; independent mixer arithmetic, MoE routing and end-to-end performance remain unvalidated. P1.374 is the MoE router capture before expert matmuls.
- P1.374 validates layer-0 router logits, sigmoid, bias-adjusted top-eight selection and unbiased selected-weight gathers for the fixed positioned prompt; maximum sigmoid error is under `1e-6` and gathers are bitwise exact. P1.375 proceeds through selected-expert matmuls and SITU/down projection.
- P1.375 captures the layer-0 expert FFN: SiTU parity max error `9.54e-7`, route normalization error `2.98e-8`, and per-expert weighting plus ordered MoE aggregation are bitwise exact. The quantized expert matmuls still lack an independent oracle; P1.376 validates FFN convolution/residual output next.
- P1.376 validates layer-0 post-MoE causal convolution, source scale and residual `l_out` bitwise over the fixed positioned prompt. P1.377 validates the layer-1 mixer and normalized/weighted Q projection input: current-state RMSNorm max error `3.82e-6`, raw score dot error `5.73e-5`, softmax error `5.97e-8`, weighted mix exact, and Q input max error `9.54e-7`. P1.378 captures layer-1 K/V projections and validates zero-history four-tap convolution exactly for both paths. P1.379 validates the residual scale, K clipping (max error `1.91e-6`) and V RMSNorm bitwise. P1.380 validates layer-1 Q/R clipping (each max error `9.54e-7`), all 196,800 relative-bias table values exactly, and bitwise sink subtraction. P1.381 validates all 24,576 layer-1 fused-attention outputs against dense F64 (max error `1.91e-6`, tolerance `5e-4`) with 48/48 callbacks. P1.382 validates the 24,576 layer-1 gate sigmoid values (max error `5.96e-8`) and gated product bitwise; the quantized gate projection remains without an independent matrix oracle. P1.383 validates `blk.1.attn_output.weight` as Q6_K and all 18,432 projection outputs against dense F64 with maximum error `1.17e-7`; its input matches P1.382 bitwise. P1.384 validates the layer-1 four-tap post-projection convolution, residual and scale bitwise across 18,432 values. P1.385 validates the layer-1 residual bridge and `ffn_inp` bitwise across 18,432 values, with callback multiplicity 1/1. P1.386 validates layer-1 prior/current FFN mixer states, scores, probabilities, weighted mix and FFN RMSNorm/weight across positions 0–7; maximum reference errors are `1.82e-6`, `4.69e-6`, `2.25e-8`, `1.25e-6` and `3.09e-7`, respectively. P1.387 validates the layer-1 router input against P1.386, sigmoid (max error `4.52e-8`), top-eight IDs and unbiased selected-weight gathers; router matrix output still lacks an independent oracle. P1.388 is selected layer-1 expert FFN stages. Cache writeback, later layers, complete runtime and performance remain unvalidated.

## 2026-12-07 continuation

- P1.386 validates layer-1 prior/current FFN mixer states, scores, probabilities, weighted mix and FFN RMSNorm/weight across positions 0–7. Maximum errors are `1.82e-6`, `4.69e-6`, `2.25e-8`, `1.25e-6` and `3.09e-7`. Commit `03510a8` is pushed.
- P1.387 validates router input against P1.386, sigmoid (max error `4.52e-8`), top-eight IDs and unbiased selected-weight gathers. Commit `5c5568c` is pushed. Quantized router projection remains without an independent matrix oracle.
- P1.388 validates layer-1 selected expert stages, SiTU (`1.91e-6`), normalized route weights (`2.98e-8`), weighted outputs and ordered aggregation bitwise, with routes tied to P1.387. Gate/up/down projection outputs lack an independent oracle. P1.389 is the layer-1 FFN post-convolution/residual task. GPU1 remains idle; GPU0 is user occupied. This evidence is fixed-prompt CPU reference work, not a full runtime or performance baseline.
- P1.389 validates layer-1 FFN convolution, `1/sqrt(5)` scaling and residual `l_out` exactly for the fixed eight-position initial-state capture, linked to P1.388 and P1.385. P1.390 is the layer-1 output to layer-2 attention bridge. GPU1 remains idle; no performance result was produced.
- P1.390 validates the layer-1 to layer-2 bridge: archived P1.389 `l_out` links bitwise; mixer state norm max error is `1.91e-6`, score dot max error `9.92e-5`, softmax max error `2.98e-8`, weighted mix exact, and Q/K/V normalized weighted inputs exact. Fixed-prompt CPU capture only; Q/K/V projection arithmetic and later graph stages remain open. P1.391 audits and validates layer-2 Q/K/V quantized projections.
- P1.391 validates layer-2 Q6_K Q and Q5_K K projections against upstream and independent F64 references (max errors `1.01e-5`/`1.15e-5` upstream); Q8_0 V baseline-safe F32 and upstream quantized paths each match independent references below `3.35e-6`, with activation quantization accounting for their `0.0278` difference. Active Q/K/V payload hashes and the compressed capture are archived. P1.392 audits layer-2 Q clipping and K/V causal convolution. No generation or performance result.
- P1.392 ties layer-2 K/V projections to P1.391 bitwise; both initial-state causal four-tap F32 convolutions match exactly with zero history and bitwise projection suffixes. K clipping and V RMSNorm remain the next P1.393 transforms. Capture is fixed-prompt CPU only; no cache writeback, generation, GPU or performance result.

## 2026-12-07 P1.436–P1.438 update

- P1.436 composes the project IQ2_XXS gate/up, SiTU, IQ4_NL down and route aggregation operators for the fixed layer-4 capture. All 64 routes and final outputs pass the `1e-3` bound on SWARMONE and T5500; only SiTU differs slightly across hosts from `tanhf` rounding.
- P1.437 establishes a native one-worker CPU baseline for that branch. Median chain latency is 3.5171 s on SWARMONE and 2.7974 s on T5500; the gate/up stage dominates (3.161 s/2.410 s). This is eight captured positions through one layer, not generated tokens or full-model throughput. T5500 GPU0/GPU1 utilization stayed at zero.
- P1.438 adds runtime-dispatched SSSE3 IQ2_XXS×Q8_K gate/up with scalar fallback. All 64 layer-4 routes match scalar bitwise on both hosts; seven warmed interleaved pairs show 92.14%/88.09% gate/up gains and 82.38%/75.83% full-chain median reductions. See the P1.438 report and machine-readable evidence. This is a fixed CPU graph slice, not full-model inference.
- The next workstream is P0.19b's matched Qwen4 quality comparison, starting with a CPU-only protocol and paired runs. T5500 expanded GPU comparison remains blocked by P0.7's unresolved PSU/carrier/power evidence; RTX runtime remains blocked by P0.10.
## 2026-12-08 P0.19b CPU pilot update

- P0.19b.1 is complete: the MMLU-Pro 100-item set, exact source/model/runtime pins, strict scoring, and CPU-only protocol are recorded in `docs/research/2026-12-07-mmlu-pro-cpu-comparison-protocol.md` and its machine-readable manifest. The T5500 copy's dataset, selector script, and source Parquet hashes match; it has 100 unique IDs with 4–10 actual choices and valid gold indexes.
- P0.19b.2 is active. One pinned b12974 server successfully loaded Qwen4 base, Qwen4+Pi-Agent v2 (scale 1.0), and Inkling IQ3_S with CUDA hidden. The reproducible runner verifies model/dataset/server hashes and captures raw outputs plus paired statistics. Do not report pilot scores until all three 100-item arms finish and validate.
- CPU scoring is isolated to T5500 CPUs 0–5; GPU0's user server is untouched and GPU1 was idle after preflight. P0.7's 188 W sample still blocks expanded GPU comparison; P0.10 still blocks RTX runtime use.
- The initial 128-token run (PID 348633, `/tmp/p0-19b-cpu-run-20261208`) was stopped at 25/100 adapter-arm items after 12 responses ended at the cap with no final answer. Raw rows and telemetry are preserved as diagnostic-only evidence. Protocol v2 used a manifest-pinned 512-token cap but the follow-up still truncated one of nine answers; both partial runs are diagnostic only. Protocol v3 now pins 2048 tokens, and resume rejects changed or missing pins. See `docs/history/2026-12-08-p0-19b-token-cap-diagnostic.md` and commit `c049f3f` (pushed).
- **512-token diagnostic run (2026-12-08 02:14 UTC):** runner PID 366139 and server PID 367343; nine adapter-arm rows were preserved before stop. Eight answers were valid, seven correct; one response (ID 1657) hit 512 tokens with `finish_reason=length` and empty final text. This is excluded from model comparisons. See `docs/history/2026-12-08-p0-19b-512-token-diagnostic.md`.
- **2048-token diagnostic run (2026-12-08 03:03–04:20 UTC):** artifact hashes matched; 10 responses were saved, 9 valid and 8 correct. Question 8533 consumed the 2048-token cap without a final answer (`finish_reason=length`) after 1251.847 seconds. The run and process tree are stopped; all data is archived and excluded from scores. One short CPU0 capture overlap is recorded in its checkpoint. Protocol v4 now pins 4096 completion tokens, context 8192 and a one-question probe before the next full run; see `docs/history/2026-12-08-p0-19b-2048-cap-diagnostic.md`.

## 2026-12-08 P0.19b v4 cap probe and v5 revision

- The fresh v4 adapter-arm probe for MMLU-Pro item 8533 verified all pinned artifacts, ran CPU-only on CPUs 0–5 and exhausted 4096 completion tokens in hidden reasoning. It returned empty final content with `finish_reason=length` after 2423.463 seconds; it is diagnostic-only and no answer is scored. The full quality pilot has not started.
- During the request, llama-server averaged 598.46% of one core (99.74% of six cores) and peaked at 33,978,544 KiB RSS. Monitored CPU temperature peaked at 80°C (sensor high 80°C, critical 96°C). GPU0 remained at 0% utilization with its existing 14,855 MiB allocation; GPU1 remained at 0%/0 MiB. The runner/server exited.
- Protocol v5 now pins `reasoning_effort=off` for all three arms and rejects resume across the change. The runner adds an all-arm direct-output warm-up preflight; a fresh adapter question 8533 probe must then produce `finish_reason=stop` and a valid final letter. See the [v4 cap diagnostic](../history/2026-12-08-p0-19b-4096-cap-diagnostic.md) and [v5 protocol manifest](../history/evidence/2026-12-08-p0-19b-cpu-protocol-v5.json).

## 2026-12-08 P0.19b protocol v6 effort-mode correction

- V5's all-arm warm-up showed that `reasoning_effort=off` produces direct answers for both Qwen4 arms, but Inkling's advertised values omit `off`; the pinned server consequently removes that template variable and Inkling falls back to its default 0.9 effort. Inkling returned final content `2` plus 131 reasoning characters in 52 completion tokens. The preflight stopped before question 8533 or scored items.
- Protocol v6 maps each arm to its template-native zero effort (`off` for Qwen4 base and adapter, `none` for Inkling; Inkling's template maps `none` to 0.0). The preflight records any reasoning field but requires normal finish and final content. A new v6 preflight and adapter cap probe remain required before full scoring; no pilot score exists.
- Evidence is in `docs/history/2026-12-08-p0-19b-reasoning-mode-preflight-v5.md` and `docs/history/evidence/2026-12-08-p0-19b-cpu-protocol-v6.json`.

## 2026-12-13 P5.9 dashboard and P7.18 security scan

- P5.9 added `scripts/generate_runtime_dashboard.py`, which deterministically aggregates recorded calibration/search telemetry (54 measurements across 10 evidence artifacts) into `site/dashboard/index.html`: CPU/GPU backend split, prefill/decode throughput, wall latency, CPU use, observed devices, and per-row artifact provenance. It is a recorded-measurement view, not a live monitor; no mock metrics are presented as live. Live device/memory/table-hit-rate panels are out of scope. 8 tests pass; the marketing-site nav links the dashboard. Commit `0ccaee7a`.
- P7.18 recorded automated security/dependency scan evidence: bandit on the site generators/prototypes found 0 medium/high issues (17 benign `B101` asserts); pip-audit on the project manifests found no known vulnerabilities. Human security/privacy/legal review and penetration testing remain pending, so P7.18 stays open. Commit `ead8a80b`; evidence in `docs/history/2026-12-13-p7-18-security-scan.md`.
- Full `make cpu-regression` and `make docs-check` pass on `stable`. P8 (engineering quality/CI) is fully complete (P8.1–P8.13). Remaining open tasks across P0/P2/P3/P4/P5/P7 are hardware-gated (T5500 V100 power qualification P0.7, RTX runtime P0.10, Inkling/Qwen4 runtime, matched multi-metric measurement sets) or contract-frozen (v1 config schema); none are implementable offline.
