# Caffeine PoC and benchmark plan

**Status:** Proposed experiments. No result is claimed reproduced by this branch.  
**Primary experimental vehicle:** Basalt.  
**Initial target:** Qwen4-35B-A3B with one specific loop adapter/configuration.  
**Goal:** determine whether recurrent-depth execution can improve task completion time and quality before implementing it in a new low-level runtime.

## 1. Why a loop PoC is worth doing

A looped target can spend more compute per emitted token while emitting fewer external reasoning tokens. The relevant comparison is total time to a successful answer, not raw decode speed in isolation.

The controlled Qwen4 v2.2 scorecard reports mean H100 throughput of 2,164.5 tok/s for stock XHigh and 1,209.5 tok/s for T=3. That is **44.1% lower throughput**, which corresponds to **1.79× time per generated token** (about 78.9% more time per token), not 1.44×. Source: [controlled scorecard](https://github.com/jasontitus/loopedqwen/blob/main/docs/SCORECARD_QWEN4_35B.md).

Using that measured throughput ratio as a simplified decode-only model:

    looped token cost = 2,164.5 / 1,209.5 ≈ 1.789 × stock token cost
    if looped run emits one third as many generated tokens:
    time ratio = 1.789 × (1 / 3) ≈ 0.596
    theoretical decode-time improvement ≈ 1 / 0.596 ≈ 1.68×

That is still a plausible win. If the reduction is instead 48.9% (a token-count ratio of 0.511), the simplified ratio is 1.789 × 0.511 ≈ 0.914, or about 8.6% less decode time. That is consistent in scale with the author's roughly 9% wall-clock improvement reported for structured planning, but it is not a replacement for measuring end-to-end time.

These calculations exclude prefill, prompt length, controller/wrapper work, model-loading cost, changes in answer tokens, verification, retries, and quality differences. They assume comparable tokens and matched workloads. Do not conflate a reduction in thinking tokens with the same reduction in total generated tokens.

The 3:1 token ratio is a workload hypothesis, not an established general result. The controlled evaluation found roughly 46%–49% fewer thinking tokens on structured planning and bug repair, but little or no average-token reduction on open-ended math and competition coding, where T=3 was materially slower. The first experiment must establish the actual ratio and wall-clock result for the user's selected Qwen4 profile and task mix. See the [retest report](https://blog.tiltastech.com/projects/looped-qwen4-controlled-reanalysis/).

Keep these measurements separate:

- thinking/reasoning tokens;
- visible answer tokens;
- total generated tokens;
- prefill tokens and time;
- total end-to-end task time.

## 2. Phase 0 — freeze the reference environment

Before modifying Basalt, record:

- Basalt version, exact binary hash, build flags, and source commit if available;
- GPU model, driver, runtime, power limit, clocks, thermals, and free VRAM;
- OS/kernel and CPU configuration;
- target checkpoint and all model-file hashes;
- loop adapter/checkpoint hash, wrapper/plugin commit, and pass-count convention;
- quantization and any Engram/PLE sidecar identity;
- tokenizer and chat-template hashes;
- reasoning-effort, sampling, context, and output-limit configuration;
- prompt/task set revision and evaluation harness commit.

Capture at least three interleaved repetitions per configuration after warmup. Report median, spread, and p95 where sample size supports it. Avoid comparing measurements from different thermal or power states.

The user's existing Basalt 0.7.3 results are useful historical context, but the PoC must produce a fresh baseline on the exact Qwen4 and adapter configuration being evaluated.

## 3. Phase 1 — Basalt capability and extension audit

Do not start by patching the scheduler or kernels.

Audit the selected Basalt build/source for:

1. Qwen4 model execution and architecture-specific state.
2. LoRA/adapter loading and whether ordered adapter composition is supported.
3. The exact extension seam for custom loop wrappers or repeated middle blocks.
4. Per-pass Gated DeltaNet / attention / convolution / mixer / carry state behavior required by the chosen loop adapter.
5. Drafter modes and whether the effective target can be used as the verifier.
6. KV cache ownership, branch/snapshot/rollback support, and prefix-cache key semantics.
7. Scheduler knobs, one-request vs multi-request behavior, continuous batching, GPU stream use, and exposed telemetry.
8. License and redistribution requirements before copying or patching source.

Classify each item as native, plugin-supported, patch-required, unavailable, or not applicable. Record the exact file/function/API where possible. If Basalt cannot express the trained loop model's state semantics without invasive changes, stop and evaluate a small external reference wrapper or the loop adapter's existing supported runtime instead of forcing the design.

## 4. Phase 2 — minimal fixed-depth loop experiment

Keep the first experiment narrow:

- one exact base checkpoint;
- one exact loop adapter;
- one documented loop depth (prefer an actually trained T=2 or T=3 artifact);
- one quantization/runtime build;
- one target-only verifier/reference;
- no domain LoRA router;
- no candidate tree or experimental multi-drafter portfolio;
- no scheduler rewrite.

Compare at least:

| Profile | External reasoning | Internal loop |
|---|---|---|
| A | native/off | T=0 / stock |
| B | selected lower effort | T=0 / stock |
| C | selected high/XHigh effort | T=0 / stock |
| D | native/off or matched minimal external effort | fixed trained T=2 or T=3 |
| E | matched hybrid, only if useful | fixed trained T=2 or T=3 plus explicitly selected external effort |

Keep external reasoning and loop depth as separate experimental axes. Do not claim that T=3 is semantically equivalent to XHigh. Use the exact same prompt, model revision, task evaluator, output budget, and sampling regime wherever the model wrapper allows a fair comparison.

The first decision is whether the looped target is correct and useful at all—not whether it can already beat a fully optimized runtime.

## 5. Phase 3 — task and quality matrix

Use distinct workload families because loop depth may help some task shapes and hurt others:

- structured planning and multi-step decomposition;
- code editing and bug repair with executable tests;
- tool selection/call construction and structured JSON;
- math/reasoning with independently checkable answers;
- open-ended coding and long-form reasoning;
- short conversational responses as a latency control.

For each task record:

- task ID, category, prompt hash, context length, and evaluator;
- target/adapter/loop profile and sampling seed/config;
- pass/fail or graded quality score;
- executable test results, tool-call validity, or exact-answer match where applicable;
- thinking tokens, answer tokens, total generated tokens;
- TTFT, prefill time, decode time, inter-token latency, and total wall time;
- peak VRAM, host RAM, GPU utilization, power, and thermal state;
- retries, timeouts, truncation, and failure reason.

Prefer deterministic, machine-checkable evaluators. For subjective tasks, blind the evaluator to the profile and use a predeclared rubric. Use held-out prompts and avoid training/evaluation leakage.

A loop profile is eligible only when it meets the predeclared quality floor. A faster but materially weaker answer is not a throughput win.

## 6. Phase 4 — calculate the actual break-even point

For a given matched workload, define:

- N0 = total generated tokens from the stock/external-reasoning run;
- NL = total generated tokens from the looped run;
- t0 = average stock time per generated token under that run;
- tL = average looped time per generated token under that run;
- F0 and FL = fixed costs such as prefill, setup, and evaluation-independent wrapper overhead.

Then:

    stock time = F0 + N0 × t0
    loop time  = FL + NL × tL

The loop is faster when:

    FL + NL × tL < F0 + N0 × t0

Report the observed end-to-end wall-clock result as the decision metric. Use the simplified token-cost model only to explain where the gain or loss comes from. Do not combine numbers from different GPUs, model revisions, or task sets into one calculated speedup.

At minimum, sweep loop depth only over trained and supported configurations. Record whether T means total passes or additional repeats. Do not extrapolate to untrained T=4/T=5 configurations.

## 7. Phase 5 — adapter routing and aligned speculation

Only after the fixed loop profile passes the task-quality gate:

1. Establish a general target-only and general looped baseline.
2. Add one domain adapter at a time (for example coding, math, tool-use) only when a compatible trained adapter exists.
3. Hold each adapter fixed for the full request.
4. Collect target traces after the complete adapter + loop + quantization composition.
5. Train or validate the drafter against that effective target.
6. Measure acceptance by position, context, task, adapter, loop depth, and sampling regime.
7. Compare one universal aligned drafter with any specialist drafter only when the specialist has adequate training/validation volume.
8. Sweep supported draft lengths and report committed target tokens per second including all proposal/verification overhead.

A generic drafter's acceptance on the base model is not evidence of acceptance on the adapted loop target. Do not combine a loop adapter, several domain LoRAs, a dynamic router, and DFlash2 in the first experimental change.

**Important adapter-composition risk:** the public Qwen4 v2.2 loop scorecard used no ordinary in-layer LoRAs (lora_rank=0 and coda_lora_rank=0). The author's retest reports that jointly trained layer LoRAs had previously provided a shortcut that suppressed the loop gates; removing them opened the gates substantially. This does not prove that every separately trained inference-time domain LoRA is incompatible, but it means compatibility cannot be assumed. Test the loop adapter alone first, then each domain adapter in isolation and in the exact intended composition. Record loop-gate activation/bridge behavior where exposed, task quality, token counts, and latency.

## 8. Phase 6 — route policy / OpenCodifier

Treat OpenCodifier as an optional request-level prior, not a per-token reasoning controller.

First compare:
- one fixed general profile;
- simple deterministic task rules;
- OpenCodifier classification with confidence and abstention;
- routed profiles with a general fallback.

Only keep routing when it beats the general profile on held-out task completion time and quality. A classifier that routes correctly but adds latency, causes incorrect adapter choices, or harms quality is not useful.

Record confusion matrix, abstention rate, route-level quality, per-route wall time, and total system wall time including classification and adapter-load costs.

## 9. Phase 7 — extract the Caffeine runtime contracts

After the Basalt PoC is reproducible, produce an extraction report—not a blind code transplant.

Extract and version:

- effective target identity/manifest;
- model architecture and recurrent state contract;
- loop-pass semantics and exact wrapper behavior;
- state ownership, prefix compatibility, snapshot/rollback/commit;
- TargetExecutor and verifier interface;
- drafter interface and target-alignment metadata;
- work-graph tasks/dependencies and scheduler policy;
- request profile and route decision schema;
- benchmark trace and telemetry schema.

Then map each contract to the current low-level llm.asm source tree. Separate model-specific code from general runtime mechanisms. Keep the Basalt experiment patch in its own history; Caffeine should not acquire an unreviewed copy of its source or scheduler.

## 10. Hardware matrix and acceptance target

| Hardware | Role | Acceptance status |
|---|---|---|
| RTX 5060 Ti 16 GB Blackwell | Primary local development/performance target | Required for MVP |
| Radeon PRO V620 32 GB | Separate AMD/backend feasibility and capacity experiment | Optional; not a gate |
| Dell T5500, 2× V100 16 GB | Burst compute / older CUDA architecture experiment | Optional; not a gate |
| Future second Blackwell GPU | Stable-vs-experimental isolation or a measured multi-GPU experiment | Not required |

VRAM is not automatically pooled across GPUs. Report per-device memory and transfers. Do not compare raw tok/s across these GPUs as if the hardware were equivalent.

## 11. Minimum benchmark output schema

Every run should emit a machine-readable record including:

    run_id
    timestamp
    source_commit
    runtime_version_and_hash
    model_hash
    adapter_hashes_and_order
    loop_adapter_hash
    loop_pass_convention
    drafter_hash_and_method
    tokenizer_and_template_hash
    quantization
    gpu_model_and_driver
    context_tokens
    prompt_tokens
    thinking_tokens
    answer_tokens
    total_generated_tokens
    reasoning_effort
    loop_depth
    task_category_and_id
    sampling_config_and_seed
    session_concurrency
    cooperative_worker_count
    gpu_stream_count
    draft_length
    accepted_tokens_by_position
    committed_target_tokens
    prefill_ms
    ttft_ms
    draft_ms
    verify_ms
    sync_and_rollback_ms
    decode_ms
    end_to_end_ms
    p50_and_p95_inter_token_latency
    peak_vram_mb
    host_ram_mb
    power_and_thermal_state
    quality_result
    correctness_result

Keep session concurrency, cooperative workers, GPU streams, and speculative branch width as separate dimensions.

## 12. MVP exit criteria

The Basalt PoC is ready to inform low-level Caffeine implementation when:

- the exact loop adapter and wrapper are reproducibly loaded;
- the state semantics match the adapter's trained architecture;
- target-only and looped runs share a controlled model/tokenizer/evaluator setup;
- quality is non-inferior on the agreed workload set, or any trade-off is explicit and acceptable;
- end-to-end time, token counts, and resource use are measured;
- at least one repeatable workload shows a meaningful gain or a clearly bounded trade-off;
- the experiment patch, manifests, scripts, and results can be independently reproduced;
- the extraction report identifies what belongs in general runtime contracts versus model-specific support.

A negative or mixed result is still useful. It may show that looped depth belongs only in a task-specific profile rather than the default path.
