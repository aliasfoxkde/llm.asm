# P5.7a — workload profile evidence audit

**Status:** complete for the current corpus audit. P5.7 remains open because evidence is not yet workload-matched across the requested profile classes.

| Requested profile | Existing evidence | Why it cannot yet define a portable profile |
|---|---|---|
| General chat | P4.4 Qwen3 fixed probe: 22 prompt tokens, context 256, 8 output tokens, repeated CPU/Volta measurements. | Deterministic baseline probe only; prompt and response are too small to represent general chat trade-offs. |
| Interactive coding | P0.19g Qwen4 plus Pi-Agent required-function-call request; one 200-token prompt/54-token response on upstream llama.cpp CPU. | Single sample, upstream-only, adapter/template-specific and not the Qwen3 runtime-config route. |
| Batch | No matched concurrent-session or aggregate-throughput capture in the current runtime-config data. | Requires concurrency sweeps, aggregate/per-session throughput and tail-latency data. |
| Long context | P0.19f.4 repeated Qwen4 upstream 512-prompt/128-generation GPU1 benchmark. | 512 prompt tokens is a moderate fixed probe, not a context-length sweep; no llm.asm Qwen4 path, context memory curve, or long-context quality result. |
| Reasoning/research | P0.19b constrained-choice quality pilot includes Qwen4, Qwen4+Pi-Agent and Inkling responses. | Task-level quality pilot is not a throughput/latency benchmark with matched prompts and output lengths. |

The P4.4/Qwen3 capture remains useful as a reproducible fixed-probe calibration, not a general-chat workload profile. Upstream Qwen4 and Inkling measurements remain separate reference evidence and cannot be translated into Qwen3 runtime-config settings. No arbitrary workload labels or performance values are assigned by this audit.

## Required profile benchmark inputs

Before P5.7 can select profiles, collect per supported model/backend: pinned prompt sets per class; matched context/output budgets; repeatable runs; request/aggregate throughput, TTFT and tail latency; memory and power/thermal state; quality or task-success criteria; model, adapter, template and runtime hashes; and explicit trade-offs. Batch profiles also require concurrency and queueing measurements. Long-context profiles require at least two context lengths and memory/quality checks. Coding profiles need the intended adapter/tool protocol. Reasoning/research needs task-success scoring alongside cost and latency.

## Next acceptance boundary

P5.7a records the evidence gaps; P5.7b remains open until those measurements exist. The existing Qwen3 fixed probe and upstream Qwen4/Inkling baselines are linked from the P0 checklist and benchmark protocol. No new model inference or GPU work occurred in this audit.
