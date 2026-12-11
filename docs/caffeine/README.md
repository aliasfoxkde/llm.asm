# Caffeine — cooperative inference runtime

**Working name:** Caffeine  
**Home during planning:** aliasfoxkde/llm.asm  
**Branch:** planning/caffeine-runtime-poc-2026-12  
**Status:** Planning and review only. No Caffeine runtime implementation is claimed.  
**Created from:** stable, 2026-12-11

Caffeine is the proposed next-generation low-level inference runtime: a correctness-first engine designed to maximize useful, committed work from one logical generation stream by coordinating CPU workers, GPU execution, recurrent-depth models, and speculative verification.

The first proof of concept should use Basalt as a high-level experimental vehicle where its extension points permit it. The resulting measurements and validated contracts should then inform a standalone low-level Caffeine implementation. Basalt is an experiment/reference backend, not a runtime dependency or a promise that its internals can support every proposed feature.

## Start here

1. [Architecture and design boundaries](ARCHITECTURE.md)
2. [Basalt proof-of-concept and benchmark plan](POC_AND_BENCHMARK_PLAN.md)
3. [Agent handoff and review instructions](AGENT_HANDOFF.md)

## Core thesis

The primary product mode is **one logical response, many cooperating compute workers**. The output remains one ordered token stream owned by one authoritative target model state. Work can be parallelized inside a target step, across speculative candidates, and across independent sessions, but those are different forms of parallelism and must not be conflated.

Caffeine should optimize useful task completion, not raw token counts in isolation. Its primary performance measure is exact, committed target tokens per second, with task quality, total wall-clock time, memory, power, and tail latency reported alongside it.

## Proposed priorities

1. Reproduce and instrument a fixed Basalt baseline.
2. Prove whether a Qwen4 recurrent-depth/loop adapter can replace enough external reasoning tokens to improve end-to-end task time without reducing quality.
3. Add narrow request-level adapter selection and adapter-aligned speculation only after the looped target works independently.
4. Extract stable execution, state, scheduling, and verification contracts.
5. Implement the first low-level Caffeine vertical slice on the primary Blackwell workstation.
6. Add cooperative scheduling and multi-session serving as distinct modes, with a serial correctness reference.

## Explicit non-goals for the first MVP

- Rewriting Basalt or forking it as the permanent Caffeine foundation.
- Implementing every model architecture or accelerator.
- Making the T5500/V100 or AMD V620 a release gate.
- Requiring a second Blackwell GPU.
- Starting with bare-metal/no-OS execution as a prerequisite for a useful Linux runtime.
- Treating reasoning effort and recurrent loop depth as interchangeable.
- Assuming KV, attention, recurrent state, or drafter state can be shared merely because they belong to one request.
- Claiming additive or multiplicative speedups without end-to-end measurement.

## Integration note

This planning branch was created from the current stable branch while other work may still be in flight. Before implementation begins, refresh/rebase this branch onto the latest stable after those changes are merged. Review the existing planning and research branches as source material; do not wholesale-merge large divergent branches or duplicate their documentation without reconciliation.

Caffeine is a working project name. Keep the existing repository identity, upstream relationship, licensing, and history intact during this planning phase. Decide on a separate repository and formal rename only after the architecture and extraction boundary are approved.
