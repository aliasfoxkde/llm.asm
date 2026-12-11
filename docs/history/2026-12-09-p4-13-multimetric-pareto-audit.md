# P4.13 — Multi-metric Pareto frontier audit

**Captured:** 2026-12-09 UTC
**Repository:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
**Status:** generic frontier/comparison implementation and synthetic tests complete; phase task remains open pending real complete measurements.

## Existing coverage

The existing `runtime_config_cli.py optimal` selector builds a two-axis Pareto frontier from median prompt and decode throughput. Token equality is an eligibility gate, not a numeric quality measure. It does not include aggregate/per-session concurrency, TTFT, p95 latency, RAM/VRAM, transfer cost or reliability as measured axes. P5.5 also correctly declines weights for unmeasured custom objectives.

## Added capability

Added `scripts/pareto_profiles.py` and a candidate-set format for nine explicit axes: numeric quality, aggregate throughput, per-session throughput, TTFT, p95 latency, RAM, VRAM, transfer time and reliability. It removes dominated complete candidates, excludes and explains incomplete candidates without filling missing values, and emits comparisons against the selection. It returns the frontier without a selected profile unless the caller supplies nonnegative objective weights that sum to one. Weighted results show normalized per-axis values and contributions; scores are explicitly candidate-set dependent.

The deterministic fixture demonstrates a quality/throughput tradeoff, a dominated candidate, weighted selection and comparison output. The fixture values are synthetic and cannot be interpreted as benchmark results.

## Validation

- Six Pareto tests passed: all nine metric directions, dominance, missing coverage, explicit weighted selection, invalid ranges/weights and CLI output.
- Ruff, formatting, focused mypy, JSON schema parsing and `git diff --check` passed.
- Synthetic inputs/output: [candidate set, weights and comparison](evidence/2026-12-09-p4-13-pareto/).

## Remaining acceptance evidence

No repository candidate currently has all nine metrics from a matched model, workload and hardware protocol. In particular, available Qwen3 and Qwen4 evidence lacks numeric quality under a defined quality suite, complete concurrency/TTFT/p95 data, transfer accounting and reliability across a defined failure protocol. Therefore P4.13 remains open; no production profile is selected by this generic comparator. The existing two-throughput selector remains the supported measured selector for its narrower evidence set.
