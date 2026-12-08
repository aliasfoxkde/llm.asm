# P5.5 — Custom objective preference capture

**Status:** complete for collecting validated objective preferences and mapping speed-only selection onto recorded speed data. Weighted scoring for intelligence/quality, concurrency or latency remains intentionally unavailable until those dimensions are measured.

## Behavior

`runtime_config_cli.py custom` accepts normalized weights for speed, intelligence/quality, concurrency and latency. Values must be finite, in `[0, 1]`, and sum to one; small floating-point sum error is normalized. It applies the same provenance, determinism, parity, capability, physical-gate and optional profile constraints as Optimal.

The fixed calibration data measures prefill and decode throughput. It has token identity parity as a binary gate, but no scalar intelligence/quality score, concurrency measurements, request latency, or time-to-first-token data. A nonzero weight on any unsupported dimension returns `needs_measurements` and no selected profile. Speed-only weighting selects the balanced geometric-mean profile. Preferences are not converted into a quantization choice.

## T5500 offline replay

Using the pinned Qwen3 config and exact recorded T5500 calibration/binary identities, with caller-supplied GPU1 visibility and bounded gate:

| Weights | Result | Selected profile |
|---|---|---|
| speed 1.0; other weights 0 | `selected` | Volta GPU1, 1 thread; historical 567.68 prefill / 484.88 decode tok/s medians |
| speed 0.5, intelligence/quality 0.2, concurrency 0.2, latency 0.1 | `needs_measurements`; command exit 2 | none; missing intelligence/quality score, concurrency, and request-latency measurements |

These are offline replays of prior calibration data, not fresh inference or GPU benchmarks. Outputs: [speed-only](evidence/2026-12-08-p5-5-custom-preferences/custom-speed-only.json) and [mixed weights blocked on measurements](evidence/2026-12-08-p5-5-custom-preferences/custom-mixed-needs-measurements.json).

## Validation

- `make test-runtime-config`: 8 migration/config, 26 CLI and 5 runner tests passed.
- Tests cover valid/invalid vectors, normalization, speed-only selection, unsupported weighted dimensions, deterministic profile selection, CLI flags and JSON Schema.
- `ruff check`, `mypy --follow-imports=silent scripts/runtime_config_cli.py`, Python compilation, schema validation, `make docs-check`, and `git diff --check` passed.

## Remaining boundary

This task captures preferences and selects only when the entire nonzero objective vector has compatible measured data. Multi-objective scoring requires separate quality/intelligence, concurrency and latency protocols and datasets; P5.6–P5.10 remain open.
