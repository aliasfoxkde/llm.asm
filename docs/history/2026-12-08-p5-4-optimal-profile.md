# P5.4 — constrained balanced Pareto profile selection

**Status:** complete for the offline selector over the recorded Qwen3-0.6B Q8_0 T5500 calibration workload. Parent P5 remains open. No inference or GPU workload ran for this task.

## Behavior

The new `runtime_config_cli.py optimal` command reuses the strict P5.3a candidate replay: exact model/hardware/runtime identity, fixed workload, repeated-run medians, stable generated token IDs, CPU/accelerator parity, capability validation and supplied physical-gate checks. Optional `--max-threads` and repeatable `--allowed-backend` constraints filter the eligible set. It removes dominated profiles using median prefill and decode throughput, collapses duplicate metric points deterministically, then picks the geometric-mean winner on the remaining frontier with stable ties. Output is versioned JSON and remains `application: not_applied`.

The selector does not infer a model-quality score; quality parity is a pass/fail eligibility gate. It does not probe live state, apply configuration, or claim a global optimum beyond the captured prompt/context/output workload.

## T5500 recorded-capture replay

The replay ran offline on T5500 using the exact recorded Qwen3 model and SAFE_CPU/Volta binaries. It combined the [P4.4 calibration](evidence/2026-12-08-p4-4-first-run-calibration-t5500/final/calibration.json), [P4.5a finalist CPU captures](evidence/2026-12-08-p4-5a-t5500-cpu/finalists/calibration.json), and [P4.5a affinity capture](evidence/2026-12-08-p4-5a-t5500-cpu/affinity/calibration.json), with the recorded [config](evidence/2026-12-08-p5-3a-t5500-recommendation/replay-config.json), [hardware fingerprint](evidence/2026-12-08-p2-13h-t5500-current-source/hardware-fingerprint-current-source.json), [model fingerprint](evidence/2026-12-08-p5-2-model-fingerprint-qwen3.json), and [bounded-GPU1 gate declaration](evidence/2026-12-08-p2-13h-t5500-current-source/physical-gates.json). The merged calibration digest matched the P5.3a recommendation (`16c868399f0a245149e093023dbff92fcb7efd4c72037d7b1bb18dc77bf9c1ab`).

| Constraints | Selected profile | Historical medians | Balanced score |
|---|---|---:|---:|
| GPU1 UUID visible; bounded gate declared | Volta GPU1, 1 thread | 567.68 prefill / 484.88 decode tok/s | 524.6491 |
| `--max-threads 6 --allowed-backend cpu` | CPU, 5 threads | 3.87 prefill / 2.96 decode tok/s | 3.3846 |

These are replayed calibration medians, not new measurements. The CPU constrained result rejects affinity-bound CPU captures because runtime-config v1 cannot represent affinity. Raw machine-readable outputs are [GPU-enabled](evidence/2026-12-08-p5-4-optimal-profile/optimal-gpu.json) and [CPU-constrained](evidence/2026-12-08-p5-4-optimal-profile/optimal-cpu.json). GPU inputs were caller-supplied offline declarations; this task did not load a model onto either GPU.

## Validation

- `python3 scripts/test_runtime_config_cli.py`: 22 tests pass, including deterministic replay, Pareto/non-duplicate frontier, constrained/no-match cases, fail-closed invalid constraints and CLI output schema validation.
- `make test-runtime-config`: migration/config, CLI and runner suites pass.
- `make docs-check`, `python3 -m py_compile scripts/runtime_config_cli.py scripts/test_runtime_config_cli.py`, `ruff check` on both files, `mypy --follow-imports=silent scripts/runtime_config_cli.py`, JSON schema validation, and `git diff --check` pass.

## Remaining boundary

P5.4 does not complete P5.3 live Automatic mode or the Custom/Expert/workload-profile/import/dashboard tasks. The selector is Qwen3-only and offline. Inkling and Qwen4 support remain outside the runtime-config runner.
