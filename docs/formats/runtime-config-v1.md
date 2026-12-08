# Runtime configuration v1

**Status:** configuration contract plus offline read/validate/dump and fixed-probe recommendation commands. `scripts/runtime_config_runner.py` can validate an Automatic recommendation and construct a launch plan; `--execute` performs fresh local runtime checks before applying it to the existing Qwen3 CLI. It does not increase model/backend support.

The [JSON Schema](runtime-config-v1.schema.json) exposes only controls represented by the existing Qwen3 `.asmbin` executable: global manual policy, model path and identity, backend/device selection, worker threads, context, output cap and sampling. Defaults, types, ranges, scope and manual ownership are attached to schema fields. Hardware, driver, model hash/shape and safety eligibility must be checked before execution with the capability preflight.

## Support boundary

The examples use the pinned Qwen3-0.6B Q8_0 `.asmbin` artifact because it is the currently validated model family. The CPU backend is the stable reference path. `cuda-sm80` denotes the normal CC8.0+ route; `cuda-volta` is experimental and the current model-level validation covers only the pinned Qwen3-0.6B Q8_0 route on V100. Neither option means Qwen4 or Inkling is supported. The capability filter must reject a backend/model/device combination without matching evidence. For example, the T5500 X5675 does not satisfy AVX2 requirements, and its V100 CC7.0 cannot run the CC8-only module.

The offline validator requires the selected UUID to be the only CUDA-visible device when a CUDA backend is selected. It checks the supplied fingerprint digests, local model-file SHA-256, supported architecture/quantization, backend evidence, device capabilities and explicitly supplied physical safety gates. It does not probe live hardware, verify that supplied snapshots are current, load a model, or apply settings. Relative model paths resolve from the validator's current working directory. Context and thread bounds are checked against supplied model metadata; JSON Schema's static maximum is not a promise of host memory capacity. The schema intentionally exposes no quantization, KV dtype, stream count, expert residency, table-cache, affinity, Automatic/Optimal/Custom mode, or DFlash2 controls because these are not stable supported runtime options.

## Legacy CLI migration

`scripts/migrate_runtime_config.py` maps the existing CLI spellings (`-m`, `-t`, `-c`, `-n`, `--temp`, `--topp`, `--seed`, `--think`) into v1, requiring the caller to provide a verified model SHA-256. It rejects unknown flags instead of dropping them. `scripts/runtime_config_cli.py dump` reads and normalizes a config; `validate` checks its syntax and supplied capability evidence and returns stable JSON with eligibility and rejection reasons. `recommend` replays matching saved calibration captures and emits a suggested profile/config without applying it. `optimal` filters eligible profiles by explicit constraints and returns the balanced Pareto choice. `custom` accepts speed, intelligence/quality, concurrency and latency weights, and fails closed when any positively weighted objective lacks compatible measurements. CPU captures with non-null affinity are excluded because v1 cannot represent affinity. `scripts/runtime_config_runner.py` accepts a selected recommendation plus the same calibration inputs, hardware/model fingerprints, physical-gate evidence, model file and matching runtime binary. It recomputes the profile and validates hashes before constructing argv; default behavior is plan-only. `--execute` rechecks the live CPU or GPU (UUID, driver, idle state and expected configured power limit), holds the shared GPU lock for GPU execution, sets `CUDA_VISIBLE_DEVICES` to the selected UUID (or empty for CPU), and launches without a shell. Short Qwen3 CPU and Volta profile applications have completed on T5500 through this runner; see the [P5.3b/c target report](../history/2026-12-08-p5-3b-runtime-application.md). Full live Automatic mode remains open. The runner supports only already validated model/backend combinations.

Example plan (supply the exact calibration file(s) passed to `recommend`):

```sh
python3 scripts/runtime_config_runner.py \
  --recommendation recommendation.json --calibration calibration.json \
  --hardware hardware.json --model-fingerprint model.json \
  --runtime-binary ./build/asm-llm-safe --prompt 'What is 2 + 2?'
```

Append `--execute` to apply after live preflight. For GPU profiles also supply `--gpu-lock PATH` and `--expected-power-limit-watts W`; the runner never changes the power limit. The [CPU example](../history/evidence/2026-12-08-p5-1-runtime-config-cpu.json) and [Volta example](../history/evidence/2026-12-08-p5-1-runtime-config-volta.json) are pinned Qwen3 configuration shapes. The Volta example is historical evidence, not a current availability grant. Migration/schema behavior and offline CLI behavior are covered by [migration tests](../../scripts/test_runtime_config.py) and [CLI tests](../../scripts/test_runtime_config_cli.py). Run both with `make test-runtime-config`.
