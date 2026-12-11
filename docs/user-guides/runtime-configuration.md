# Runtime configuration guide

This guide covers the current CLI configuration workflows and their limits. The versioned contract is [runtime configuration v1](../formats/runtime-config-v1.md); current feature status is in the [support matrix](../FEATURES.md). These tools operate only on model/backend combinations that have matching validation evidence.

## What is supported today

The tested configuration path is Qwen3-0.6B Q8_0 on the baseline-safe X5675 CPU runtime and the experimental, UUID-pinned V100 Volta runtime. Short CPU and GPU1 inference runs and output/logit parity are recorded in [P2.13h](../history/2026-12-08-p2-13h-t5500-current-source-baseline.md) and [P5.3b/c](../history/2026-12-08-p5-3b-runtime-application.md). Recent Qwen3 workload probes are in [P5.7b](../history/2026-12-08-p5-7b-qwen3-workload-microprofiles.md); they do not expand model support.

| Target | Current configuration status |
|---|---|
| T5500 X5675 CPU | Qwen3-0.6B Q8_0 through the SAFE_CPU build is validated for bounded inference. The X5675 is SSE4.2-era; do not choose AVX2 builds. |
| T5500 V100 GPU1 | Experimental Qwen3-0.6B Q8_0 Volta route. Use the exact GPU UUID, single-device CUDA visibility and shared host GPU lock. P0.7 physical qualification remains open; no stress or dual-GPU claim follows. |
| Fedora RTX 5060 Ti | Runtime path is not currently validated; P0.10/P2 gates remain open. Do not select it from a profile merely because the device is detected. |
| Qwen4-35B-A3B and Inkling | No complete `llm.asm` model runtime. Upstream `llama.cpp` smoke results do not make either model selectable in these configuration commands. |

The backend names `cuda-sm80` and `cuda-volta` describe runtime paths, not automatic compatibility with every GPU of that generation. Fingerprints, binary hashes, model identity, CUDA visibility, named safety gates and per-candidate evidence must all pass.

## Check and view a config

`dump` normalizes a configuration. `validate` checks its schema, hardware/model fingerprints, model artifact hash and supplied capability/safety evidence. Both are read-only:

```sh
python3 scripts/runtime_config_cli.py dump --config runtime-config.json

python3 scripts/runtime_config_cli.py validate \
  --config runtime-config.json \
  --hardware hardware-fingerprint.json \
  --model-fingerprint model-fingerprint.json \
  --physical-gates physical-gates.json
```

The physical-gates file is a JSON object of named boolean attestations, for example `{"p0_7_gpu1_bounded": true}`. This is supplied evidence, not a live measurement. Refresh fingerprints and confirm gate conditions before an operational run. A passing offline validation does not probe a device or load the model.

The config exposes only current controls: backend and optional device UUID, worker threads, context limit, output-token cap, and existing sampling fields (temperature, top-p, seed and thinking mode where supported). CPU affinity, ISA/build selection, quantization choice, GPU batch/streams, KV format, expert placement, table caches and DFlash2 are not configurable here because those controls do not have validated config/runtime support.

## Automatic mode

`recommend` replays saved calibration captures that match the same model, hardware, workload and runtime artifacts. It recomputes candidate medians and eligibility, reports rejected candidates and returns a `suggested_config`. It does not inspect live hardware or change a config file.

```sh
python3 scripts/runtime_config_cli.py recommend \
  --config runtime-config.json \
  --hardware hardware-fingerprint.json \
  --model-fingerprint model-fingerprint.json \
  --calibration calibration.json \
  --cpu-binary build/asm-llm-safe \
  --gpu-binary build/asm-llm-gpu-volta \
  --physical-gates physical-gates.json \
  --visible-gpu-uuid GPU-027a17b6-6c89-5218-6011-b90f4980362d
```

Repeat `--calibration` for compatible captures. Do not combine captures with different model/hardware identities, prompt tokens, context or output limits. Automatic recommendation is only as broad as its calibration data; current profiles are fixed-probe Qwen3 evidence.

To launch through the Qwen3 runtime, pass the recommendation and its exact calibration inputs to `scripts/runtime_config_runner.py`. By default it prints a launch plan and does not start inference. Add `--execute` to repeat live preflight checks and launch one request. GPU execution checks UUID, driver, idle state and configured power limit, takes the shared exclusive GPU lock, exposes only the selected UUID to CUDA and starts the runtime without a shell. The runner does not persist configuration changes. It only supports the already validated Qwen3 runtime paths.

For a single bounded calibrate/recommend/apply flow, use `scripts/automatic_runtime.py`. It requires a new output directory and a config whose model hash/path match the supplied model; context and output limits come from the workflow arguments. It runs live preflight during GPU calibration and again before applying the selected profile. The command executes the selected request by default; use `--plan-only` to stop after recommendation and print a launch plan. It only covers runtime routes already validated by this project.

```sh
python3 scripts/automatic_runtime.py \
  --config runtime-config.json \
  --hardware hardware-fingerprint.json \
  --model-fingerprint model-fingerprint.json \
  --model-file models/qwen3-0.6b-q8_0.asmbin \
  --cpu-binary build/asm-llm-safe \
  --gpu-binary build/asm-llm-gpu-volta \
  --gpu-backend cuda-volta \
  --gpu-uuid GPU-027a17b6-6c89-5218-6011-b90f4980362d \
  --gpu-lock /home/mkinney/LLM/.gpu.lock \
  --physical-gates physical-gates.json \
  --prompt-ids '1,2,3,4' \
  --prompt 'What is two plus two?' \
  --output runs/automatic-001
```

The token IDs above are placeholders; use fixed IDs from the workload tokenizer. The output directory must not already exist. It contains calibration logs/results, the recommendation, each stage's structured record, and final status. A nonzero runtime exit is recorded as `runtime_failed` with `application: applied` because the inference process did run.

```sh
python3 scripts/runtime_config_runner.py \
  --recommendation recommendation.json \
  --calibration calibration.json \
  --hardware hardware-fingerprint.json \
  --model-fingerprint model-fingerprint.json \
  --runtime-binary build/asm-llm-safe \
  --prompt 'What is two plus two?'
```

The example is plan-only. For a validated GPU profile, use the correct Volta runtime binary and supply the shared lock and expected configured power limit; run only when the named physical gate allows it. Never raise the power limit through this tool.

## Optimal mode

`optimal` uses the same eligible measurements, filters by optional thread/backend constraints, removes dominated prefill/decode candidates, then chooses the balanced geometric-mean profile from the remaining Pareto set. It does not benchmark, predict other workloads, or apply settings.

```sh
python3 scripts/runtime_config_cli.py optimal \
  --config runtime-config.json --hardware hardware-fingerprint.json \
  --model-fingerprint model-fingerprint.json \
  --calibration calibration.json --cpu-binary build/asm-llm-safe \
  --max-threads 6 --allowed-backend cpu
```

## Custom preferences

`custom` records four finite weights (speed, intelligence/quality, concurrency and latency) that sum to one. It selects a profile only when each positively weighted metric has compatible measurements. Current calibration captures include throughput and output parity; parity is an eligibility check, not an intelligence score. Quality, concurrency and latency weights therefore return `needs_measurements` rather than a guessed profile. The recent two-process CPU probe is exploratory and is not a calibration data source accepted by this selector.

```sh
python3 scripts/runtime_config_cli.py custom \
  --config runtime-config.json --hardware hardware-fingerprint.json \
  --model-fingerprint model-fingerprint.json \
  --calibration calibration.json --cpu-binary build/asm-llm-safe \
  --weight-speed 1 --weight-intelligence-quality 0 \
  --weight-concurrency 0 --weight-latency 0
```

## Expert edits and reset

`expert` accepts only allowlisted manual controls. It returns an edited candidate config after schema and capability checks; it does not overwrite the input file or launch inference. `--reset PATH` restores a value from `--defaults`; the current config and defaults must refer to the same model identity. Save the returned config explicitly if you want to keep it.

```sh
python3 scripts/runtime_config_cli.py expert \
  --config current.json --defaults defaults.json \
  --hardware hardware-fingerprint.json \
  --model-fingerprint model-fingerprint.json \
  --override runtime.threads=5 \
  --reset runtime.context_tokens
```

Unsupported controls such as `runtime.cpu_isa`, affinity, GPU batch, quantization, KV settings, expert placement and cache policies are rejected. There is no Expert override that bypasses the model, hardware, binary or physical-gate checks.

## Export and import a measured profile

`runtime_profile_bundle.py export` packages config, calibration bytes, fingerprints, binary hashes, source revision and a digest. Import rechecks those artifacts and replays eligibility against current snapshots/gates. A mismatch is rejected or reported ineligible. A bundle is bound to the model/hardware/runtime evidence it contains; it is not a way to transfer a tuned profile to a different GPU. Import only prints a suggestion and never applies it.

See the [bundle contract and examples](../formats/runtime-profile-bundle-v1.md). Keep the bundle with its raw captures and do not treat a caller-supplied gate attestation as live authorization.

## Reversibility and common outcomes

- `dump`, `validate`, `recommend`, `optimal`, `custom`, bundle export/import and `expert` do not alter the source config.
- Recommendation and selector outputs use `application: not_applied`; Expert returns a candidate config. The profile runner is plan-only unless `--execute` is supplied.
- A missing or stale hash, unsupported architecture/backend, multi-device visibility, missing gate, incompatible workload or unmeasured Custom objective fails closed with rejection details.
- If an import is ineligible, re-export only after capturing evidence for the current model, runtime binary and hardware. Do not hand-edit hashes or fingerprints.
- `scripts/runtime_config_cli.py --help` and each subcommand's `--help` list the current flags. The schemas and CLI regression suite are documented in the [format contract](../formats/runtime-config-v1.md); run `make test-runtime-config` after changing configuration code.
