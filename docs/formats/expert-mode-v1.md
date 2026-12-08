# Expert config editing v1

`scripts/runtime_config_cli.py expert` edits an existing runtime-config v1 document through a strict allowlist. Supported paths are backend/device UUID, worker threads, context, output token cap, and existing sampling controls. Every edit is followed by config-schema and capability validation; the command prints a reversible JSON result and never launches the runtime.

Use `--override PATH=JSON` to set values and repeat `--reset PATH` to restore a field from `--defaults`. The current config and defaults must have identical model path and SHA-256. A path cannot be both set and reset in one call. Resetting an already-default value is safe and idempotent.

CPU ISA/build selection and affinity, per-GPU batch, quantization, KV settings, DFlash2, table cache and expert placement are not exposed because the current config/runtime contract has no validated controls for them. Attempts to use those fields through `--override` fail with a structured error. Sampling, context and backend settings still pass the same model, hardware, CUDA visibility and physical-gate checks as other config validation.

Example:

```sh
python3 scripts/runtime_config_cli.py expert \
  --config current.json --defaults base.json \
  --hardware hardware.json --model-fingerprint model.json \
  --override runtime.threads=6 \
  --reset sampling.temperature
```

Output is `llm.asm.expert-config-result-v1`, described by [the JSON Schema](expert-config-result-v1.schema.json). `application` is always `not_applied`; write the returned `config` explicitly through the caller's chosen workflow if it should be saved.
