# Custom objective preferences v1

`scripts/runtime_config_cli.py custom` accepts weights for speed, intelligence/quality, concurrency and latency. The four finite weights must be in `[0, 1]` and sum to one. Optional backend and thread constraints use the same provenance-checked candidate set as the Optimal selector.

The current calibration format measures prefill and decode throughput and verifies accelerator token identity as a pass/fail gate. It does not measure an intelligence/quality score, concurrent throughput, request latency or time-to-first-token. If a nonzero weight is assigned to an unmeasured objective, the command returns `needs_measurements` with no selected profile. It never substitutes token parity for quality, decode throughput for latency, or a quantization level for the user's objective preferences. With speed as the sole weighted objective, the measured geometric mean of prefill and decode medians selects a profile from the eligible Pareto set.

Example speed-only selection:

```sh
python3 scripts/runtime_config_cli.py custom \
  --config replay-config.json --hardware hardware.json \
  --model-fingerprint model-fingerprint.json \
  --calibration calibration.json --cpu-binary ./build/asm-llm-safe \
  --weight-speed 1 --weight-intelligence-quality 0 \
  --weight-concurrency 0 --weight-latency 0
```

All other common provenance, visibility, physical-gate and optional constraint flags match [`optimal`](optimal-recommendation-v1.md). Output is always `application: not_applied`; its [JSON Schema](custom-recommendation-v1.schema.json) reports metric availability, weighted dimensions and missing measurements explicitly.
