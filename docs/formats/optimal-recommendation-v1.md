# Optimal profile recommendation v1

`scripts/runtime_config_cli.py optimal` deterministically replays the same provenance and capability checks as `recommend`, then filters eligible candidates by optional thread and backend constraints. It removes candidates dominated on both median prompt throughput and median decode throughput. Among the remaining Pareto profiles, it selects the highest geometric mean of those medians; ties prefer CPU, then stable backend/device/thread/source order.

The workload comes from the exact calibration probe and matching config. Quality is a hard eligibility constraint: generated token IDs must be stable and match the CPU reference for accelerator candidates. The command does not invent a quality score, predict performance outside the captured workload, measure live hardware, or apply the resulting config. It is a deterministic measured-profile selector, not a claim of a global optimum.

Example:

```sh
python3 scripts/runtime_config_cli.py optimal \
  --config replay-config.json --hardware hardware.json \
  --model-fingerprint model-fingerprint.json \
  --calibration calibration.json --cpu-binary ./build/asm-llm-safe \
  --gpu-binary ./build/asm-llm-gpu-volta \
  --physical-gates physical-gates.json \
  --visible-gpu-uuid GPU-027a17b6-6c89-5218-6011-b90f4980362d \
  --max-threads 6 --allowed-backend cpu --allowed-backend cuda-volta
```

Every input digest and binary/model identity is checked by the shared recommendation replay. Physical gates and visible GPU UUIDs remain caller-supplied claims and are not live authorization. Output uses [the v1 JSON Schema](optimal-recommendation-v1.schema.json), includes the Pareto frontier and filtered candidates, and always sets `application` to `not_applied`.
