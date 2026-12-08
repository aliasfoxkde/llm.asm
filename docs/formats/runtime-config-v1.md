# Runtime configuration v1

**Status:** configuration contract only. It does not add a config-loading CLI or increase model/backend support.

The [JSON Schema](runtime-config-v1.schema.json) exposes only controls represented by the existing Qwen3 `.asmbin` executable: global manual policy, model path and identity, backend/device selection, worker threads, context, output cap and sampling. Defaults, types, ranges, scope and manual ownership are attached to schema fields. Hardware, driver, model hash/shape and safety eligibility must be checked before execution with the capability preflight.

## Support boundary

The examples use the pinned Qwen3-0.6B Q8_0 `.asmbin` artifact because it is the currently validated model family. The CPU backend is the stable reference path. `cuda-sm80` denotes the normal CC8.0+ route; `cuda-volta` is experimental and the current model-level validation covers only the pinned Qwen3-0.6B Q8_0 route on V100. Neither option means Qwen4 or Inkling is supported. The capability filter must reject a backend/model/device combination without matching evidence. For example, the T5500 X5675 does not satisfy AVX2 requirements, and its V100 CC7.0 cannot run the CC8-only module.

Device UUID selection requires the selected UUID to be the only CUDA-visible device. Context and thread bounds are checked again against current model metadata and process affinity; JSON Schema's static maximum is not a promise of host memory capacity. The schema intentionally exposes no quantization, KV dtype, stream count, expert residency, table-cache, affinity, Automatic/Optimal/Custom mode, or DFlash2 controls because these are not stable supported runtime options.

## Legacy CLI migration

`scripts/migrate_runtime_config.py` maps the existing CLI spellings (`-m`, `-t`, `-c`, `-n`, `--temp`, `--topp`, `--seed`, `--think`) into v1, requiring the caller to provide a verified model SHA-256. It rejects unknown flags instead of dropping them. This compatibility helper does not invoke the runtime; config consumption is P5.2.

The [CPU example](../history/evidence/2026-12-08-p5-1-runtime-config-cpu.json) and [Volta example](../history/evidence/2026-12-08-p5-1-runtime-config-volta.json) are pinned Qwen3 configuration shapes. The Volta example is historical evidence, not a current availability grant. Migration and schema behavior are covered by [deterministic tests](../../scripts/test_runtime_config.py).
