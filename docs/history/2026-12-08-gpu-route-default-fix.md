# GPU route default correction

**Date:** 2026-12-08 UTC  
**Task:** P2.13d  
**Status:** complete for the T5500 Volta route default and bounded module JIT smoke.

## Finding and correction

The documented T5500 route and recent reports selected GPU1 by UUID, but `Makefile` still set `GPU_VOLTA_DEVICE ?= 1`. Every Volta module/operator/smoke recipe passed that numeric selector into `CUDA_VISIBLE_DEVICES`, so its default depended on enumeration order after reboot. The default now uses T5500 GPU1 UUID `GPU-027a17b6-6c89-5218-6011-b90f4980362d`. The production host's Driver API ordinal 0 is then the sole visible device. Explicit `GPU_VOLTA_DEVICE=...` overrides remain available for intentional alternate-device testing.

## Validation

- `make -pn` reports `GPU_VOLTA_DEVICE = GPU-027a17b6-6c89-5218-6011-b90f4980362d`.
- `make -n gpu-volta-module-test` expands the locked test recipe with the UUID selector.
- `make test-volta-ptx-extraction`: 5 extractor tests and 3 module-builder tests passed.
- On T5500 `192.168.0.203`, the module JIT test ran under the exclusive `/home/mkinney/LLM/.gpu.lock` with `CUDA_VISIBLE_DEVICES` set to that UUID and passed, resolving all 23 host exports.
- Physical selection was confirmed by the UUID's PCI bus `0000:04:00.0` (GPU1). GPU0 stayed at 14,855 MiB / 0%; GPU1 returned to 0 MiB / 0% after the test. No inference or performance measurement ran.
- `make docs-check` initially failed because this report had not yet been created; it passed after adding the report and history links.

This closes a device-selection default mismatch. It does not close P2.13's quiet-host throughput, reliability, long-context quality, KV, ternary full-model, RTX, or P0.7-gated stress work.

Raw command and telemetry evidence: [evidence directory](evidence/2026-12-08-gpu-route-default-fix/).
