# P1.135 vLLM adapter target-name reconciliation

- **Date:** 2026-12-05
- **Scope:** compare the pinned vLLM adapter config to the serialized vLLM tensor inventory and root PEFT config. Metadata only; no adapter or base weights loaded.
- **Source:** [`vllm/adapter_config.json` at adapter revision `4e7750385d9ca0354f6dcdfb0cd58e1ffb30e68c`](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted/blob/4e7750385d9ca0354f6dcdfb0cd58e1ffb30e68c/vllm/adapter_config.json), 1,133 bytes, SHA256 `689872ebad034e2e0dd5b933414840bb9c7697f2798016a74b18d94af1afdcf5`.
- **Result:** vLLM `target_modules` exactly equal the four tensor-name families `wk_dv`, `wo_ud`, `wq_du`, `wv_dv`. Each family contains 48 F32 A/B records across 24 layers; vLLM config and root PEFT config agree on base model, rank 32, alpha 64, task, bias and DoRA setting.
- **Boundary:** root PEFT names q/k/v/o projections, while vLLM uses four transformed/fused names. This validates vLLM config-to-inventory identity only; no source evidence here maps the transformed names one-to-one to canonical PEFT targets. Both config files leave base `revision` null. Runtime and adapter application remain false.
- **Validation:** `python3 scripts/test_validate_inkling_vllm_adapter_names.py` — 3 passed; CLI validation passed; compile, docs and whitespace checks passed.
- **Evidence:** [machine result](evidence/2026-12-05-p1-135-vllm-name-validation.json), [captured vLLM config](evidence/2026-12-05-p1-135-vllm-adapter-config.json), [root PEFT config](evidence/2026-12-05-p1-134-upstream-adapter-config.json), [tensor inventory](evidence/2026-12-04-inkling-pi-vllm-adapter-tensors.json), [validator](../../scripts/validate_inkling_vllm_adapter_names.py), [tests](../../scripts/test_validate_inkling_vllm_adapter_names.py).
- **Next:** P1.136 — compare base-model checkpoint object identities across pinned revisions around adapter publication to see whether the adapter's exact training weights can be established.
