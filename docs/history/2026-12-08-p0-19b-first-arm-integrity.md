# P0.19b first-arm integrity complete

At 2026-12-08 10:08 UTC, the Qwen4+Pi-Agent v2 arm reached 100 responses. The exact pinned runner validated all 100 question IDs, prompts, gold labels, available-option predictions and normal stop reasons; there were no request errors, and the runner hash matched the manifest. The runner had started the second arm (`qwen4_iq3_xxs_base`), so the three-arm pilot remains active. **No score or aggregate was computed.**

GPU0 remained at 14,855 MiB / 0% and GPU1 at 0 MiB / 0%. Sampled CPU core temperatures were 66–75°C, below the reported 80°C sensor high threshold. See the [machine-readable integrity snapshot](evidence/2026-12-08-p0-19b-live-audit-100-first-arm.json).
