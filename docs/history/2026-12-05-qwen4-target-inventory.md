# P0.19a Qwen4 target inventory and T5500 result review

## Result

Confirmed read-only that the T5500 contains Qwen4-35B-A3B artifacts. The active model symlinks point to Unsloth `UD-Q3_K_XL` at cached repository revision `85a51187d937d87d799be9a10fa30732ee31432c`. Its two main shards total 30,881,001,760 bytes. The tree also includes alternate Q2/Q3/IQ quantizations, an F16 vision projector, a 40.96 GB BF16 PLE/Engram file, MTP draft weights, configs and tokenizer assets.

The T5500 contains previous user-run benchmark results. Examples:

- The best recorded 64K-slot two-GPU sweep has a `195.16 aggregate_tps` label at parallel 12, Q4_0 KV, no speculation, tensor split `1,1`, and batch/ubatch 512/128. Its recorded mean latency is 17.69 s; each V100 was reported at roughly 14 GB used. The JSON has an empty `acceptance` field and does not identify the exact serving build or timing method.
- A 1M-context run records 7.15 aggregate tokens/s with one slot, a distinct workload.
- Existing IQ4 fixed-prompt runs report three-repeat median decode rates of 58.87 tokens/s with no MTP, 64.40 with MTP-1, and 65.63 with MTP-2. These are not the active Q3 quant and lack a complete source/build manifest.
- Existing 100-question MMLU-Pro snapshots record 52/100 for IQ4+MTP-1 and 53/100 for BF16+MTP-1. The dataset revision and seed are recorded, but there is no Inkling comparison.

These are inventoried user artifacts and not independently reproduced or accepted as an `llm.asm` baseline. They do not show that Qwen4 beats Inkling on all quality, speed or memory metrics.

## Safety and limits

A passive snapshot at 2026-12-06 00:40 UTC found GPU0 and GPU1 each at 0 MiB used and 0% utilization. No GPU job was launched and no running process was changed. P0.7 remains blocked because physical power/cabling/carrier/chassis/cooling review has not passed. The model weights were not opened, read or hashed; cached file metadata records the HF revision, sizes, blob IDs and ETags, while a full-file SHA-256 remains unverified. The active sidecar pairing and benchmark engine/build are also unverified.

## Commands and evidence

- `python3 -m py_compile scripts/audit_qwen4_t5500.py` — pass.
- `ssh t5500 python3 - --root /data/models/qwen4-test < scripts/audit_qwen4_t5500.py` — pass, read-only.
- `python3 -m json.tool docs/history/evidence/2026-12-05-qwen4-t5500-audit.json` — pass.
- [Machine-readable audit](evidence/2026-12-05-qwen4-t5500-audit.json)
- [Reproducible inventory script](../../scripts/audit_qwen4_t5500.py)
- [Source-backed target architecture and implementation plan](../research/2026-12-05-qwen4-model-target.md)

## Status and next work

P0.19a is complete as an artifact/result inventory. P0.19b (a controlled, fully pinned Qwen4 baseline and matched comparison) is blocked until P0.7 passes and the serving build, active sidecar pairing, model content hashes and timing/quality protocol are pinned. The user-directed Qwen4 target preference is recorded as planning only; implementation and support remain open.
