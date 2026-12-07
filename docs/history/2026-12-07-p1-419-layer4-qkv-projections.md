# P1.419 — Layer-4 Q/K/V projections

The CPU capture ties all three layer-4 projection inputs byte-for-byte to P1.418 and records one request and observation for each graph callback. Weight identity and payload hashes are pinned in the machine-readable validation:

| Projection | Format | GGUF shape | Payload SHA-256 | Project kernel result |
| --- | --- | --- | --- | --- |
| Q | IQ4_XS (23) | `[2304, 3072]` | `69a4f1c18709b406ef168f510714fa439d9c4c6b43fabbd2f101d9fed6742e08` | No project IQ4_XS matmul kernel; no assembly parity claim |
| K | Q5_K (13) | `[2304, 1024]` | `5aca29164a77f0063186a448bf88a30c4ecb3d8171c3575c7005d9fddff8b284` | 8-token C/NASM projection validated |
| V | Q6_K (14) | `[2304, 1024]` | `7f6453477d1239e6f5393c9e1f333595feeac19b9ebf44419c677526d06fadf7` | 8-token C/NASM projection validated |

K's maximum absolute errors were `1.240e-5` versus the upstream capture and `1.110e-5` versus the independent decoded F64 reference. V's were `9.537e-6` and `9.149e-6`. The independent IQ4_XS decode/reference agrees with all eight upstream Q output rows within `1.253e-6`; the project IQ4_XS matmul path remains blocked.

- [Validation](evidence/2026-12-07-p1-419-validation.json)
- [Compressed graph capture](evidence/2026-12-07-p1-419-qkv-projection.tsv.gz)
- [T5500 execution state](evidence/2026-12-07-p1-419-t5500-state.txt)
- Reproduce capture and supported K/V paths with `make test-inkling-layer4-qkv-projection` while `192.168.0.203` is reachable. The capture completed CPU-only with `CUDA_VISIBLE_DEVICES=`, CPU affinity 0 and one context/batch thread. A later SSH retry recovered the remote binary hash. A post-capture GPU query showed GPU0 at 14,855 MiB and GPU1 at 0 MiB, both at 0% utilization; this is recorded as a post-run snapshot, not live capture telemetry.
- Offline validation uses Python only to parse traces, decode quantized payloads and compare deterministic references. Compute parity for K/V runs through project C/NASM; Q remains reference-only until P1.420.

This is fixed-prompt layer-4 projection validation, not full-model runtime, generation, GPU, or throughput validation.
