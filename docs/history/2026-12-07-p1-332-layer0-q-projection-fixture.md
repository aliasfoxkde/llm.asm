# P1.332 — Layer-0 Q projection fixture

## Result

The pinned eight-token prompt was captured with the pinned upstream llama.cpp source and the official IQ3_S Inkling GGUF. The source expression is `build_lora_mm(layer.wq, inputs[0])`. Its layer-0 attention input is the output of the `token_embd_norm.weight` multiplication, and the model applies RMSNorm plus `blk.0.attn_norm.weight` before Q projection.

The captured layer input has shape F32 `[2304,8]` and matches the P1.311 assembly-computed token state and both reference visits bitwise: 18,432 values, zero mismatches. The selected Q projection has weight `blk.0.attn_q.weight` (Q4_K `[2304,3072]`), F32 activation `[2304,8]`, and F32 output `[3072,8]`. Input, normalized activation and output payloads are preserved in the fixture for P1.333.

## Pinned artifacts

- Model: official `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF` IQ3_S, SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- Upstream source revision: `171527522610996f5f0acf12334e185156ca8f44`; `src/models/inkling2.cpp` SHA-256 `bd12e7d43fa1854de1545097524575e100fa5ad9b803c30afe701d7bcb65bce8`.
- Prompt token IDs: `[1775,149884,220,16,196986,220,16,30]`.
- Capture was compiled and run on the T5500 X5675 with `GGML_NATIVE=ON` set on that host, one capture thread, GPU layers 0 and `CUDA_VISIBLE_DEVICES` empty. GPU0 stayed at its existing 14,855 MiB/0% state; GPU1 remained at 0 MiB/0%.
- The artifact hash manifest records the capture executable, libraries, source, model and fixture hashes.

## Validation

`python3 scripts/verify_inkling_layer0_q_projection_capture.py --model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb --capture docs/history/evidence/2026-12-07-p1-332-layer0-q-projection.tsv.gz --out docs/history/evidence/2026-12-07-p1-332-validation.json` passed. The verifier checks source revision and file hash, model/inventory/token fixture hashes, P1.311 proof, the 18,432-value bitwise link, Q tensor descriptors and captured operand ancestry. The verifier passes Ruff and Python compilation; the C++ capture program passes strict warning-as-error syntax compilation.

## Scope boundary

This is an upstream CPU capture and independent fixture validation. No Q projection kernel has been implemented or dispatched in `llm.asm`; there is no full-model, GPU or performance claim. An initial attempt to run libraries compiled natively on the development workstation faulted on the X5675. It was discarded; the accepted fixture was rebuilt and captured using a pinned-source build compiled natively on T5500.

## Next task

P1.333 — implement a baseline-safe Q4_K projection against the captured input/output fixture, preserving the existing Qwen3 runtime and dispatch behavior.
