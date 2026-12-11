# P1.271 catalog-bound layer-11 expert tensors

## Result

Replaced the direct `GGUF` parser in the layer-11 IQ3_XXS/SITU/IQ4_NL composition verifier with the existing validated `InklingTensorCatalog` and `VerifiedTensorPayloads` reader.

The catalog joins the pinned manifest, inventory, sidecar and role map for all 704 records, validates full model identity and non-overlapping file-bounded ranges, then verifies the actual file SHA/identity before reading. The projection call site requires:

- Gate/up: `blk.11.ffn_gate_up_exps.weight`, rank 3, GGUF dimensions `(2304, 2304, 128)`, raw type IQ3_XXS (18), 260,112,384 bytes.
- Down: `blk.11.ffn_down_exps.weight`, rank 3, GGUF dimensions `(1152, 2304, 128)`, raw type IQ4_NL (20), 191,102,976 bytes.

Both bounded payloads remain owned in the Python reader scope and in explicit ctypes buffers until all C projection calls finish. The full P1.269 path reruns successfully: computed C control/RMS/weight output feeds the gate/up projection after exact capture parity; all 192 routes, SITU/down/aggregate/convolution comparisons, output tolerances, and state checks pass.

## Evidence

- [Validation JSON](evidence/2026-12-06-p1-271-validation.json)
- [Build/run provenance](evidence/2026-12-06-p1-271-build.txt)
- [Quality checks](evidence/2026-12-06-p1-271-quality.txt)
- [Updated projection verifier](../../scripts/verify_inkling_iq3_situ_iq4_down_composition.py)
- [Catalog and verified reader](../../scripts/inkling_tensor_views.py)

## Scope boundary

This binds only the layer-11 expert gate/up and down weights. Other tensors remain capture-driven or use separate readers; a general C loader, layer scheduler, full model runtime, adapter, GPU execution, and performance baseline are still absent/gated.
