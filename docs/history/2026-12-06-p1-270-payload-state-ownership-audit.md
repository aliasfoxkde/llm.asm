# P1.270 GGUF payload and recurrent-state ownership audit

## Findings

The repository already has a strong Python raw-data boundary. `InklingTensorCatalog.from_evidence` joins the pinned model manifest, GGUF inventory, sidecar, and role map; it validates all 704 records, exact names/shapes/type IDs/source offsets/byte lengths, range non-overlap, and the non-executable status. `VerifiedTensorPayloads` checks whole-file size and SHA256, rechecks file identity, provides bounded reads/chunks by validated tensor name, and rejects a changed source file.

The operator binding gap is narrower than previously stated. The Python catalog intentionally sets `runtime_executable=False`; it does not hand typed C views to the C runtime. Model-backed verification scripts also have a separate Python GGUF parser that reads the IQ3_XXS/IQ4_NL payloads and temporarily retains Python-owned buffers while invoking C APIs via ctypes. Thus the existing oracle chain proves arithmetic, but does not prove the validated sidecar reader owns the C view lifecycle or provides model name/type/shape/offset binding.

State ownership is similarly split. `inkling_r_state` allocates generic contiguous F32 storage indexed by slot and row. P1.198/P1.203 independently bind the model's visit identity to slots 11/29/41 and prove cross-pass state preservation. There is no scheduler that consumes the 48-slot graph plan and advances those state slices during full model execution.

## Minimum next implementation

P1.271 will replace the direct `GGUF` tensor lookup in the layer-11 IQ3_XXS/IQ4_NL composition verifier with `InklingTensorCatalog` plus `VerifiedTensorPayloads`. It will fail closed unless source identity, tensor name, raw type ID, GGUF-order shape/rank, absolute offset, relative offset and byte length match the pinned evidence. It will keep returned payload buffers alive across C view use and preserve exact output parity. Scope is only the actual layer-11 projection tensor pair, not a generic model runtime.

## Evidence

- [Python catalog and bounded payload reader](../../scripts/inkling_tensor_views.py)
- [Tensor-view tests](../../scripts/test_inkling_tensor_views.py)
- [Generic recurrent-state API](../../shared/inkling_state.h)
- [P1.198 visit-bound convolution dispatch](2026-12-05-p1-198-visit-bound-convolution-dispatch.md)
- [P1.203 shared cross-pass state](2026-12-05-p1-203-cross-pass-convolution-state.md)
- [Current C FFN branch composition](2026-12-06-p1-269-control-norm-ffn-composition.md)

## Correction note

P1.266 used the overly broad phrase “no GGUF payload binder.” This audit found the validated Python raw-payload reader. The unresolved boundary is specifically C/runtime binding and execution; P1.266 is corrected to state that accurately.
