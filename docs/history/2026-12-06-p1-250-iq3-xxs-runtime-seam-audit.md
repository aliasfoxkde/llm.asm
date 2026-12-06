# P1.250 — Audit IQ3_XXS projection and Inkling runtime seam

## Finding

P1.245–P1.249 close the arithmetic gap for the pinned layer-11 IQ3_XXS merged gate/up projection: the baseline-safe scalar indexed API matches all 192 captured routes and 442,368 outputs across slots 11/29/41. This does not make the operator loadable through the project’s model path.

The API in `shared/inkling_iq3_xxs_q8_k_runtime.{h,c}` accepts caller-validated payload views; it does not parse GGUF, validate complete model identity, consume the metadata-only sidecar/catalog, or schedule the Inkling2Loop graph. `scripts/inkling_tensor_views.py` deliberately sets `runtime_executable=false` and `payloads_read=false`; the sidecar declares quantized tensor decoding and MoE unsupported. The production `.asmbin` loader/forward pass remains Qwen3-specific. Thus Stage C is still integration-incomplete, Stage D remains oracle-slice based, and Stages E–G (base inference, adapter mode, quality/performance) have not passed.

The MoE gate/up slice is now well evidenced: actual IQ3_XXS weights plus captured activations produce all indexed gate/up outputs, which bridge to captured gate/up views and SITU results in separate pinned artifacts. The next safe step is a source-defined scalar SITU C API, validated against all three captured visits, followed by composition with the indexed projection. This exercises the next operator edge without changing the Qwen3 loader, sidecar executability, model format or runtime claims.

## Hardware blocker refresh

A read-only SSH attempt to the user-specified address `192.168.0.203` timed out on TCP/22. No remote command ran and no GPU workload was started. Existing Qwen4 GPU1 results remain pre-reboot; a current T5500 hardware/runtime snapshot and fresh baseline require SSH reachability.

## Evidence

- [P1.249 all-visit result](2026-12-06-p1-249-iq3-xxs-all-visits-validation.md)
- [P1.249 validation hashes and metrics](evidence/2026-12-06-p1-249-validation.json)
- [P1.140 staged runtime contract](../planning/2026-12-05-inkling-cpu-runtime-boundary.md)
- [P1.167 production runtime seam](2026-12-05-p1-167-q5-k-runtime-seam-audit.md)
- [Metadata-only tensor catalog](../../scripts/inkling_tensor_views.py)
- [Feature status](../FEATURES.md)

## Next task

P1.251 — add a scalar C SITU API for the pinned beta metadata (`4.0`, `25.0`), compare all captured activation values at slots 11/29/41 against P1.240 within its `2e-6` gate, and test shape/parameter/finite-value failures. Keep the existing runtime and GPU gates closed.
