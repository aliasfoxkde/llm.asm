# P0.13a — official Inkling IQ3_S tensor metadata cross-check

- **Date/time:** 2026-12-04, approximately 22:44–22:50 UTC
- **Task IDs:** P0.13a complete; P0.13 remains scoped to its earlier IQ3_XS candidate plus this official IQ3_S follow-up
- **Repository / branch:** `aliasfoxkde/llm.asm`, `planning/inkling-cpu-quant-hybrid-autotune`
- **Start commit:** `f6cea48`
- **End commit:** `ba78b72` (raw parser, tests, cross-check evidence and P0.13a status)
- **Skills:** repository `hardware-inventory`, `task-execution`, and `docs-maintenance`
- **Tools:** SSH/SCP to T5500, pinned llama.cpp/ggml C API, Python standard library, `sha256sum`, metadata comparator
- **Scope:** cross-check only the header/tensor metadata of the exact IQ3_S fixture artifact; do not load tensor contents or run inference.

## Result

The official file `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` at ISTA-DASLab revision `f0da1097633dd7c2f5733e4077cff861be122245` is 11,425,259,648 bytes and matches the pinned SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.

An independent standard-library parser reads GGUF metadata and tensor descriptors only. It preserves raw ggml type IDs and computes sizes from the pinned type block traits; it does not import the outdated Python `gguf` enum that rejected ID 42. The generic upstream C API reader uses `gguf_init_from_file` with `no_alloc=true`. Both found GGUF v3, 32-byte alignment, data offset 11,977,856, architecture `inkling2_loop`, and 704 tensors. All 704 records match by name, shape, raw type ID, absolute offset and byte size. Raw type ID 42 is `Q2_0` at the pinned llama.cpp commit; three tensors use it. The full type counts are in the [machine-readable manifest](evidence/2026-12-04-t5500-inkling-iq3s-tensor-manifest.json).

An initial parser implementation reversed tensor dimensions and correctly rejected `output.weight` as block-misaligned. It was fixed to preserve ggml's `ne[0]`-first order, then the full cross-check passed. The independent parser output was byte-identical on a second run. Two small deterministic unit tests cover type 42 sizing and fail-closed handling of unknown types.

## Evidence

- [Run and comparison record](evidence/2026-12-04-p0-13a-inkling-iq3s-crosscheck.txt)
- [Pinned artifact SHA-256](evidence/2026-12-04-t5500-inkling-iq3s-sha256.txt)
- [Independent raw metadata inventory](evidence/2026-12-04-t5500-inkling-iq3s-tensors.json)
- [Pinned ggml C API inventory](evidence/2026-12-04-t5500-inkling-iq3s-c-api.tsv)
- [Reproducible raw GGUF metadata reader](../../scripts/gguf_raw_metadata_inventory.py)
- [Raw reader unit tests](../../scripts/test_gguf_raw_metadata_inventory.py)
- [Generic metadata comparator](../../scripts/check_gguf_crosscheck.py)

## Limits and next work

This is a tensor metadata integrity check, not proof of tensor decoding, numerical correctness, model quality or `llm.asm` support. It made no GPU calls. P0.7 remains blocked by unverified T5500 V100 SXM2 carrier/power/cooling integration and occupied device memory; P0.10/P2.3 remain blocked by RTX occupancy. P0.11 remains open because `llm.asm` has no Inkling2Loop inference path.

**Next atomic work:** resolve the remaining actionable P0 hardware evidence or proceed to a bounded CPU-only Inkling runtime design against the now-pinned deterministic fixture. Do not start GPU or hybrid work until their explicit gates clear.
