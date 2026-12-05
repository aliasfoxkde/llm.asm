# Inkling metadata sidecar, version 1

**Status:** proposal; metadata only; non-executable. This is a separate sidecar contract and does not revise `.asmbin` v3 or any existing Qwen3 loader path.

Normative JSON structure: [inkling-sidecar-v1.schema.json](inkling-sidecar-v1.schema.json). The sidecar is a source map for a pinned GGUF, not a converted model container. Tensor payload bytes remain in their original GGUF file and are referenced by source offsets. A conforming producer MUST NOT rewrite, dequantize, repack, or claim to execute those bytes.

## Identity and preservation rules

`source` binds the complete original file by repository, immutable revision, filename, SHA-256, exact byte length, GGUF version, and payload data offset. `inventory_sha256` binds the exact metadata inventory used to derive tensor records. `architecture` records the pinned architecture metadata digest and the physical-layer/loop facts needed to avoid flattening the repeated core into a one-pass layer list.

Each `tensors` item carries the source tensor name, GGUF dimension order, rank, raw numeric GGML type ID and its source spelling, absolute payload offset, data-relative offset, byte size, and alignment. Implementations MUST retain unknown or unsupported type IDs verbatim; they MUST NOT map a source type to an `.asmbin` dtype/layout identifier. `source_name` values MUST be unique. Tensor ranges MUST be within the pinned file, agree with `data_offset`, and MUST NOT overlap. For this version, tensor bytes are not copied into the sidecar.

`execution.executable`, `execution.payload_transformed`, and every tensor's `runtime_supported` are required to be `false`. A validator MUST reject true values, identity/hash mismatch, duplicate names, malformed ranges, or disagreement with the exact source inventory. Successful validation means only that the metadata sidecar describes its pinned source consistently.

## Versioning and compatibility

Version 1 is immutable once emitted. New required fields or changed meanings require a new `version`; readers MUST reject unsupported versions and unknown top-level or record fields. The `$id` is a schema identifier, not a network dependency. Consumers should vendor this schema and validate locally.

This sidecar deliberately has no execution visits, state buffers, kernel layout, adapter application instructions, or runtime capability bits. The complete Inkling loop/controller, recurrent convolution, attention, MoE, tokenizer/template, and quantized-weight execution families remain unsupported in `llm.asm`. An implementation that adds any such executable meaning needs a separately reviewed runtime design and acceptance evidence.

## Pinned source basis

- The 704-record IQ3_S inventory is [P1.39 source evidence](../history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json); each record retains the source's `name`, `shape`, `dimensions`, `type_id`, `type_name`, `offset`, `data_offset_relative`, `byte_size`, and `alignment` fields.
- The source role map and its non-executable status are [P1.122 evidence](../history/evidence/2026-12-05-p1-122-inkling-tensor-role-map.json).
- `.asmbin` v3 fixed IDs and layout validation live in [`asmbin_metadata.py`](../../scripts/asmbin_metadata.py); the established topology mismatch is documented in [P1.22](../history/2026-12-04-p1-22-asmbin-topology-gap.md).
- The exact pinned model and GGUF revisions/hashes are in the [model manifest](../history/evidence/2026-12-04-inkling-model-manifest.json).

No payload was read or converted to define this proposal. This document does not claim that a sidecar has been emitted for a full model, that the GGUF can be loaded by `llm.asm`, or that the model or adapter works.
