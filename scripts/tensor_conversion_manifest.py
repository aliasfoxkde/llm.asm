"""Build and validate auditable single-tensor conversion manifests."""

from __future__ import annotations

import hashlib

from asmbin_metadata import DTYPE_Q8, LAYOUT_Q8_SPLIT_F16, TensorDescriptor, expected_length


SCHEMA = "llm.asm.tensor-conversion"
SCHEMA_VERSION = 1


def build_q8_0_conversion_manifest(
    *,
    source_name: str,
    source_shape: tuple[int, int],
    source_payload: bytes,
    target_payload: bytes,
    target_tensor_id: int | None = None,
    target_layer: int | None = None,
) -> dict:
    rows, columns = source_shape
    if not source_name:
        raise ValueError("source tensor name is required")
    if rows <= 0 or columns <= 0 or columns % 32:
        raise ValueError("source shape must be positive with Q8_0-aligned row width")
    expected_source = rows * (columns // 32) * 34
    if len(source_payload) != expected_source:
        raise ValueError("source payload length does not match Q8_0 shape")
    target = TensorDescriptor(
        tensor_id=target_tensor_id if target_tensor_id is not None else 1,
        layer=target_layer if target_layer is not None else 0xFFFFFFFF,
        dtype=DTYPE_Q8,
        layout=LAYOUT_Q8_SPLIT_F16,
        dims=(rows, columns),
        offset=0,
        length=len(target_payload),
    )
    expected_target = expected_length(target)
    if len(target_payload) != expected_target:
        raise ValueError("target payload length does not match split-row descriptor")
    manifest = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "source": {
            "name": source_name,
            "format": "GGUF/GGML",
            "type_id": 8,
            "type": "Q8_0",
            "shape_rows_columns": [rows, columns],
            "payload_bytes": len(source_payload),
            "payload_sha256": hashlib.sha256(source_payload).hexdigest(),
            "layout": "per-block [fp16 scale][32 signed int8 values]",
        },
        "conversion": "repack_q8_0_interleaved_to_split_row",
        "target": {
            "format": ".asmbin-v3",
            "dtype_id": DTYPE_Q8,
            "layout_id": LAYOUT_Q8_SPLIT_F16,
            "shape_rows_columns": [rows, columns],
            "payload_bytes": len(target_payload),
            "payload_sha256": hashlib.sha256(target_payload).hexdigest(),
            "layout": "per-row [all signed int8 values][fp16 scales]",
            "tensor_id": target_tensor_id,
            "layer": target_layer,
        },
        "runtime_identity_assigned": target_tensor_id is not None and target_layer is not None,
        "runtime_loadable": False,
    }
    validate_q8_0_conversion_manifest(manifest, source_payload, target_payload)
    return manifest


def validate_q8_0_conversion_manifest(
    manifest: dict, source_payload: bytes, target_payload: bytes
) -> None:
    if manifest.get("schema") != SCHEMA or manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported conversion manifest schema")
    source = manifest.get("source", {})
    target = manifest.get("target", {})
    if (
        source.get("format") != "GGUF/GGML"
        or source.get("type_id") != 8
        or source.get("type") != "Q8_0"
    ):
        raise ValueError("unsupported source tensor representation")
    if (
        target.get("format") != ".asmbin-v3"
        or target.get("dtype_id") != DTYPE_Q8
        or target.get("layout_id") != LAYOUT_Q8_SPLIT_F16
    ):
        raise ValueError("unsupported target tensor representation")
    if source.get("shape_rows_columns") != target.get("shape_rows_columns"):
        raise ValueError("source and target tensor shapes differ")
    for record, payload in ((source, source_payload), (target, target_payload)):
        if record.get("payload_bytes") != len(payload):
            raise ValueError("payload byte count mismatch")
        if record.get("payload_sha256") != hashlib.sha256(payload).hexdigest():
            raise ValueError("payload hash mismatch")
    rows, columns = source["shape_rows_columns"]
    if rows <= 0 or columns <= 0 or columns % 32:
        raise ValueError("declared Q8_0 shape is invalid")
    expected_src = rows * (columns // 32) * 34
    desc = TensorDescriptor(
        1, 0, DTYPE_Q8, LAYOUT_Q8_SPLIT_F16, (rows, columns), 0, len(target_payload)
    )
    if len(source_payload) != expected_src or len(target_payload) != expected_length(desc):
        raise ValueError("payload length does not match declared layouts")
    identity_assigned = target.get("tensor_id") is not None and target.get("layer") is not None
    if manifest.get("runtime_identity_assigned") is not identity_assigned:
        raise ValueError("runtime identity flag disagrees with target identity")
    if manifest.get("runtime_loadable") is not False:
        raise ValueError("single-tensor conversion must not claim model loadability")
