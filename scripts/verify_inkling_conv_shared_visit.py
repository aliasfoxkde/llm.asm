#!/usr/bin/env python3
"""Validate all four captured convolution roles in one shared recurrent visit."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import struct
from pathlib import Path

from inkling_graph_plan import build_visit_plan
from inkling_loop_reference import InklingLoopConfig
from inkling_state_layout import build_conv_state_slices, build_state_layout
from inkling_tensor_views import VerifiedTensorPayloads
from verify_inkling_conv_trace import (
    CONV_ROLES,
    ConvVisit,
    RState,
    f32,
)
from verify_inkling_conv_trace import (
    parse_trace as parse_static,
)
from verify_inkling_conv_trace import (
    validate_binding as bind_static,
)
from verify_inkling_conv_trace import (
    values as static_values,
)
from verify_inkling_dynamic_conv_trace import (
    floats as dynamic_values,
)
from verify_inkling_dynamic_conv_trace import (
    parse_trace as parse_dynamic,
)
from verify_inkling_dynamic_conv_trace import (
    source_equation,
)
from verify_inkling_dynamic_conv_trace import (
    validate_binding as bind_dynamic,
)
from verify_inkling_q5_k_full_projection import load_catalog

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"
MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SENTINEL = 123.25


def verify_pass(
    pass_index: int,
    evidence_dir: Path,
    model: Path,
    library_path: Path,
    catalog,
    metadata: dict,
    shared_state: RState | None = None,
) -> dict:
    paths = {
        "attn_k": evidence_dir / f"2026-12-05-p1-201-layer11-k-pass{pass_index}.tsv.gz",
        "attn_v": evidence_dir / f"2026-12-05-p1-201-layer11-v-pass{pass_index}.tsv.gz",
        "attn_post": evidence_dir / f"2026-12-05-p1-202-layer11-attn-pass{pass_index}.tsv.gz",
        "ffn_post": evidence_dir / f"2026-12-05-p1-202-layer11-ffn-pass{pass_index}.tsv.gz",
    }
    records = {}
    bindings = {}
    for role in ("attn_k", "attn_v"):
        record = parse_dynamic(paths[role])
        binding = bind_dynamic(record, catalog, "K" if role == "attn_k" else "V")
        records[role], bindings[role] = record, binding
    for role in ("attn_post", "ffn_post"):
        record = parse_static(paths[role])
        binding = bind_static(record, catalog)
        records[role], bindings[role] = record, binding

    identity = None
    for role, record in records.items():
        visit = bindings[role][3] if role in ("attn_k", "attn_v") else bindings[role][2]
        current_identity = (visit.physical_layer, visit.pass_index, visit.state_slot)
        if current_identity != (11, pass_index, (11, 29, 41)[pass_index]):
            raise ValueError(f"{role} capture has an unexpected layer/pass/state-slot binding")
        if identity is not None and identity != current_identity:
            raise ValueError("the four convolution captures do not share one graph visit")
        identity = current_identity
        if record["prompt"] != "What is 1 + 1?" or int(record["prompt_token_count"]) != 8:
            raise ValueError("convolution captures do not share the pinned eight-token prompt")

    visits = build_visit_plan(catalog, InklingLoopConfig.from_gguf_metadata(metadata))
    layout = build_state_layout(metadata, visits)
    slices = {
        item.operation: item
        for item in build_conv_state_slices(metadata, catalog)
        if item.physical_layer == 11
    }
    if set(slices) != set(records):
        raise ValueError("metadata planner did not produce the four expected layer-11 slices")
    cursor = 0
    for item in sorted(slices.values(), key=lambda value: value.channel_offset):
        if item.channel_offset != cursor:
            raise ValueError("shared visit slices overlap or leave a recurrent-channel gap")
        cursor = item.channel_end
    if cursor != layout.max_shortconv_channels:
        raise ValueError("shared visit slices do not cover the full recurrent channel row")
    lib = ctypes.CDLL(str(library_path))
    lib.inkling_r_state_init.argtypes = [
        ctypes.POINTER(RState),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    lib.inkling_r_state_init.restype = ctypes.c_int
    lib.inkling_r_state_destroy.argtypes = [ctypes.POINTER(RState)]
    lib.inkling_conv_visit_init.argtypes = (
        [ctypes.POINTER(ConvVisit)]
        + [ctypes.c_size_t] * 7
        + [ctypes.c_int, ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t]
    )
    lib.inkling_conv_visit_init.restype = ctypes.c_int
    lib.inkling_conv_apply_visit.argtypes = [
        ctypes.POINTER(RState),
        ctypes.POINTER(ConvVisit),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.inkling_conv_apply_visit.restype = ctypes.c_int

    source_payloads = {}
    with VerifiedTensorPayloads(catalog, model) as reader:
        if reader.source_sha256 != MODEL_SHA256:
            raise ValueError("GGUF source hash differs from the pinned model")
        for role in records:
            if role in ("attn_k", "attn_v"):
                static_view, dynamic_view = bindings[role][1], bindings[role][2]
                kernel = dynamic_values(records[role], "kernel_hex")
                dynamic_bytes = bytes.fromhex(records[role]["dynamic_weight_bytes_hex"])
                raw_static = reader.read_range(static_view.name, 0, static_view.byte_size)
                raw_dynamic = reader.read_range(dynamic_view.name, 0, dynamic_view.byte_size)
                if (
                    raw_static != struct.pack(f"<{len(kernel)}f", *kernel)
                    or raw_dynamic != dynamic_bytes
                ):
                    raise ValueError(f"{role} callback weights differ from pinned GGUF ranges")
                source_payloads[role] = (
                    hashlib.sha256(raw_static).hexdigest(),
                    hashlib.sha256(raw_dynamic).hexdigest(),
                )
            else:
                view = bindings[role][1]
                kernel = static_values(records[role], "kernel_hex")
                raw_static = reader.read_range(view.name, 0, view.byte_size)
                if raw_static != struct.pack(f"<{len(kernel)}f", *kernel):
                    raise ValueError(f"{role} callback filter differs from pinned GGUF range")
                source_payloads[role] = (hashlib.sha256(raw_static).hexdigest(),)  # type: ignore[assignment]

    owns_state = shared_state is None
    state = shared_state if shared_state is not None else RState()
    if (
        owns_state
        and lib.inkling_r_state_init(
            ctypes.byref(state), layout.cache_slots, layout.recurrent_elements_per_slot, 1
        )
        != 0
    ):
        raise ValueError("shared recurrent-state allocation failed")
    try:
        offset_bytes = (
            identity[2] * layout.recurrent_elements_per_slot * ctypes.sizeof(ctypes.c_float)  # type: ignore[index]
        )
        row = ctypes.cast(
            ctypes.addressof(state.data.contents) + offset_bytes, ctypes.POINTER(ctypes.c_float)
        )
        for index in range(layout.recurrent_elements_per_slot):
            row[index] = SENTINEL
        parsed = {}
        for role, record in records.items():
            if role in ("attn_k", "attn_v"):
                current = dynamic_values(record, "current_hex")
                history = dynamic_values(record, "history_hex")
                kernel = dynamic_values(record, "kernel_hex")
                taps = dynamic_values(record, "dynamic_hex")
                upstream = dynamic_values(record, "convolution_hex")
                channels, heads, tokens = (
                    int(record[x]) for x in ("channels", "heads", "token_count")
                )
                history_len = int(record["history_len"])
            else:
                current = static_values(record, "current_hex")
                history = static_values(record, "history_hex")
                kernel = static_values(record, "kernel_hex")
                upstream = static_values(record, "convolution_hex")
                taps = None
                channels, tokens = int(record["channels"]), int(record["token_count"])
                heads, history_len = 1, int(record["history_len"])
            item = slices[role]
            if (
                len(history) != channels * history_len
                or len(current) != channels * tokens
                or item.channel_count != channels
                or item.history_len != history_len
            ):
                raise ValueError(f"{role} capture dimensions differ from the planner slice")
            parsed[role] = (
                current,
                history,
                kernel,
                taps,
                upstream,
                channels,
                heads,
                tokens,
                history_len,
            )
            begin = item.channel_offset * history_len
            for idx, value in enumerate(history):
                row[begin + idx] = value

        other_slots_before = {
            slot: tuple(
                state.data[slot * layout.recurrent_elements_per_slot + idx]
                for idx in range(layout.recurrent_elements_per_slot)
            )
            for slot in range(layout.cache_slots)
            if slot != identity[2]  # type: ignore[index]
        }

        max_errors = {}
        for role in ("attn_k", "attn_v", "attn_post", "ffn_post"):
            current, history, kernel, taps, upstream, channels, heads, tokens, history_len = parsed[
                role
            ]
            item = slices[role]
            kv_values = metadata["inkling2_loop.attention.head_count_kv"]
            key_values = metadata["inkling2_loop.attention.key_length"]
            kv_heads = kv_values[11] if isinstance(kv_values, list) else kv_values
            key_lengths = key_values[11] if isinstance(key_values, list) else key_values
            kv_channels = kv_heads * key_lengths
            descriptor = ConvVisit()
            role_id = CONV_ROLES[role]
            if (
                lib.inkling_conv_visit_init(
                    ctypes.byref(descriptor),
                    24,
                    6,
                    18,
                    3,
                    11,
                    pass_index,
                    identity[2],  # type: ignore[index]
                    1,
                    role_id,
                    kv_channels,
                    metadata["inkling2_loop.embedding_length"],
                    history_len,
                )
                != 0
            ):
                raise ValueError(f"C rejected shared-state visit descriptor for {role}")
            if (
                descriptor.slice.channel_offset != item.channel_offset
                or descriptor.slice.channel_count != item.channel_count
            ):
                raise ValueError(f"C role slice for {role} differs from the planner")
            before = [row[idx] for idx in range(layout.recurrent_elements_per_slot)]
            current_buf = (ctypes.c_float * len(current))(*current)
            kernel_buf = (ctypes.c_float * len(kernel))(*kernel)
            taps_buf = (ctypes.c_float * len(taps))(*taps) if taps is not None else None
            output_buf = (ctypes.c_float * len(current))()
            code = lib.inkling_conv_apply_visit(
                ctypes.byref(state),
                ctypes.byref(descriptor),
                0,
                tokens,
                heads,
                current_buf,
                kernel_buf,
                taps_buf,
                output_buf,
            )
            if code != 0:
                raise ValueError(f"shared-state C transition rejected {role} ({code})")
            if role in ("attn_k", "attn_v"):
                expected = source_equation(
                    current, history, upstream, taps, channels, history_len, heads, tokens
                )
                tolerance = 2e-5
            else:
                scale = f32(1.0 / math.sqrt(history_len + 2))
                expected = [
                    f32(f32(cur + conv) * scale)
                    for cur, conv in zip(current, upstream, strict=False)
                ]
                tolerance = 1e-5
            errors = [
                abs(float(actual) - reference)
                for actual, reference in zip(output_buf, expected, strict=False)
            ]
            maximum_error = max(errors, default=0.0)
            if maximum_error > tolerance:
                raise ValueError(f"shared-state {role} error {maximum_error:.8g} > {tolerance}")
            start = item.channel_offset * history_len
            end = item.channel_end * history_len
            if any(
                row[idx] != before[idx]
                for idx in range(layout.recurrent_elements_per_slot)
                if not start <= idx < end
            ):
                raise ValueError(f"shared-state {role} changed state outside its planner slice")
            tail = [
                current[token * channels + channel]
                for channel in range(channels)
                for token in range(tokens - history_len, tokens)
            ]
            actual_tail = [row[start + idx] for idx in range(channels * history_len)]
            if actual_tail != tail:
                raise ValueError(f"shared-state {role} history tail differs from captured tokens")
            max_errors[role] = maximum_error

        if any(
            tuple(
                state.data[slot * layout.recurrent_elements_per_slot + idx]
                for idx in range(layout.recurrent_elements_per_slot)
            )
            != before
            for slot, before in other_slots_before.items()
        ):
            raise ValueError("shared convolution visit modified a different graph state slot")
        return {
            "pass_index": pass_index,
            "physical_layer": 11,
            "state_slot": identity[2],  # type: ignore[index]
            "slice_coverage": [0, layout.max_shortconv_channels],
            "roles": {
                role: {
                    "offset": slices[role].channel_offset,
                    "end": slices[role].channel_end,
                    "max_abs_error": max_errors[role],
                    "payload_hashes": source_payloads[role],
                    "outside_slice_unchanged": True,
                }
                for role in records
            },
            "other_state_slots_unchanged": True,
        }
    finally:
        if owns_state:
            lib.inkling_r_state_destroy(ctypes.byref(state))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("evidence_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--cross-pass-shared-state",
        action="store_true",
        help="reuse one recurrent-state allocation across all three core passes",
    )
    args = parser.parse_args()
    catalog = load_catalog()
    metadata = json.loads(INVENTORY.read_text())["metadata"]
    visits = build_visit_plan(catalog, InklingLoopConfig.from_gguf_metadata(metadata))
    layout = build_state_layout(metadata, visits)
    if args.cross_pass_shared_state:
        lib = ctypes.CDLL(str(args.library))
        lib.inkling_r_state_init.argtypes = [
            ctypes.POINTER(RState),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        lib.inkling_r_state_init.restype = ctypes.c_int
        lib.inkling_r_state_destroy.argtypes = [ctypes.POINTER(RState)]
        shared_state = RState()
        if (
            lib.inkling_r_state_init(
                ctypes.byref(shared_state),
                layout.cache_slots,
                layout.recurrent_elements_per_slot,
                1,
            )
            != 0
        ):
            raise ValueError("cross-pass recurrent-state allocation failed")
        try:
            pass_results = [
                verify_pass(
                    p, args.evidence_dir, args.model, args.library, catalog, metadata, shared_state
                )
                for p in range(3)
            ]
        finally:
            lib.inkling_r_state_destroy(ctypes.byref(shared_state))
    else:
        pass_results = [
            verify_pass(p, args.evidence_dir, args.model, args.library, catalog, metadata)
            for p in range(3)
        ]
    result = {
        "schema": "llm.asm.inkling-shared-convolution-visit-validation",
        "schema_version": 1,
        "model_sha256": MODEL_SHA256,
        "one_state_allocation_across_passes": args.cross_pass_shared_state,
        "visits": pass_results,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    mode = (
        "one state allocation across"
        if args.cross_pass_shared_state
        else "isolated state allocations for"
    )
    print(f"PASS: all four convolution roles validated in {mode} layer 11 passes 0, 1, 2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
