#!/usr/bin/env python3
"""Validate a captured model-backed Inkling static convolution transition."""

from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import json
import math
import struct
from pathlib import Path

from bench_helpers import f32
from inkling_graph_plan import build_visit_plan
from inkling_loop_reference import InklingLoopConfig
from inkling_state_layout import build_conv_state_slices, build_state_layout
from inkling_tensor_views import VerifiedTensorPayloads
from verify_inkling_q5_k_full_projection import load_catalog

ROOT = Path(__file__).resolve().parents[1]
MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
INVENTORY = ROOT / "docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"
TRACE_FIELDS = {
    "format",
    "prompt",
    "prompt_token_count",
    "weight_name",
    "weight_type",
    "weight_ne",
    "physical_layer",
    "pass_index",
    "state_slot",
    "channel_offset",
    "channels",
    "history_len",
    "token_count",
    "history_hex",
    "current_hex",
    "kernel_hex",
    "convolution_hex",
}


class RState(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_float)),
        ("slots", ctypes.c_size_t),
        ("elements_per_slot", ctypes.c_size_t),
        ("rows_per_slot", ctypes.c_size_t),
        ("total_elements", ctypes.c_size_t),
    ]


class ConvSlice(ctypes.Structure):
    _fields_ = [
        ("role", ctypes.c_int),
        ("kv_channels", ctypes.c_size_t),
        ("embedding_channels", ctypes.c_size_t),
        ("channel_offset", ctypes.c_size_t),
        ("channel_count", ctypes.c_size_t),
        ("history_len", ctypes.c_size_t),
    ]


class ConvVisit(ctypes.Structure):
    _fields_ = [
        ("physical_layers", ctypes.c_size_t),
        ("loop_start", ctypes.c_size_t),
        ("loop_end", ctypes.c_size_t),
        ("passes", ctypes.c_size_t),
        ("physical_layer", ctypes.c_size_t),
        ("pass_index", ctypes.c_size_t),
        ("state_slot", ctypes.c_size_t),
        ("full_attention", ctypes.c_int),
        ("slice", ConvSlice),
    ]


CONV_ROLES = {"attn_k": 1, "attn_v": 2, "attn_post": 3, "ffn_post": 4}


def parse_trace(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        lines = stream.read().splitlines()
    for line in lines:
        key, separator, value = line.partition("\t")
        if not separator or key in result:
            raise ValueError("trace contains a malformed or duplicate field")
        result[key] = value
    if set(result) != TRACE_FIELDS or result["format"] != "inkling-static-conv-trace-v1":
        raise ValueError("trace fields or format differ from the pinned schema")
    return result


def values(record: dict[str, str], key: str) -> list[float]:
    try:
        return [float.fromhex(part) for part in record[key].split(",")]
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{key} contains invalid hexadecimal float data") from exc


def validate_binding(record: dict[str, str], catalog=None):
    catalog = catalog or load_catalog()
    view = catalog.get(record["weight_name"])
    parts = view.name.split(".")
    if (
        len(parts) != 4
        or parts[0] != "blk"
        or not parts[1].isdecimal()
        or not parts[2].endswith("_conv")
        or parts[3] != "weight"
        or view.ggml_type_name != "F32"
        or view.rank != 2
    ):
        raise ValueError("captured convolution descriptor differs from the pinned tensor catalog")
    if (
        int(record["weight_type"]) != view.ggml_type_id
        or tuple(map(int, record["weight_ne"].split(","))) != view.shape
    ):
        raise ValueError("captured GGML descriptor differs from the validated tensor view")
    metadata = json.loads(INVENTORY.read_text())["metadata"]
    config = InklingLoopConfig.from_gguf_metadata(metadata)
    visits = build_visit_plan(catalog, config)
    visit = next(
        (
            item
            for item in visits
            if item.physical_layer == int(record["physical_layer"])
            and item.pass_index == int(record["pass_index"])
        ),
        None,
    )
    if visit is None or visit.state_slot != int(record["state_slot"]):
        raise ValueError("captured physical-layer visit/state-slot binding is invalid")
    state_slice = next(
        (
            item
            for item in build_conv_state_slices(metadata, catalog)
            if item.tensor_name == view.name
        ),
        None,
    )
    if state_slice is None or int(record["channel_offset"]) != state_slice.channel_offset:
        raise ValueError(
            "captured recurrent channel offset differs from the metadata-derived convolution slice"
        )
    if view.name not in visit.tensor_names:
        raise ValueError("selected convolution tensor is not bound to the captured physical layer")
    layout = build_state_layout(metadata, visits)
    if (
        int(record["channels"]) != view.shape[1]
        or int(record["history_len"]) != view.shape[0] - 1
        or int(record["token_count"]) != int(record["prompt_token_count"])
        or int(record["channel_offset"]) + int(record["channels"]) > layout.max_shortconv_channels
    ):
        raise ValueError("captured convolution dimensions exceed validated state layout")
    return catalog, view, visit, layout, state_slice


def verify(
    trace_path: Path,
    model: Path,
    library_path: Path,
    current_override: list[float] | None = None,
    comparison_tolerance: float = 1e-5,
    output_reference: list[float] | None = None,
    output_reference_tolerance: float = 0.005,
) -> dict:
    record = parse_trace(trace_path)
    catalog, view, visit, layout, state_slice = validate_binding(record)
    channels = int(record["channels"])
    history_len = int(record["history_len"])
    token_count = int(record["token_count"])
    history = values(record, "history_hex")
    current = values(record, "current_hex") if current_override is None else current_override
    kernel = values(record, "kernel_hex")
    upstream_conv = values(record, "convolution_hex")
    if (
        len(history) != channels * history_len
        or len(current) != token_count * channels
        or len(kernel) != channels * (history_len + 1)
        or len(upstream_conv) != token_count * channels
    ):
        raise ValueError("captured tensor payload lengths differ from validated dimensions")
    kernel_bytes = struct.pack(f"<{len(kernel)}f", *kernel)
    if len(kernel_bytes) != view.byte_size:
        raise ValueError("captured filter byte count differs from the validated tensor view")
    with VerifiedTensorPayloads(catalog, model) as reader:
        if reader.source_sha256 != MODEL_SHA256:
            raise ValueError("source GGUF hash differs from the pinned IQ3_S artifact")
        source_kernel = reader.read_range(view.name, 0, view.byte_size)
        if source_kernel != kernel_bytes:
            raise ValueError(
                "upstream callback filter bytes differ from the pinned GGUF tensor range"
            )

    lib = ctypes.CDLL(str(library_path))
    lib.inkling_r_state_init.argtypes = [
        ctypes.POINTER(RState),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    lib.inkling_r_state_init.restype = ctypes.c_int
    lib.inkling_r_state_destroy.argtypes = [ctypes.POINTER(RState)]
    lib.inkling_r_state_clear_slot.argtypes = [ctypes.POINTER(RState), ctypes.c_size_t]
    lib.inkling_r_state_clear_slot.restype = ctypes.c_int
    lib.inkling_conv_apply.argtypes = (
        [ctypes.POINTER(RState)]
        + [ctypes.c_size_t] * 7
        + [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    )
    lib.inkling_conv_apply.restype = ctypes.c_int
    lib.inkling_conv_slice_init.argtypes = [ctypes.POINTER(ConvSlice), ctypes.c_int] + [  # type: ignore[assignment]
        ctypes.c_size_t
    ] * 3
    lib.inkling_conv_slice_init.restype = ctypes.c_int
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
    metadata = json.loads(INVENTORY.read_text())["metadata"]
    layer = visit.physical_layer
    kv_heads = metadata["inkling2_loop.attention.head_count_kv"]
    key_lengths = metadata["inkling2_loop.attention.key_length"]
    kv_channels = (kv_heads[layer] if isinstance(kv_heads, list) else kv_heads) * (
        key_lengths[layer] if isinstance(key_lengths, list) else key_lengths
    )
    config = InklingLoopConfig.from_gguf_metadata(metadata)
    full_attention = not metadata["inkling2_loop.attention.sliding_window_pattern"][layer]
    visit_descriptor = ConvVisit()
    if (
        lib.inkling_conv_visit_init(
            ctypes.byref(visit_descriptor),
            config.physical_layers,
            config.loop_start,
            config.loop_end,
            config.passes,
            visit.physical_layer,
            visit.pass_index,
            visit.state_slot,
            int(full_attention),
            CONV_ROLES[state_slice.operation],
            kv_channels,
            metadata["inkling2_loop.embedding_length"],
            history_len,
        )
        != 0
    ):
        raise ValueError("C convolution visit descriptor rejected the validated graph visit")
    if (
        visit_descriptor.slice.channel_offset != state_slice.channel_offset
        or visit_descriptor.slice.channel_count != state_slice.channel_count
        or visit_descriptor.slice.history_len != history_len
        or visit_descriptor.state_slot != visit.state_slot
    ):
        raise ValueError("C role/visit-bound descriptor differs from metadata planning")
    state = RState()
    if (
        lib.inkling_r_state_init(
            ctypes.byref(state), layout.cache_slots, layout.recurrent_elements_per_slot, 1
        )
        != 0
    ):
        raise ValueError("checked recurrent-state allocation failed")
    result = {"status": "not-complete"}
    try:
        row_offset = (
            visit.state_slot * layout.recurrent_elements_per_slot * ctypes.sizeof(ctypes.c_float)
        )
        row = ctypes.cast(
            ctypes.addressof(state.data.contents) + row_offset, ctypes.POINTER(ctypes.c_float)
        )
        offset = int(record["channel_offset"])
        for index in range(layout.recurrent_elements_per_slot):
            row[index] = 123.25
        for i, value in enumerate(history):
            row[offset * history_len + i] = value
        current_buf = (ctypes.c_float * len(current))(*current)
        kernel_buf = (ctypes.c_float * len(kernel))(*kernel)
        output_buf = (ctypes.c_float * len(current))()
        code = lib.inkling_conv_apply_visit(
            ctypes.byref(state),
            ctypes.byref(visit_descriptor),
            0,
            token_count,
            1,
            current_buf,
            kernel_buf,
            None,
            output_buf,
        )
        if code != 0:
            raise ValueError(f"scalar convolution rejected captured tensors ({code})")
        actual = list(output_buf)
        output_reference_max_error = None
        if output_reference is not None:
            if len(output_reference) != len(actual):
                raise ValueError("output reference length differs from convolution output")
            output_reference_max_error = max(
                (abs(a - b) for a, b in zip(actual, output_reference, strict=False)), default=0.0
            )
            if output_reference_max_error > output_reference_tolerance:
                raise ValueError(
                    f"convolution output differs from captured ffn_out "
                    f"{output_reference_max_error:.8g} > {output_reference_tolerance}"
                )
        scale = f32(1.0 / math.sqrt((history_len + 1) + 1))
        if current_override is None:
            expected = [
                f32(f32(cur + conv) * scale)
                for cur, conv in zip(current, upstream_conv, strict=False)
            ]
            comparison_reference = "pinned upstream convolution and residual"
        else:
            from inkling_conv_reference import causal_conv1d_trace

            expected = [0.0] * len(current)
            taps = history_len + 1
            for channel in range(channels):
                channel_history = history[channel * history_len : (channel + 1) * history_len]
                channel_current = [
                    current[token * channels + channel] for token in range(token_count)
                ]
                channel_kernel = kernel[channel * taps : (channel + 1) * taps]
                reference = causal_conv1d_trace(channel_history, channel_current, channel_kernel)
                for token, value in enumerate(reference["output"]):
                    expected[token * channels + channel] = value
            comparison_reference = "independent scalar causal-convolution reference"
        errors = [abs(a - e) for a, e in zip(actual, expected, strict=False)]
        maximum_error = max(errors, default=0.0)
        tolerance = comparison_tolerance
        if maximum_error > tolerance:
            raise ValueError(f"model-backed convolution mismatch {maximum_error:.8g} > {tolerance}")
        expected_tail = []
        for channel in range(channels):
            for time in range(token_count - history_len, token_count):
                expected_tail.append(current[time * channels + channel])
        actual_tail = [row[offset * history_len + i] for i in range(channels * history_len)]
        if actual_tail != expected_tail:
            raise ValueError("updated recurrent history differs from the captured sequence tail")
        slice_begin = offset * history_len
        slice_end = (offset + channels) * history_len
        if any(
            row[index] != 123.25
            for index in range(layout.recurrent_elements_per_slot)
            if not slice_begin <= index < slice_end
        ):
            raise ValueError(
                "convolution transition modified state outside its derived channel slice"
            )

        split = token_count // 2
        if split == 0 or split == token_count:
            raise ValueError("captured token batch cannot be divided into two transitions")

        def seed_initial_state() -> None:
            if lib.inkling_r_state_clear_slot(ctypes.byref(state), visit.state_slot) != 0:
                raise ValueError("failed to reset the selected visit state slot")
            for index in range(layout.recurrent_elements_per_slot):
                row[index] = 123.25
            for history_index, value in enumerate(history):
                row[offset * history_len + history_index] = value

        def apply_chunk(start: int, end: int) -> list[float]:
            chunk_current = current[start * channels : end * channels]
            current_chunk = (ctypes.c_float * len(chunk_current))(*chunk_current)
            chunk_output = (ctypes.c_float * len(chunk_current))()
            code = lib.inkling_conv_apply_visit(
                ctypes.byref(state),
                ctypes.byref(visit_descriptor),
                0,
                end - start,
                1,
                current_chunk,
                kernel_buf,
                None,
                chunk_output,
            )
            if code != 0:
                raise ValueError(f"role-bound convolution rejected token chunk ({code})")
            return list(chunk_output)

        seed_initial_state()
        chunked_actual = apply_chunk(0, split) + apply_chunk(split, token_count)
        if chunked_actual != actual:
            raise ValueError("two consecutive model-backed token chunks differ from one batch")
        chunked_tail = [row[offset * history_len + i] for i in range(channels * history_len)]
        if chunked_tail != expected_tail:
            raise ValueError(
                "chunked transitions do not preserve token-to-token history continuity"
            )
        seed_initial_state()
        replay_actual = apply_chunk(0, token_count)
        if replay_actual != actual:
            raise ValueError("reset and replay changed model-backed convolution outputs")
        other_slots_unchanged = all(
            state.data[slot * layout.recurrent_elements_per_slot + index] == 0.0
            for slot in range(layout.cache_slots)
            if slot != visit.state_slot
            for index in range(layout.recurrent_elements_per_slot)
        )
        if not other_slots_unchanged:
            raise ValueError("convolution visit modified a different graph state slot")
        if any(
            row[index] != 123.25
            for index in range(layout.recurrent_elements_per_slot)
            if not slice_begin <= index < slice_end
        ):
            raise ValueError("reset/replay modified recurrent state outside the selected slice")
        result = {
            "schema": "llm.asm.inkling-static-convolution-validation",
            "schema_version": 1,  # type: ignore[dict-item]
            "model_sha256": catalog.source["sha256"],
            "tensor": {  # type: ignore[dict-item]
                "name": view.name,
                "type": view.ggml_type_name,
                "shape_gguf_order": list(view.shape),
                "byte_size": view.byte_size,
                "payload_sha256": hashlib.sha256(source_kernel).hexdigest(),
            },
            "visit": {  # type: ignore[dict-item]
                "physical_layer": visit.physical_layer,
                "pass_index": visit.pass_index,
                "state_slot": visit.state_slot,
                "channel_offset": offset,
                "planner_role": state_slice.operation,
                "channel_end": state_slice.channel_end,
            },
            "prompt": record["prompt"],
            "prompt_token_count": int(record["prompt_token_count"]),  # type: ignore[dict-item]
            "tokens_captured": token_count,  # type: ignore[dict-item]
            "channels": channels,  # type: ignore[dict-item]
            "history_len": history_len,  # type: ignore[dict-item]
            "source_kernel_bytes_match": True,  # type: ignore[dict-item]
            **(
                {"scalar_vs_upstream_convolution_residual_max_abs_error": maximum_error}  # type: ignore[dict-item]
                if current_override is None
                else {"scalar_vs_independent_reference_max_abs_error": maximum_error}  # type: ignore[dict-item]
            ),
            "comparison_reference": comparison_reference,
            **(
                {
                    "captured_ffn_out_max_abs_error": output_reference_max_error,  # type: ignore[dict-item]
                    "captured_ffn_out_tolerance": output_reference_tolerance,  # type: ignore[dict-item]
                }
                if output_reference is not None
                else {}
            ),
            "tolerance": tolerance,  # type: ignore[dict-item]
            "updated_history_matches_source_tail": True,  # type: ignore[dict-item]
            "state_outside_selected_slice_unchanged": True,  # type: ignore[dict-item]
            "bulk_and_two_chunk_outputs_exact": True,  # type: ignore[dict-item]
            "chunked_history_matches_source_tail": True,  # type: ignore[dict-item]
            "reset_replay_outputs_exact": True,  # type: ignore[dict-item]
            "nonselected_graph_state_slots_unchanged": other_slots_unchanged,  # type: ignore[dict-item]
            "role_bound_c_dispatch": True,  # type: ignore[dict-item]
            "graph_visit_bound_c_dispatch": True,  # type: ignore[dict-item]
            "checked_state_slots": layout.cache_slots,
            "whole_model_inference_or_performance_claim": False,  # type: ignore[dict-item]
        }
        return result
    finally:
        lib.inkling_r_state_destroy(ctypes.byref(state))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.trace, args.model, args.library)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: {result['tensor']['name']} {result['tokens_captured']} tokens, "
        f"max residual error {result['scalar_vs_upstream_convolution_residual_max_abs_error']:.7g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
