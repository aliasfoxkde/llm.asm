#!/usr/bin/env python3
"""Verify a captured full-attention dynamic Inkling convolution."""

from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import json
import math
import struct
from pathlib import Path

from inkling_graph_plan import build_visit_plan
from inkling_loop_reference import InklingLoopConfig
from inkling_state_layout import build_conv_state_slices, build_state_layout
from inkling_tensor_views import VerifiedTensorPayloads
from verify_inkling_q5_k_full_projection import load_catalog

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"
MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
FIELDS = {
    "format",
    "prompt",
    "prompt_token_count",
    "static_name",
    "static_type",
    "static_ne",
    "dynamic_name",
    "dynamic_type",
    "dynamic_ne",
    "physical_layer",
    "pass_index",
    "state_slot",
    "channel_offset",
    "heads",
    "channels",
    "history_len",
    "token_count",
    "dynamic_weight_bytes_hex",
    "history_hex",
    "current_hex",
    "kernel_hex",
    "convolution_hex",
    "dynamic_input_hex",
    "dynamic_hex",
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


def parse_trace(path: Path) -> dict[str, str]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        lines = stream.read().splitlines()
    record: dict[str, str] = {}
    for line in lines:
        key, separator, value = line.partition("\t")
        if not separator or key in record:
            raise ValueError("dynamic trace contains malformed or duplicate fields")
        record[key] = value
    if set(record) != FIELDS or record["format"] != "inkling-dynamic-conv-trace-v1":
        raise ValueError("dynamic trace fields or format differ from the pinned schema")
    return record


def floats(record: dict[str, str], key: str) -> list[float]:
    try:
        return [float.fromhex(part) for part in record[key].split(",")]
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{key} contains invalid hexadecimal floats") from exc


def validate_binding(record: dict[str, str], catalog=None, variant: str = "K"):
    catalog = catalog or load_catalog()
    layer = int(record["physical_layer"])
    if not 0 <= layer < 24:
        raise ValueError("captured physical layer is outside the pinned model")
    expected_static = f"blk.{layer}.attn_{variant.lower()}_conv.weight"
    expected_dynamic = f"blk.{layer}.attn_{variant.lower()}_conv_proj.weight"
    static = catalog.get(record["static_name"])
    dynamic = catalog.get(record["dynamic_name"])
    metadata = json.loads(INVENTORY.read_text())["metadata"]
    heads_values = metadata["inkling2_loop.attention.head_count_kv"]
    heads = heads_values[layer] if isinstance(heads_values, list) else heads_values
    key_length_values = metadata["inkling2_loop.attention.key_length"]
    key_length = (
        key_length_values[layer] if isinstance(key_length_values, list) else key_length_values
    )
    cache_length = metadata["inkling2_loop.shortconv.l_cache"]
    embedding = metadata["inkling2_loop.embedding_length"]
    if (
        static.name != expected_static
        or static.shape != (cache_length, heads * key_length)
        or static.ggml_type_name != "F32"
        or dynamic.name != expected_dynamic
        or dynamic.shape != (embedding, cache_length * heads)
        or dynamic.ggml_type_name != "BF16"
    ):
        raise ValueError("static/dynamic convolution descriptors differ from the layer metadata")
    if (
        int(record["static_type"]) != static.ggml_type_id
        or tuple(map(int, record["static_ne"].split(","))) != static.shape
        or int(record["dynamic_type"]) != dynamic.ggml_type_id
        or tuple(map(int, record["dynamic_ne"].split(","))) != dynamic.shape
    ):
        raise ValueError("captured GGML types/shapes differ from the validated tensor views")
    if metadata["inkling2_loop.attention.sliding_window_pattern"][layer]:
        raise ValueError("selected physical layer is not full attention")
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
        raise ValueError("captured full-attention visit/state-slot binding is invalid")
    if static.name not in visit.tensor_names or dynamic.name not in visit.tensor_names:
        raise ValueError("captured convolution tensors are not bound to the same physical visit")
    state_slice = next(
        (
            item
            for item in build_conv_state_slices(metadata, catalog)
            if item.tensor_name == static.name
        ),
        None,
    )
    if state_slice is None or state_slice.dynamic_tensor_name != dynamic.name:
        raise ValueError("static and dynamic tensors do not share a validated state slice")
    if int(record["heads"]) != heads or int(record["channels"]) != heads * key_length:
        raise ValueError(
            "dynamic head count or channels differ from the full-attention model metadata"
        )
    layout = build_state_layout(metadata, visits)
    expected_offset = state_slice.channel_offset
    if (
        int(record["channel_offset"]) != expected_offset
        or int(record["history_len"]) != static.shape[0] - 1
        or int(record["token_count"]) != int(record["prompt_token_count"])
        or int(record["channels"]) > layout.max_shortconv_channels
    ):
        raise ValueError("dynamic convolution dimensions/offset differ from recurrent state layout")
    return catalog, static, dynamic, visit, layout, state_slice


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def source_equation(
    current: list[float],
    history: list[float],
    upstream_conv: list[float],
    taps: list[float],
    channels: int,
    history_len: int,
    heads: int,
    tokens: int,
) -> list[float]:
    width = history_len + 1
    channels_per_head = channels // heads
    inverse_scale = f32(1.0 / math.sqrt(2 * width + 1))
    result = []
    for token in range(tokens):
        for channel in range(channels):
            value = upstream_conv[token * channels + channel]
            head = channel // channels_per_head
            for lag in range(width):
                source = token + history_len - lag
                sample = (
                    history[channel * history_len + source]
                    if source < history_len
                    else current[(source - history_len) * channels + channel]
                )
                tap = taps[(token * heads + head) * width + lag]
                value = f32(value + f32(sample * tap))
            result.append(f32(f32(current[token * channels + channel] + value) * inverse_scale))
    return result


def verify(trace_path: Path, model: Path, library_path: Path, variant: str = "K") -> dict:
    record = parse_trace(trace_path)
    catalog, static_view, dynamic_view, visit, layout, state_slice = validate_binding(
        record, variant=variant
    )
    channels, history_len = int(record["channels"]), int(record["history_len"])
    heads, tokens = int(record["heads"]), int(record["token_count"])
    history, current = floats(record, "history_hex"), floats(record, "current_hex")
    kernel, upstream_conv = floats(record, "kernel_hex"), floats(record, "convolution_hex")
    dynamic_input, taps = floats(record, "dynamic_input_hex"), floats(record, "dynamic_hex")
    dynamic_weight = bytes.fromhex(record["dynamic_weight_bytes_hex"])
    width = history_len + 1
    if (
        len(history) != channels * history_len
        or len(current) != tokens * channels
        or len(kernel) != channels * width
        or len(upstream_conv) != tokens * channels
        or len(dynamic_input) != tokens * dynamic_view.shape[0]
        or len(taps) != tokens * heads * width
        or len(dynamic_weight) != dynamic_view.byte_size
    ):
        raise ValueError("captured tensor payload lengths differ from validated descriptors")
    with VerifiedTensorPayloads(catalog, model) as reader:
        if reader.source_sha256 != MODEL_SHA256:
            raise ValueError("GGUF source hash differs from pinned IQ3_S model")
        raw_static = reader.read_range(static_view.name, 0, static_view.byte_size)
        raw_dynamic = reader.read_range(dynamic_view.name, 0, dynamic_view.byte_size)
        if raw_static != struct.pack(f"<{len(kernel)}f", *kernel):
            raise ValueError("captured static filter differs from its pinned GGUF range")
        if raw_dynamic != dynamic_weight:
            raise ValueError(
                "captured BF16 dynamic projection weight differs from its pinned GGUF range"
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
    kv_heads = metadata["inkling2_loop.attention.head_count_kv"]
    key_lengths = metadata["inkling2_loop.attention.key_length"]
    kv_channels = (kv_heads[visit.physical_layer] if isinstance(kv_heads, list) else kv_heads) * (
        key_lengths[visit.physical_layer] if isinstance(key_lengths, list) else key_lengths
    )
    config = InklingLoopConfig.from_gguf_metadata(metadata)
    visit_descriptor = ConvVisit()
    role = 1 if variant == "K" else 2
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
            1,
            role,
            kv_channels,
            metadata["inkling2_loop.embedding_length"],
            history_len,
        )
        != 0
    ):
        raise ValueError(
            "C dynamic convolution visit descriptor rejected the validated graph visit"
        )
    if (
        visit_descriptor.slice.channel_offset != state_slice.channel_offset
        or visit_descriptor.slice.channel_count != state_slice.channel_count
        or visit_descriptor.slice.history_len != history_len
        or visit_descriptor.state_slot != visit.state_slot
    ):
        raise ValueError("C dynamic role/visit-bound descriptor differs from metadata planning")
    state = RState()
    if (
        lib.inkling_r_state_init(
            ctypes.byref(state), layout.cache_slots, layout.recurrent_elements_per_slot, 1
        )
        != 0
    ):
        raise ValueError("checked recurrent state allocation failed")
    try:
        row_offset = (
            visit.state_slot * layout.recurrent_elements_per_slot * ctypes.sizeof(ctypes.c_float)
        )
        row = ctypes.cast(
            ctypes.addressof(state.data.contents) + row_offset, ctypes.POINTER(ctypes.c_float)
        )
        for index in range(layout.recurrent_elements_per_slot):
            row[index] = 123.25
        for index, value in enumerate(history):
            row[int(record["channel_offset"]) * history_len + index] = value
        current_buf = (ctypes.c_float * len(current))(*current)
        kernel_buf = (ctypes.c_float * len(kernel))(*kernel)
        taps_buf = (ctypes.c_float * len(taps))(*taps)
        output_buf = (ctypes.c_float * len(current))()
        offset = int(record["channel_offset"])
        code = lib.inkling_conv_apply_visit(
            ctypes.byref(state),
            ctypes.byref(visit_descriptor),
            0,
            tokens,
            heads,
            current_buf,
            kernel_buf,
            taps_buf,
            output_buf,
        )
        if code != 0:
            raise ValueError(f"scalar dynamic convolution rejected capture ({code})")
        expected = source_equation(
            current, history, upstream_conv, taps, channels, history_len, heads, tokens
        )
        errors = [abs(float(actual) - reference) for actual, reference in zip(output_buf, expected)]
        maximum_error = max(errors, default=0.0)
        tolerance = 2e-5
        if maximum_error > tolerance:
            raise ValueError(
                f"dynamic scalar/source equation error {maximum_error:.8g} > {tolerance}"
            )
        expected_tail = [
            current[token * channels + channel]
            for channel in range(channels)
            for token in range(tokens - history_len, tokens)
        ]
        actual_tail = [row[offset * history_len + index] for index in range(channels * history_len)]
        if actual_tail != expected_tail:
            raise ValueError("updated recurrent state differs from the captured token tail")
        selected_start = offset * history_len
        selected_end = selected_start + channels * history_len
        outside_selected_slice_unchanged = all(
            row[index] == 123.25
            for index in range(layout.recurrent_elements_per_slot)
            if not selected_start <= index < selected_end
        )
        if not outside_selected_slice_unchanged:
            raise ValueError(
                "dynamic convolution modified recurrent state outside its planned slice"
            )
        split = tokens // 2
        if split == 0 or split == tokens:
            raise ValueError("captured token batch cannot be divided into two transitions")

        def seed_initial_state() -> None:
            if lib.inkling_r_state_clear_slot(ctypes.byref(state), visit.state_slot) != 0:
                raise ValueError("failed to reset the selected dynamic visit state slot")
            for index in range(layout.recurrent_elements_per_slot):
                row[index] = 123.25
            for history_index, value in enumerate(history):
                row[offset * history_len + history_index] = value

        def apply_chunk(start: int, end: int) -> list[float]:
            current_chunk_values = current[start * channels : end * channels]
            taps_chunk_values = taps[start * heads * width : end * heads * width]
            current_chunk = (ctypes.c_float * len(current_chunk_values))(*current_chunk_values)
            taps_chunk = (ctypes.c_float * len(taps_chunk_values))(*taps_chunk_values)
            output_chunk = (ctypes.c_float * len(current_chunk_values))()
            code = lib.inkling_conv_apply_visit(
                ctypes.byref(state),
                ctypes.byref(visit_descriptor),
                0,
                end - start,
                heads,
                current_chunk,
                kernel_buf,
                taps_chunk,
                output_chunk,
            )
            if code != 0:
                raise ValueError(f"role-bound dynamic convolution rejected token chunk ({code})")
            return list(output_chunk)

        seed_initial_state()
        chunked_output = apply_chunk(0, split) + apply_chunk(split, tokens)
        if chunked_output != list(output_buf):
            raise ValueError("two consecutive dynamic token chunks differ from one batch")
        chunked_tail = [
            row[offset * history_len + index] for index in range(channels * history_len)
        ]
        if chunked_tail != expected_tail:
            raise ValueError("dynamic chunked transitions do not preserve sequence history")
        seed_initial_state()
        replay_output = apply_chunk(0, tokens)
        if replay_output != list(output_buf):
            raise ValueError("dynamic reset and replay changed convolution outputs")
        other_slots_unchanged = all(
            state.data[slot * layout.recurrent_elements_per_slot + index] == 0.0
            for slot in range(layout.cache_slots)
            if slot != visit.state_slot
            for index in range(layout.recurrent_elements_per_slot)
        )
        if not other_slots_unchanged:
            raise ValueError("dynamic convolution visit modified a different graph state slot")
        if not all(
            row[index] == 123.25
            for index in range(layout.recurrent_elements_per_slot)
            if not selected_start <= index < selected_end
        ):
            raise ValueError("dynamic reset/replay modified state outside the planned slice")
        return {
            "schema": "llm.asm.inkling-dynamic-convolution-validation",
            "schema_version": 1,
            "model_sha256": catalog.source["sha256"],
            "static_tensor": static_view.name,
            "static_tensor_payload_sha256": hashlib.sha256(raw_static).hexdigest(),
            "dynamic_projection_tensor": dynamic_view.name,
            "dynamic_projection_type": dynamic_view.ggml_type_name,
            "dynamic_projection_payload_sha256": hashlib.sha256(raw_dynamic).hexdigest(),
            "visit": {
                "physical_layer": visit.physical_layer,
                "pass_index": visit.pass_index,
                "state_slot": visit.state_slot,
                "channel_offset": offset,
                "planner_role": state_slice.operation,
            },
            "variant": variant,
            "channels": channels,
            "heads": heads,
            "tokens": tokens,
            "history_len": history_len,
            "upstream_static_conv_capture": True,
            "upstream_dynamic_projection_capture": True,
            "captured_projection_input_elements": len(dynamic_input),
            "scalar_vs_pinned_source_equation_max_abs_error": maximum_error,
            "tolerance": tolerance,
            "updated_history_matches_source_tail": True,
            "outside_selected_slice_unchanged": outside_selected_slice_unchanged,
            "bulk_and_two_chunk_outputs_exact": True,
            "chunked_history_matches_source_tail": True,
            "reset_replay_outputs_exact": True,
            "nonselected_graph_state_slots_unchanged": other_slots_unchanged,
            "role_bound_c_dispatch": True,
            "graph_visit_bound_c_dispatch": True,
            "whole_model_inference_or_performance_claim": False,
        }
    finally:
        lib.inkling_r_state_destroy(ctypes.byref(state))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("--variant", choices=("K", "V"), default="K")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.trace, args.model, args.library, args.variant)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: {result['static_tensor']} dynamic heads={result['heads']} tokens={result['tokens']}, "
        f"max error {result['scalar_vs_pinned_source_equation_max_abs_error']:.7g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
