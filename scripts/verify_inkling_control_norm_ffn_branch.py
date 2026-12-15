#!/usr/bin/env python3
"""Run computed C control/RMS/norm values directly through the C FFN branch."""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from audit_inkling_control_norm_join import audit as audit_control_norm
from inkling_router_runtime import validate_router_logits
from verify_inkling_control_projection_capture import (
    load_catalog_payloads,
)
from verify_inkling_control_projection_capture import (
    parse as parse_controller_projection,
)
from verify_inkling_ffn_branch_harness import sha256
from verify_inkling_ffn_branch_harness import validate as validate_ffn_branch
from verify_inkling_ffn_multivisit_mix import MODEL_SHA256, REVISION
from verify_inkling_ffn_multivisit_mix import parse as parse_mix
from verify_inkling_ffn_norm_capture import parse as parse_rms
from verify_inkling_ffn_norm_weight_capture import parse as parse_weight
from verify_inkling_ffn_residual import parse as parse_residual
from verify_inkling_token_embedding import compute_from_verified_model

CONTROL_TRACE_SHA256 = "790953c29a9f68d559b549919f3e74517f0d24ddf96f89ccbb6e6c88776b7635"
RMS_TRACE_SHA256 = "e5912b72b7e2a6abb15297d695c4d56b40f5ef5a053dd2b8deb18a815891c1ca"
WEIGHT_TRACE_SHA256 = "61ffd8c58dc276b0d037617042470892751977cb21759d9cde83b2901b06f359"
CONTROLLER_PROJECTION_SHA256 = "0e115b2a4aae7922f913033ddfc42b981092c07427ada3c7ff1252cb4ddb640c"
LOOP_MESSAGE_SHA256 = "ab9e24d9d2f0da08beb755e06b1629f483a2dabd842c9af1c5265c3cde7c93bf"
LOOP_MESSAGE_RAW_SHA256 = "fcd86cbcfd3cff2f14015c81ba0005b9afb6d7e76c779690311231f943559703"
MAIN_FFN_MIX_RAW_SHA256 = "764f959b72e0fb784019a5c5d9b9ebaf2bd376aba7001158c35d8c3cd42e0548"
LAYER5_RAW_OPERANDS_SHA256 = "58581906cc96fdee90ab163397b18e06c5391f849001002d17f8ab95f84443f9"
LAYER4_RAW_OPERANDS_SHA256 = "03750fa6120058a2b401bee1f712f9957b6e5b8b36cf59c750eee65a5bb3da95"
LAYER3_RAW_OPERANDS_SHA256 = "3ec608198f47bd1f9509f0248cd3f78d085535f6424f19158fdc31f1999eea09"
LAYER2_RAW_OPERANDS_SHA256 = "040ec9f4c59227a9012562c88fbaf5ed55f566b4af2fef26ead5f2d58734ec32"
LAYER1_RAW_OPERANDS_SHA256 = "fce6a2daad09858ececc7e011290b25494db233d5fbefce4d8db5b45944ba1eb"
LAYER0_RAW_OPERANDS_SHA256 = "60ba7642133a1a737877bde76ffe0171f5f47d66dc0005fca30c984d4b8e5f2a"
FFN_RESIDUAL_SHA256 = "6d0a02a4f7545f61ede92dbf8dc3ea968d5453ff776ca1c2a14aa8eec2ebfbd9"
ELEMENTS = 2304 * 8
EPSILON = 1e-6


def ptr(values: np.ndarray):
    return values.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def build_control_norm(directory: Path) -> ctypes.CDLL:
    root = Path(__file__).resolve().parents[1]
    library_path = directory / "libinkling_control_norm.so"
    gather_object = directory / "inkling_bf16_gather.o"
    subprocess.run(
        [
            "nasm",
            "-f",
            "elf64",
            "-Ishared/",
            str(root / "shared/inkling_bf16_gather.asm"),
            "-o",
            str(gather_object),
        ],
        cwd=root,
        check=True,
    )
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-ffp-contract=off",
            "-fno-tree-vectorize",
            "-march=x86-64",
            "-mno-avx",
            "-mno-avx2",
            "-mno-fma",
            "-mno-f16c",
            "-fPIC",
            str(gather_object),
            "-shared",
            str(root / "shared/inkling_control.c"),
            str(root / "shared/inkling_norm.c"),
            str(root / "shared/inkling_state_mix.c"),
            str(root / "shared/inkling_state_mix_avx2.c"),
            str(root / "shared/inkling_f32_matvec.c"),
            str(root / "shared/inkling_f32_matvec_avx2.c"),
            str(root / "shared/inkling_residual_add.c"),
            "-lm",
            "-o",
            str(library_path),
        ],
        check=True,
    )
    baseline_object = directory / "inkling_state_mix_baseline.o"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-ffp-contract=off",
            "-fno-tree-vectorize",
            "-march=x86-64",
            "-mno-avx",
            "-mno-avx2",
            "-mno-fma",
            "-mno-f16c",
            "-c",
            str(root / "shared/inkling_state_mix.c"),
            "-o",
            str(baseline_object),
        ],
        check=True,
    )
    subprocess.run(
        ["python3", str(root / "scripts/audit_isa.py"), "--no-avx", str(baseline_object)],
        check=True,
    )
    library = ctypes.CDLL(str(library_path))
    fptr = ctypes.POINTER(ctypes.c_float)
    library.inkling_control_apply.argtypes = [fptr, fptr, fptr, fptr, ctypes.c_uint64, fptr]
    library.inkling_control_apply.restype = ctypes.c_int
    library.inkling_rms_norm_apply.argtypes = [
        fptr,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_float,
        fptr,
    ]
    library.inkling_rms_norm_apply.restype = ctypes.c_int
    library.inkling_norm_weight_apply.argtypes = [
        fptr,
        fptr,
        ctypes.c_uint64,
        ctypes.c_uint64,
        fptr,
    ]
    library.inkling_norm_weight_apply.restype = ctypes.c_int
    library.inkling_state_mix_apply.argtypes = [
        fptr,
        fptr,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        fptr,
        fptr,
        fptr,
    ]
    library.inkling_state_mix_apply.restype = ctypes.c_int
    library.inkling_residual_add_f32.argtypes = [fptr, fptr, ctypes.c_uint64, fptr]
    library.inkling_residual_add_f32.restype = ctypes.c_int
    library.inkling_bf16_gather_rows.argtypes = [
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint64,
        fptr,
    ]
    library.inkling_bf16_gather_rows.restype = ctypes.c_int
    library.inkling_state_mix_apply_pairwise.argtypes = [
        fptr,
        fptr,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        fptr,
        fptr,
        fptr,
    ]
    library.inkling_state_mix_apply_pairwise.restype = ctypes.c_int
    library.inkling_f32_matvec_apply.argtypes = [
        fptr,
        fptr,
        ctypes.c_uint64,
        ctypes.c_uint64,
        fptr,
    ]
    library.inkling_f32_matvec_apply.restype = ctypes.c_int
    library.inkling_f32_matvec_avx2_available.restype = ctypes.c_int
    return library


def validate(
    model: Path,
    control_trace: Path,
    rms_trace: Path,
    weight_trace: Path,
    convolution_library: Path,
    normalized_trace: Path,
    gate_trace: Path,
    situ_trace: Path,
    down_trace: Path,
    aggregate_trace: Path,
    topk_trace: Path,
    convolution_traces: list[Path],
    controller_projection_trace: Path | None = None,
    loop_message_trace: Path | None = None,
    loop_message_raw_trace: Path | None = None,
    main_ffn_mix_raw_trace: Path | None = None,
    compute_current_raw_residual: bool = False,
    compute_initial_token_state: bool = False,
    compute_topk: bool = False,
    compute_router_logits: bool = False,
    compute_router_probabilities: bool = False,
    compute_router_bias: bool = False,
    compute_router_topk: bool = False,
    compute_router_gather: bool = False,
    compute_router_normalization: bool = False,
    router_logits_only: bool = False,
    layer5_raw_operands_trace: Path | None = None,
    layer4_raw_operands_trace: Path | None = None,
    layer3_raw_operands_trace: Path | None = None,
    layer2_raw_operands_trace: Path | None = None,
    layer1_raw_operands_trace: Path | None = None,
    layer0_raw_operands_trace: Path | None = None,
) -> dict:
    for path, expected in (
        (control_trace, CONTROL_TRACE_SHA256),
        (rms_trace, RMS_TRACE_SHA256),
        (weight_trace, WEIGHT_TRACE_SHA256),
    ):
        if sha256(path) != expected:
            raise ValueError(f"pinned controller/RMS trace hash mismatch: {path}")

    mix_meta, mix_visits = parse_mix(control_trace, "inkling-ffn-control-capture-v2")
    rms_meta, rms_visits = parse_rms(rms_trace, "inkling-ffn-norm-capture-v1")
    weight_meta, weight_visits = parse_weight(weight_trace, "inkling-ffn-norm-weight-capture-v1")
    if loop_message_trace and loop_message_raw_trace:
        raise ValueError("provide either normalized or raw loop-message trace, not both")
    message_trace = loop_message_raw_trace or loop_message_trace
    if loop_message_trace and sha256(loop_message_trace) != LOOP_MESSAGE_SHA256:
        raise ValueError("pinned loop-message sidecar hash mismatch")
    if loop_message_raw_trace and sha256(loop_message_raw_trace) != LOOP_MESSAGE_RAW_SHA256:
        raise ValueError("pinned raw loop-message sidecar hash mismatch")
    if main_ffn_mix_raw_trace and sha256(main_ffn_mix_raw_trace) != MAIN_FFN_MIX_RAW_SHA256:
        raise ValueError("pinned raw main FFN mix sidecar hash mismatch")
    if (
        layer5_raw_operands_trace
        and sha256(layer5_raw_operands_trace) != LAYER5_RAW_OPERANDS_SHA256
    ):
        raise ValueError("pinned layer-5 raw operand sidecar hash mismatch")
    if (
        layer4_raw_operands_trace
        and sha256(layer4_raw_operands_trace) != LAYER4_RAW_OPERANDS_SHA256
    ):
        raise ValueError("pinned layer-4 raw operand sidecar hash mismatch")
    if (
        layer3_raw_operands_trace
        and sha256(layer3_raw_operands_trace) != LAYER3_RAW_OPERANDS_SHA256
    ):
        raise ValueError("pinned layer-3 raw operand sidecar hash mismatch")
    if (
        layer2_raw_operands_trace
        and sha256(layer2_raw_operands_trace) != LAYER2_RAW_OPERANDS_SHA256
    ):
        raise ValueError("pinned layer-2 raw operand sidecar hash mismatch")
    if (
        layer1_raw_operands_trace
        and sha256(layer1_raw_operands_trace) != LAYER1_RAW_OPERANDS_SHA256
    ):
        raise ValueError("pinned layer-1 raw operand sidecar hash mismatch")
    if (
        layer0_raw_operands_trace
        and sha256(layer0_raw_operands_trace) != LAYER0_RAW_OPERANDS_SHA256
    ):
        raise ValueError("pinned layer-0 raw operand sidecar hash mismatch")
    if layer4_raw_operands_trace and not layer5_raw_operands_trace:
        raise ValueError("computed layer-4 state requires layer-5 reconstruction")
    if layer3_raw_operands_trace and not layer4_raw_operands_trace:
        raise ValueError("computed layer-3 state requires layer-4 reconstruction")
    if layer2_raw_operands_trace and not layer3_raw_operands_trace:
        raise ValueError("computed layer-2 state requires layer-3 reconstruction")
    if layer1_raw_operands_trace and not layer2_raw_operands_trace:
        raise ValueError("computed layer-1 state requires layer-2 reconstruction")
    if layer0_raw_operands_trace and not layer1_raw_operands_trace:
        raise ValueError("computed layer-0 state requires layer-1 reconstruction")
    if (
        compute_current_raw_residual or compute_initial_token_state or layer5_raw_operands_trace
    ) and not main_ffn_mix_raw_trace:
        raise ValueError("computed raw FFN states require the pinned raw FFN mix sidecar")
    residual_visits = {}
    if compute_current_raw_residual:
        root = Path(__file__).resolve().parents[1]
        residual_path = root / "docs/history/evidence/2026-12-05-p1-218-residual.tsv.gz"
        if sha256(residual_path) != FFN_RESIDUAL_SHA256:
            raise ValueError("pinned FFN residual trace hash mismatch")
        residual_meta, parsed_residual_visits = parse_residual(residual_path)
        residual_visits = {str(item["slot"]): item for item in parsed_residual_visits}
        if (
            residual_meta.get("source_revision") != REVISION
            or residual_meta.get("prompt_token_count") != "8"
            or set(residual_visits) != {"11", "29", "41"}
        ):
            raise ValueError("pinned FFN residual trace identity differs")
    if message_trace:
        message_meta, message_visits = parse_controller_projection(message_trace)
        expected_message_format = (
            "inkling-ffn-loop-message-raw-v1"
            if loop_message_raw_trace
            else "inkling-ffn-loop-message-v1"
        )
        if (
            message_meta.get("format") != expected_message_format
            or message_meta.get("source_revision") != REVISION
            or message_meta.get("prompt_token_count") != "8"
            or message_meta.get("state_slots") != "29,41"
            or set(message_visits) != {"29", "41"}
        ):
            raise ValueError("pinned loop-message sidecar identity differs")
    else:
        message_meta, message_visits = {}, {}
    if main_ffn_mix_raw_trace:
        main_mix_meta, main_mix_visits = parse_controller_projection(main_ffn_mix_raw_trace)
        if (
            main_mix_meta.get("format") != "inkling-ffn-main-mix-raw-v1"
            or main_mix_meta.get("source_revision") != REVISION
            or main_mix_meta.get("prompt_token_count") != "8"
            or main_mix_meta.get("state_slots") != "29,41"
            or set(main_mix_visits) != {"29", "41"}
        ):
            raise ValueError("raw main FFN mix sidecar identity differs")
    else:
        main_mix_meta, main_mix_visits = {}, {}
    if layer5_raw_operands_trace:
        layer5_meta, layer5_visits = parse_controller_projection(layer5_raw_operands_trace)
        if (
            layer5_meta.get("format") != "inkling-ffn-layer5-raw-operands-v1"
            or layer5_meta.get("source_revision") != REVISION
            or layer5_meta.get("prompt_token_count") != "8"
            or layer5_meta.get("state_slots") != "29,41"
            or set(layer5_visits) != {"29", "41"}
        ):
            raise ValueError("layer-5 raw operand sidecar identity differs")
    else:
        layer5_meta, layer5_visits = {}, {}
    if layer4_raw_operands_trace:
        layer4_meta, layer4_visits = parse_controller_projection(layer4_raw_operands_trace)
        if (
            layer4_meta.get("format") != "inkling-ffn-layer4-raw-operands-v1"
            or layer4_meta.get("source_revision") != REVISION
            or layer4_meta.get("prompt_token_count") != "8"
            or layer4_meta.get("state_slots") != "29,41"
            or set(layer4_visits) != {"29", "41"}
        ):
            raise ValueError("layer-4 raw operand sidecar identity differs")
    else:
        layer4_meta, layer4_visits = {}, {}
    if layer3_raw_operands_trace:
        layer3_meta, layer3_visits = parse_controller_projection(layer3_raw_operands_trace)
        if (
            layer3_meta.get("format") != "inkling-ffn-layer3-raw-operands-v1"
            or layer3_meta.get("source_revision") != REVISION
            or layer3_meta.get("prompt_token_count") != "8"
            or layer3_meta.get("state_slots") != "29,41"
            or set(layer3_visits) != {"29", "41"}
        ):
            raise ValueError("layer-3 raw operand sidecar identity differs")
    else:
        layer3_meta, layer3_visits = {}, {}
    if layer2_raw_operands_trace:
        layer2_meta, layer2_visits = parse_controller_projection(layer2_raw_operands_trace)
        if (
            layer2_meta.get("format") != "inkling-ffn-layer2-raw-operands-v1"
            or layer2_meta.get("source_revision") != REVISION
            or layer2_meta.get("prompt_token_count") != "8"
            or layer2_meta.get("state_slots") != "29,41"
            or set(layer2_visits) != {"29", "41"}
        ):
            raise ValueError("layer-2 raw operand sidecar identity differs")
    else:
        layer2_meta, layer2_visits = {}, {}
    if layer1_raw_operands_trace:
        layer1_meta, layer1_visits = parse_controller_projection(layer1_raw_operands_trace)
        if (
            layer1_meta.get("format") != "inkling-ffn-layer1-raw-operands-v1"
            or layer1_meta.get("source_revision") != REVISION
            or layer1_meta.get("prompt_token_count") != "8"
            or layer1_meta.get("state_slots") != "29,41"
            or set(layer1_visits) != {"29", "41"}
        ):
            raise ValueError("layer-1 raw operand sidecar identity differs")
    else:
        layer1_meta, layer1_visits = {}, {}
    if layer0_raw_operands_trace:
        layer0_meta, layer0_visits = parse_controller_projection(layer0_raw_operands_trace)
        if (
            layer0_meta.get("format") != "inkling-ffn-layer0-raw-operands-v1"
            or layer0_meta.get("source_revision") != REVISION
            or layer0_meta.get("prompt_token_count") != "8"
            or layer0_meta.get("state_slots") != "29,41"
            or set(layer0_visits) != {"29", "41"}
        ):
            raise ValueError("layer-0 raw operand sidecar identity differs")
    else:
        layer0_meta, layer0_visits = {}, {}
    for metadata in (mix_meta, rms_meta, weight_meta):
        if metadata.get("source_revision") != REVISION or metadata.get("prompt_token_count") != "8":
            raise ValueError("controller/RMS source or prompt mismatch")
    if (
        set(mix_visits) != {"29", "41"}
        or set(rms_visits) != {"11", "29", "41"}
        or set(weight_visits) != {"11", "29", "41"}
    ):
        raise ValueError("controller/RMS visit set mismatch")
    join = audit_control_norm(model, control_trace, rms_trace, model_identity_verified=True)
    controller_tensors = {
        "blk.11.ffn_norm.weight": (2304,),
        "blk.11.ffn_res_query.weight": (2304,),
    }
    if compute_router_logits:
        controller_tensors["blk.11.ffn_gate_inp.weight"] = (2304, 128)  # type: ignore[assignment]
    if compute_router_bias:
        controller_tensors["blk.11.exp_probs_b.bias"] = (128,)
    if controller_projection_trace:
        controller_tensors.update(
            {
                "blk.11.loop_ffn_ctrl_down.weight": (4608, 64),  # type: ignore[dict-item]
                "blk.11.loop_ffn_ctrl_gain.weight": (64, 2304),  # type: ignore[dict-item]
                "blk.11.loop_ffn_ctrl_forget.weight": (64, 2304),  # type: ignore[dict-item]
            }
        )
    if message_trace:
        controller_tensors["blk.11.loop_msg_query.weight"] = (2304, 4)  # type: ignore[assignment]
    catalog_tensors = load_catalog_payloads(model, controller_tensors)
    catalog_weight, weight_descriptor = catalog_tensors["blk.11.ffn_norm.weight"]
    catalog_query, query_descriptor = catalog_tensors["blk.11.ffn_res_query.weight"]
    if message_trace:
        loop_query_matrix, loop_query_descriptor = catalog_tensors["blk.11.loop_msg_query.weight"]
        loop_query = loop_query_matrix[3].copy()
    else:
        loop_query = loop_query_descriptor = None
    if controller_projection_trace:
        projection_meta, projection_visits = parse_controller_projection(
            controller_projection_trace
        )
        if (
            projection_meta.get("format") != "inkling-ffn-controller-projection-v1"
            or projection_meta.get("source_revision") != REVISION
            or projection_meta.get("prompt_token_count") != "8"
            or projection_meta.get("state_slots") != "29,41"
            or set(projection_visits) != {"29", "41"}
        ):
            raise ValueError("controller projection trace identity differs")
        if sha256(controller_projection_trace) != CONTROLLER_PROJECTION_SHA256:
            raise ValueError("controller projection trace hash mismatch")
        down_weights, down_descriptor = catalog_tensors["blk.11.loop_ffn_ctrl_down.weight"]
        gain_weights, gain_descriptor = catalog_tensors["blk.11.loop_ffn_ctrl_gain.weight"]
        forget_weights, forget_descriptor = catalog_tensors["blk.11.loop_ffn_ctrl_forget.weight"]
    else:
        projection_visits = {}
        down_weights = gain_weights = forget_weights = None
        down_descriptor = gain_descriptor = forget_descriptor = None

    overrides: dict[str, np.ndarray] = {}
    stage_results = []
    with tempfile.TemporaryDirectory(prefix="p1-269-control-norm-") as temp:
        lib = build_control_norm(Path(temp))
        initial_token_state = None
        if compute_initial_token_state:
            initial_token_state, _ = compute_from_verified_model(
                model,
                lib,
                lib,
                Path(__file__).resolve().parents[1] / "docs/history/evidence",
            )
            initial_token_state = np.ascontiguousarray(initial_token_state, dtype=np.float32)
        for slot in ("29", "41"):
            computed_layer4_bitwise = False
            computed_layer3_bitwise = False
            computed_layer2_bitwise = False
            computed_layer1_bitwise = False
            computed_layer0_bitwise = False
            visit = mix_visits[slot]
            scores = np.empty(8 * 3, dtype=np.float32)
            probabilities = np.empty_like(scores)
            mixed_cur = np.empty(ELEMENTS, dtype=np.float32)
            captured_query = visit["query"]["values"]
            if catalog_query.tobytes() != captured_query.tobytes():
                raise AssertionError(f"catalog query differs from captured query at slot {slot}")
            if main_ffn_mix_raw_trace:
                raw_roles = (
                    "block_last_raw_state",
                    "block_previous_raw_state",
                    "current_raw_state",
                )
                raw_states = []
                for role in raw_roles:
                    record = main_mix_visits[slot][role]
                    if (
                        record.get("type") != "f32"
                        or record.get("shape") != "2304,8,1,1"
                        or record.get("query_tensor") != "blk.11.ffn_res_query.weight"
                        or record.get("query_index") != "0"
                    ):
                        raise ValueError(f"raw main FFN mix lineage differs at slot {slot}: {role}")
                    raw_states.append(
                        np.fromiter(
                            (
                                float.fromhex(value)
                                for value in str(record["values_hex"]).split(",")
                            ),
                            dtype=np.float32,
                            count=8 * 2304,
                        ).reshape(8, 2304)
                    )
                if compute_current_raw_residual:
                    residual_roles = residual_visits[slot]["roles"]
                    prior = np.ascontiguousarray(
                        residual_roles["prior_l_out"]["values"], dtype=np.float32
                    ).reshape(-1)
                    attention = np.ascontiguousarray(
                        residual_roles["attn_out"]["values"], dtype=np.float32
                    ).reshape(-1)
                    computed_current = np.empty(ELEMENTS, dtype=np.float32)
                    status = lib.inkling_residual_add_f32(
                        ptr(prior), ptr(attention), ELEMENTS, ptr(computed_current)
                    )
                    if status:
                        raise ValueError(f"C raw FFN residual rejected slot {slot}: {status}")
                    if computed_current.tobytes() != raw_states[2].reshape(-1).tobytes():
                        raise AssertionError(
                            f"computed current raw FFN state differs at slot {slot}"
                        )
                    raw_states[2] = computed_current.reshape(8, 2304)
                if compute_initial_token_state:
                    if initial_token_state.tobytes() != raw_states[1].tobytes():  # type: ignore[union-attr]
                        raise AssertionError(f"computed initial token state differs at slot {slot}")
                    raw_states[1] = initial_token_state.copy()  # type: ignore[union-attr]
                if layer5_raw_operands_trace:
                    layer5_records = layer5_visits[slot]
                    contract = layer5_records.get("layer5_output_contract", {})
                    if (
                        contract.get("node_name") != "l_out-5"
                        or contract.get("op") != "ADD"
                        or contract.get("source0_name") != "ffn_inp-5"
                        or contract.get("source1_name") != "ffn_out-5"
                        or contract.get("ffn_input_source0_name") != "l_out-4"
                        or contract.get("ffn_input_source1_name") != "attn_out-5"
                    ):
                        raise ValueError(f"layer-5 source ancestry differs at slot {slot}")
                    layer5_arrays = []
                    for role, node, operation in (
                        ("prior_l_out", "l_out-4", "ADD"),
                        ("attention_output", "attn_out-5", "SCALE"),
                        ("ffn_output", "ffn_out-5", "SCALE"),
                    ):
                        record = layer5_records.get(role, {})
                        if (
                            record.get("node_name") != node
                            or record.get("op") != operation
                            or record.get("type") != "f32"
                            or record.get("shape") != "2304,8,1,1"
                        ):
                            raise ValueError(
                                f"layer-5 operand lineage differs at slot {slot}: {role}"
                            )
                        values = np.fromiter(
                            (
                                float.fromhex(value)
                                for value in str(record["values_hex"]).split(",")
                            ),
                            dtype=np.float32,
                            count=ELEMENTS,
                        )
                        if values.size != ELEMENTS or not np.isfinite(values).all():
                            raise ValueError(
                                f"invalid layer-5 operand values at slot {slot}: {role}"
                            )
                        layer5_arrays.append(values)
                    computed_layer4_bitwise = False
                    computed_layer3_bitwise = False
                    if layer4_raw_operands_trace:
                        layer4_records = layer4_visits[slot]
                        contract = layer4_records.get("layer4_output_contract", {})
                        if (
                            contract.get("node_name") != "l_out-4"
                            or contract.get("op") != "ADD"
                            or contract.get("type") != "f32"
                            or contract.get("shape") != "2304,8,1,1"
                            or contract.get("source0_name") != "ffn_inp-4"
                            or contract.get("source1_name") != "ffn_out-4"
                            or contract.get("ffn_input_source0_name") != "l_out-3"
                            or contract.get("ffn_input_source1_name") != "attn_out-4"
                        ):
                            raise ValueError(f"layer-4 source ancestry differs at slot {slot}")
                        layer4_arrays = []
                        for role, node, operation in (
                            ("prior_l_out", "l_out-3", "ADD"),
                            ("attention_output", "attn_out-4", "SCALE"),
                            ("ffn_output", "ffn_out-4", "SCALE"),
                        ):
                            record = layer4_records.get(role, {})
                            if (
                                record.get("node_name") != node
                                or record.get("op") != operation
                                or record.get("type") != "f32"
                                or record.get("shape") != "2304,8,1,1"
                            ):
                                raise ValueError(
                                    f"layer-4 operand lineage differs at slot {slot}: {role}"
                                )
                            values = np.fromiter(
                                (
                                    float.fromhex(value)
                                    for value in str(record["values_hex"]).split(",")
                                ),
                                dtype=np.float32,
                                count=ELEMENTS,
                            )
                            if values.size != ELEMENTS or not np.isfinite(values).all():
                                raise ValueError(
                                    f"invalid layer-4 operand values at slot {slot}: {role}"
                                )
                            layer4_arrays.append(values)
                        if layer3_raw_operands_trace:
                            layer3_records = layer3_visits[slot]
                            contract = layer3_records.get("layer3_output_contract", {})
                            if (
                                contract.get("node_name") != "l_out-3"
                                or contract.get("op") != "ADD"
                                or contract.get("type") != "f32"
                                or contract.get("shape") != "2304,8,1,1"
                                or contract.get("source0_name") != "ffn_inp-3"
                                or contract.get("source1_name") != "ffn_out-3"
                                or contract.get("ffn_input_source0_name") != "l_out-2"
                                or contract.get("ffn_input_source1_name") != "attn_out-3"
                            ):
                                raise ValueError(f"layer-3 source ancestry differs at slot {slot}")
                            layer3_arrays = []
                            for role, node, operation in (
                                ("prior_l_out", "l_out-2", "ADD"),
                                ("attention_output", "attn_out-3", "SCALE"),
                                ("ffn_output", "ffn_out-3", "SCALE"),
                            ):
                                record = layer3_records.get(role, {})
                                if (
                                    record.get("node_name") != node
                                    or record.get("op") != operation
                                    or record.get("type") != "f32"
                                    or record.get("shape") != "2304,8,1,1"
                                ):
                                    raise ValueError(
                                        f"layer-3 operand lineage differs at slot {slot}: {role}"
                                    )
                                values = np.fromiter(
                                    (
                                        float.fromhex(value)
                                        for value in str(record["values_hex"]).split(",")
                                    ),
                                    dtype=np.float32,
                                    count=ELEMENTS,
                                )
                                if values.size != ELEMENTS or not np.isfinite(values).all():
                                    raise ValueError(
                                        f"invalid layer-3 operand values at slot {slot}: {role}"
                                    )
                                layer3_arrays.append(values)
                        computed_layer2_bitwise = False
                        if layer2_raw_operands_trace:
                            layer2_records = layer2_visits[slot]
                            contract = layer2_records.get("layer2_output_contract", {})
                            if (
                                contract.get("node_name") != "l_out-2"
                                or contract.get("op") != "ADD"
                                or contract.get("type") != "f32"
                                or contract.get("shape") != "2304,8,1,1"
                                or contract.get("source0_name") != "ffn_inp-2"
                                or contract.get("source1_name") != "ffn_out-2"
                                or contract.get("ffn_input_source0_name") != "l_out-1"
                                or contract.get("ffn_input_source1_name") != "attn_out-2"
                            ):
                                raise ValueError(f"layer-2 source ancestry differs at slot {slot}")
                            layer2_arrays = []
                            for role, node, operation in (
                                ("prior_l_out", "l_out-1", "ADD"),
                                ("attention_output", "attn_out-2", "SCALE"),
                                ("ffn_output", "ffn_out-2", "SCALE"),
                            ):
                                record = layer2_records.get(role, {})
                                if (
                                    record.get("node_name") != node
                                    or record.get("op") != operation
                                    or record.get("type") != "f32"
                                    or record.get("shape") != "2304,8,1,1"
                                ):
                                    raise ValueError(
                                        f"layer-2 operand lineage differs at slot {slot}: {role}"
                                    )
                                values = np.fromiter(
                                    (
                                        float.fromhex(value)
                                        for value in str(record["values_hex"]).split(",")
                                    ),
                                    dtype=np.float32,
                                    count=ELEMENTS,
                                )
                                if values.size != ELEMENTS or not np.isfinite(values).all():
                                    raise ValueError(
                                        f"invalid layer-2 operand values at slot {slot}: {role}"
                                    )
                                layer2_arrays.append(values)
                            computed_layer1_bitwise = False
                            if layer1_raw_operands_trace:
                                layer1_records = layer1_visits[slot]
                                contract = layer1_records.get("layer1_output_contract", {})
                                if (
                                    contract.get("node_name") != "l_out-1"
                                    or contract.get("op") != "ADD"
                                    or contract.get("type") != "f32"
                                    or contract.get("shape") != "2304,8,1,1"
                                    or contract.get("source0_name") != "ffn_inp-1"
                                    or contract.get("source1_name") != "ffn_out-1"
                                    or contract.get("ffn_input_source0_name") != "l_out-0"
                                    or contract.get("ffn_input_source1_name") != "attn_out-1"
                                ):
                                    raise ValueError(
                                        f"layer-1 source ancestry differs at slot {slot}"
                                    )
                                layer1_arrays = []
                                for role, node, operation in (
                                    ("prior_l_out", "l_out-0", "ADD"),
                                    ("attention_output", "attn_out-1", "SCALE"),
                                    ("ffn_output", "ffn_out-1", "SCALE"),
                                ):
                                    record = layer1_records.get(role, {})
                                    if (
                                        record.get("node_name") != node
                                        or record.get("op") != operation
                                        or record.get("type") != "f32"
                                        or record.get("shape") != "2304,8,1,1"
                                    ):
                                        raise ValueError(
                                            f"layer-1 operand lineage differs at slot {slot}: {role}"
                                        )
                                    values = np.fromiter(
                                        (
                                            float.fromhex(value)
                                            for value in str(record["values_hex"]).split(",")
                                        ),
                                        dtype=np.float32,
                                        count=ELEMENTS,
                                    )
                                    if values.size != ELEMENTS or not np.isfinite(values).all():
                                        raise ValueError(
                                            f"invalid layer-1 operand values at slot {slot}: {role}"
                                        )
                                    layer1_arrays.append(values)
                            if layer0_raw_operands_trace:
                                layer0_records = layer0_visits[slot]
                                contract = layer0_records.get("layer0_output_contract", {})
                                if (
                                    contract.get("node_name") != "l_out-0"
                                    or contract.get("op") != "ADD"
                                    or contract.get("type") != "f32"
                                    or contract.get("shape") != "2304,8,1,1"
                                    or contract.get("source0_name") != "ffn_inp-0"
                                    or contract.get("source1_name") != "ffn_out-0"
                                ):
                                    raise ValueError(
                                        f"layer-0 source ancestry differs at slot {slot}"
                                    )
                                layer0_arrays = []
                                for role, node in (
                                    ("ffn_input", "ffn_inp-0"),
                                    ("ffn_output", "ffn_out-0"),
                                ):
                                    record = layer0_records.get(role, {})
                                    if (
                                        record.get("node_name") != node
                                        or record.get("op") != "SCALE"
                                        or record.get("type") != "f32"
                                        or record.get("shape") != "2304,8,1,1"
                                    ):
                                        raise ValueError(
                                            f"layer-0 operand lineage differs at slot {slot}: {role}"
                                        )
                                    values = np.fromiter(
                                        (
                                            float.fromhex(value)
                                            for value in str(record["values_hex"]).split(",")
                                        ),
                                        dtype=np.float32,
                                        count=ELEMENTS,
                                    )
                                    if values.size != ELEMENTS or not np.isfinite(values).all():
                                        raise ValueError(
                                            f"invalid layer-0 operand values at slot {slot}: {role}"
                                        )
                                    layer0_arrays.append(values)
                                computed_layer0 = np.empty(ELEMENTS, dtype=np.float32)
                                status = lib.inkling_residual_add_f32(
                                    ptr(layer0_arrays[0]),
                                    ptr(layer0_arrays[1]),
                                    ELEMENTS,
                                    ptr(computed_layer0),
                                )
                                if status:
                                    raise ValueError(
                                        f"layer-0 residual add rejected slot {slot}: {status}"
                                    )
                                if computed_layer0.tobytes() != layer1_arrays[0].tobytes():
                                    raise AssertionError(
                                        f"computed layer-0 state differs from layer-1 prior operand at slot {slot}"
                                    )
                                layer1_arrays[0] = computed_layer0
                                computed_layer0_bitwise = True
                                layer1_first_sum = np.empty(ELEMENTS, dtype=np.float32)
                                computed_layer1 = np.empty(ELEMENTS, dtype=np.float32)
                                status = lib.inkling_residual_add_f32(
                                    ptr(layer1_arrays[0]),
                                    ptr(layer1_arrays[1]),
                                    ELEMENTS,
                                    ptr(layer1_first_sum),
                                )
                                if status:
                                    raise ValueError(
                                        f"first layer-1 residual add rejected slot {slot}: {status}"
                                    )
                                status = lib.inkling_residual_add_f32(
                                    ptr(layer1_first_sum),
                                    ptr(layer1_arrays[2]),
                                    ELEMENTS,
                                    ptr(computed_layer1),
                                )
                                if status:
                                    raise ValueError(
                                        f"second layer-1 residual add rejected slot {slot}: {status}"
                                    )
                                if computed_layer1.tobytes() != layer2_arrays[0].tobytes():
                                    raise AssertionError(
                                        f"computed layer-1 state differs from layer-2 prior operand at slot {slot}"
                                    )
                                layer2_arrays[0] = computed_layer1
                                computed_layer1_bitwise = True
                            layer2_first_sum = np.empty(ELEMENTS, dtype=np.float32)
                            computed_layer2 = np.empty(ELEMENTS, dtype=np.float32)
                            status = lib.inkling_residual_add_f32(
                                ptr(layer2_arrays[0]),
                                ptr(layer2_arrays[1]),
                                ELEMENTS,
                                ptr(layer2_first_sum),
                            )
                            if status:
                                raise ValueError(
                                    f"first layer-2 residual add rejected slot {slot}: {status}"
                                )
                            status = lib.inkling_residual_add_f32(
                                ptr(layer2_first_sum),
                                ptr(layer2_arrays[2]),
                                ELEMENTS,
                                ptr(computed_layer2),
                            )
                            if status:
                                raise ValueError(
                                    f"second layer-2 residual add rejected slot {slot}: {status}"
                                )
                            if computed_layer2.tobytes() != layer3_arrays[0].tobytes():
                                raise AssertionError(
                                    f"computed layer-2 state differs from layer-3 operand at slot {slot}"
                                )
                            layer3_arrays[0] = computed_layer2
                            computed_layer2_bitwise = True
                            layer3_first_sum = np.empty(ELEMENTS, dtype=np.float32)
                            computed_layer3 = np.empty(ELEMENTS, dtype=np.float32)
                            status = lib.inkling_residual_add_f32(
                                ptr(layer3_arrays[0]),
                                ptr(layer3_arrays[1]),
                                ELEMENTS,
                                ptr(layer3_first_sum),
                            )
                            if status:
                                raise ValueError(
                                    f"first layer-3 residual add rejected slot {slot}: {status}"
                                )
                            status = lib.inkling_residual_add_f32(
                                ptr(layer3_first_sum),
                                ptr(layer3_arrays[2]),
                                ELEMENTS,
                                ptr(computed_layer3),
                            )
                            if status:
                                raise ValueError(
                                    f"second layer-3 residual add rejected slot {slot}: {status}"
                                )
                            if computed_layer3.tobytes() != layer4_arrays[0].tobytes():
                                raise AssertionError(
                                    f"computed layer-3 state differs from layer-4 operand at slot {slot}"
                                )
                            layer4_arrays[0] = computed_layer3
                            computed_layer3_bitwise = True
                        layer4_first_sum = np.empty(ELEMENTS, dtype=np.float32)
                        computed_layer4 = np.empty(ELEMENTS, dtype=np.float32)
                        status = lib.inkling_residual_add_f32(
                            ptr(layer4_arrays[0]),
                            ptr(layer4_arrays[1]),
                            ELEMENTS,
                            ptr(layer4_first_sum),
                        )
                        if status:
                            raise ValueError(
                                f"first layer-4 residual add rejected slot {slot}: {status}"
                            )
                        status = lib.inkling_residual_add_f32(
                            ptr(layer4_first_sum),
                            ptr(layer4_arrays[2]),
                            ELEMENTS,
                            ptr(computed_layer4),
                        )
                        if status:
                            raise ValueError(
                                f"second layer-4 residual add rejected slot {slot}: {status}"
                            )
                        if computed_layer4.tobytes() != layer5_arrays[0].tobytes():
                            raise AssertionError(
                                f"computed layer-4 state differs from layer-5 operand at slot {slot}"
                            )
                        layer5_arrays[0] = computed_layer4
                        computed_layer4_bitwise = True
                    first_sum = np.empty(ELEMENTS, dtype=np.float32)
                    computed_layer5 = np.empty(ELEMENTS, dtype=np.float32)
                    status = lib.inkling_residual_add_f32(
                        ptr(layer5_arrays[0]),
                        ptr(layer5_arrays[1]),
                        ELEMENTS,
                        ptr(first_sum),
                    )
                    if status:
                        raise ValueError(
                            f"first layer-5 residual add rejected slot {slot}: {status}"
                        )
                    status = lib.inkling_residual_add_f32(
                        ptr(first_sum),
                        ptr(layer5_arrays[2]),
                        ELEMENTS,
                        ptr(computed_layer5),
                    )
                    if status:
                        raise ValueError(
                            f"second layer-5 residual add rejected slot {slot}: {status}"
                        )
                    if computed_layer5.tobytes() != raw_states[0].reshape(-1).tobytes():
                        raise AssertionError(f"computed layer-5 raw state differs at slot {slot}")
                    raw_states[0] = computed_layer5.reshape(8, 2304)
                else:
                    computed_layer4_bitwise = False
                    computed_layer3_bitwise = False
                    computed_layer2_bitwise = False
                    computed_layer1_bitwise = False
                    computed_layer0_bitwise = False
                raw_stack = np.stack(raw_states, axis=1).copy()
                normalized_stack = np.empty_like(raw_stack)
                if lib.inkling_rms_norm_apply(
                    ptr(raw_stack.reshape(24, 2304)),
                    24,
                    2304,
                    EPSILON,
                    ptr(normalized_stack.reshape(24, 2304)),
                ):
                    raise ValueError(f"C raw main FFN RMS rejected slot {slot}")
                if (
                    normalized_stack.tobytes()
                    != visit["normalized_state_stack"]["values"].tobytes()
                ):
                    raise AssertionError(f"raw-derived main FFN stack differs at slot {slot}")
                mix_stack = normalized_stack
            else:
                mix_stack = visit["normalized_state_stack"]["values"]
            if lib.inkling_state_mix_apply(
                ptr(mix_stack),
                ptr(catalog_query),
                8,
                3,
                2304,
                ptr(scores),
                ptr(probabilities),
                ptr(mixed_cur),
            ):
                raise ValueError(f"C state mix rejected slot {slot}")
            if probabilities.tobytes() != visit["probabilities"]["values"].tobytes():
                raise AssertionError(f"C state-mix probabilities differ at slot {slot}")
            if mixed_cur.tobytes() != visit["mix_output"]["values"].tobytes():
                raise AssertionError(f"C weighted state mix differs at slot {slot}")
            message = visit["message"]["values"].copy()
            if message_trace:
                if loop_message_raw_trace:
                    state_arrays = []
                    for role in ("bank_block_raw_state", "bank_out_raw_state"):
                        record = message_visits[slot][role]
                        if (
                            record.get("op") != "ADD"
                            or record.get("type") != "f32"
                            or record.get("shape") != "2304,8,1,1"
                            or record.get("query_tensor") != "blk.11.loop_msg_query.weight"
                            or record.get("query_index") != "3"
                        ):
                            raise ValueError(
                                f"raw loop-message lineage differs at slot {slot}: {role}"
                            )
                        state_arrays.append(
                            np.fromiter(
                                (
                                    float.fromhex(value)
                                    for value in str(record["values_hex"]).split(",")
                                ),
                                dtype=np.float32,
                                count=8 * 2304,
                            ).reshape(8, 2304)
                        )
                    raw_stack = np.stack(state_arrays, axis=1).copy()
                    normalized_stack = np.empty_like(raw_stack)
                    if lib.inkling_rms_norm_apply(
                        ptr(raw_stack.reshape(16, 2304)),
                        16,
                        2304,
                        EPSILON,
                        ptr(normalized_stack.reshape(16, 2304)),
                    ):
                        raise ValueError(f"C raw loop-message RMS rejected slot {slot}")
                    message_stack = normalized_stack
                else:
                    message_record = message_visits[slot]["normalized_message_state_stack"]
                    if (
                        message_record.get("op") != "CONCAT"
                        or message_record.get("type") != "f32"
                        or message_record.get("shape") != "2304,2,8,1"
                        or message_record.get("query_tensor") != "blk.11.loop_msg_query.weight"
                        or message_record.get("query_index") != "3"
                    ):
                        raise ValueError(
                            f"loop-message stack/query ancestry differs at slot {slot}"
                        )
                    message_stack = np.fromiter(
                        (
                            float.fromhex(value)
                            for value in str(message_record["values_hex"]).split(",")
                        ),
                        dtype=np.float32,
                        count=8 * 2 * 2304,
                    ).reshape(8, 2, 2304)
                message_scores = np.empty(16, dtype=np.float32)
                message_probabilities = np.empty_like(message_scores)
                computed_message = np.empty((8, 2304), dtype=np.float32)
                if lib.inkling_state_mix_apply_pairwise(
                    ptr(message_stack),
                    ptr(loop_query),
                    8,
                    2,
                    2304,
                    ptr(message_scores),
                    ptr(message_probabilities),
                    ptr(computed_message),
                ):
                    raise ValueError(f"computed loop message rejected slot {slot}")
                if computed_message.tobytes() != message.tobytes():
                    raise AssertionError(f"computed loop message differs at slot {slot}")
                message = computed_message.reshape(-1)
            if controller_projection_trace:
                if not lib.inkling_f32_matvec_avx2_available():
                    raise RuntimeError("computed controller path requires AVX2/FMA dispatch")
                controller_rows = np.empty((16, 2304), dtype=np.float32)
                controller_rows[0::2] = mixed_cur.reshape(8, 2304)
                controller_rows[1::2] = message.reshape(8, 2304)
                normalized_rows = np.empty_like(controller_rows)
                if lib.inkling_rms_norm_apply(
                    ptr(controller_rows),
                    16,
                    2304,
                    EPSILON,
                    ptr(normalized_rows),
                ):
                    raise ValueError(f"C controller RMS rejected slot {slot}")
                normalized_controller = normalized_rows.reshape(8, 2, 2304).reshape(8, 4608)
                recorded_normalized = np.fromiter(
                    (
                        float.fromhex(value)
                        for value in str(
                            projection_visits[slot]["normalized_controller_input"]["values_hex"]
                        ).split(",")
                    ),
                    dtype=np.float32,
                    count=8 * 4608,
                ).reshape(8, 4608)
                if normalized_controller.tobytes() != recorded_normalized.tobytes():
                    raise AssertionError(f"computed controller RMS input differs at slot {slot}")
                down = np.empty((8, 64), dtype=np.float32)
                gain_projection = np.empty((8, 2304), dtype=np.float32)
                forget_projection = np.empty_like(gain_projection)
                for token in range(8):
                    if lib.inkling_f32_matvec_apply(
                        ptr(down_weights),
                        ptr(normalized_controller[token]),
                        64,
                        4608,
                        ptr(down[token]),
                    ):
                        raise ValueError(f"C ctrl_down rejected slot {slot}")
                    if lib.inkling_f32_matvec_apply(
                        ptr(gain_weights),
                        ptr(down[token]),
                        2304,
                        64,
                        ptr(gain_projection[token]),
                    ):
                        raise ValueError(f"C ctrl_gain rejected slot {slot}")
                    if lib.inkling_f32_matvec_apply(
                        ptr(forget_weights),
                        ptr(down[token]),
                        2304,
                        64,
                        ptr(forget_projection[token]),
                    ):
                        raise ValueError(f"C ctrl_forget rejected slot {slot}")
                libc = ctypes.CDLL("libm.so.6")
                tanhf = libc.tanhf
                tanhf.argtypes = [ctypes.c_float]
                tanhf.restype = ctypes.c_float
                gain_gate = np.fromiter(
                    (tanhf(float(value)) for value in gain_projection.flat),
                    dtype=np.float32,
                    count=gain_projection.size,
                )
                forget_gate = np.fromiter(
                    (tanhf(float(value)) for value in forget_projection.flat),
                    dtype=np.float32,
                    count=forget_projection.size,
                )
                if (
                    gain_gate.tobytes() != visit["gain_gate"]["values"].tobytes()
                    or forget_gate.tobytes() != visit["forget_gate"]["values"].tobytes()
                ):
                    raise AssertionError(f"computed controller gates differ at slot {slot}")
            else:
                gain_gate = visit["gain_gate"]["values"].copy()
                forget_gate = visit["forget_gate"]["values"].copy()
            inputs = [mixed_cur, forget_gate, gain_gate, message]
            control = np.empty(ELEMENTS, dtype=np.float32)
            if lib.inkling_control_apply(*(ptr(value) for value in inputs), ELEMENTS, ptr(control)):
                raise ValueError(f"C controller rejected slot {slot}")
            if control.tobytes() != visit["control_output"]["values"].tobytes():
                raise AssertionError(f"C controller differs from upstream output at slot {slot}")
            if control.tobytes() != rms_visits[slot]["roles"]["norm_input"]["values"].tobytes():
                raise AssertionError(f"C controller output differs from RMS input at slot {slot}")

            normalized = np.empty(ELEMENTS, dtype=np.float32)
            if lib.inkling_rms_norm_apply(ptr(control), 8, 2304, EPSILON, ptr(normalized)):
                raise ValueError(f"C RMS rejected slot {slot}")
            expected_norm = rms_visits[slot]["roles"]["norm_output"]["values"]
            if normalized.tobytes() != expected_norm.tobytes():
                raise AssertionError(f"C RMS differs from upstream output at slot {slot}")

            captured_weight = weight_visits[slot]["roles"]["norm_weight"]["values"]
            if catalog_weight.tobytes() != captured_weight.tobytes():
                raise AssertionError(
                    f"catalog norm weight differs from P1.226 capture at slot {slot}"
                )
            weight = catalog_weight
            weighted = np.empty(ELEMENTS, dtype=np.float32)
            if lib.inkling_norm_weight_apply(
                ptr(normalized), ptr(weight), ELEMENTS, 2304, ptr(weighted)
            ):
                raise ValueError(f"C norm weight rejected slot {slot}")
            expected_weighted = weight_visits[slot]["roles"]["weighted_output"]["values"]
            if weighted.tobytes() != expected_weighted.tobytes():
                raise AssertionError(
                    f"C learned-weight output differs from upstream at slot {slot}"
                )
            overrides[slot] = weighted
            stage_results.append(
                {
                    "state_slot": int(slot),
                    "control_elements": ELEMENTS,
                    "rms_elements": ELEMENTS,
                    "weighted_elements": ELEMENTS,
                    "control_bitwise": True,
                    "rms_bitwise": True,
                    "weighted_bitwise": True,
                    "catalog_query_bitwise": True,
                    "computed_controller_gates": controller_projection_trace is not None,
                    "computed_loop_message_bitwise": message_trace is not None,
                    "computed_main_ffn_mix_from_raw": main_ffn_mix_raw_trace is not None,
                    "computed_layer5_block_state_bitwise": layer5_raw_operands_trace is not None,
                    "computed_layer4_block_state_bitwise": computed_layer4_bitwise,
                    "computed_layer3_block_state_bitwise": computed_layer3_bitwise,
                    "computed_layer2_block_state_bitwise": computed_layer2_bitwise,
                    "computed_layer1_block_state_bitwise": computed_layer1_bitwise,
                    "computed_layer0_block_state_bitwise": computed_layer0_bitwise,
                }
            )

    # The first visit has no loop-control transition; retain its independently pinned P1.226 input.
    overrides["11"] = weight_visits["11"]["roles"]["weighted_output"]["values"].copy()
    if router_logits_only and not compute_router_logits:
        raise ValueError("router-logits-only mode requires computed router logits")
    if compute_router_probabilities and not compute_router_logits:
        raise ValueError("computed router probabilities require computed router logits")
    if compute_router_bias and not compute_router_probabilities:
        raise ValueError("computed router bias requires computed router probabilities")
    if compute_router_topk and not compute_router_bias:
        raise ValueError("computed router top-k requires computed biased scores")
    if compute_router_gather and not compute_router_topk:
        raise ValueError("computed router gather requires computed router top-k")
    if compute_router_normalization and not compute_router_gather:
        raise ValueError("computed router normalization requires computed router gather")
    router_result = None
    if compute_router_logits:
        root = Path(__file__).resolve().parents[1]
        router_result = validate_router_logits(
            root,
            root / "docs/history/evidence/2026-12-05-p1-228-router.tsv.gz",
            overrides,
            *catalog_tensors["blk.11.ffn_gate_inp.weight"],
            compute_probabilities=compute_router_probabilities,
            bias=catalog_tensors.get("blk.11.exp_probs_b.bias", (None, None))[0],
            bias_descriptor=catalog_tensors.get("blk.11.exp_probs_b.bias", (None, None))[1],
            compute_bias=compute_router_bias,
            compute_topk=compute_router_topk,
            compute_gather=compute_router_gather,
            compute_normalization=compute_router_normalization,
        )
    computed_route_ids = None
    if compute_router_topk:
        computed_route_ids = {
            slot: np.asarray(router_result["computed_route_ids_by_slot"][slot], dtype=np.int32)  # type: ignore[index]
            for slot in ("11", "29", "41")
        }
    computed_normalized_route_weights = None
    if compute_router_normalization:
        computed_normalized_route_weights = {
            slot: np.asarray(
                router_result["computed_normalized_weights_by_slot"][slot],  # type: ignore[index]
                dtype=np.float32,
            )
            for slot in ("11", "29", "41")
        }
    branch = (
        {
            "router_logits_only": True,
        }
        if router_logits_only
        else validate_ffn_branch(
            model,
            convolution_library,
            normalized_trace,
            gate_trace,
            situ_trace,
            down_trace,
            aggregate_trace,
            topk_trace,
            convolution_traces,
            normalized_overrides=overrides,
            model_identity_verified=True,
            compute_topk=compute_topk,
            route_ids_overrides=computed_route_ids,
            normalized_route_weights_overrides=computed_normalized_route_weights,
            router_weight_scale=(
                router_result["router_weight_scale"] if compute_router_normalization else 1.0  # type: ignore[index]
            ),
        )
    )
    if layer0_raw_operands_trace:
        task_id = "P1.330"
    elif layer1_raw_operands_trace:
        task_id = "P1.327"
    elif layer2_raw_operands_trace:
        task_id = "P1.324"
    elif layer3_raw_operands_trace:
        task_id = "P1.321"
    elif layer4_raw_operands_trace:
        task_id = "P1.318"
    elif layer5_raw_operands_trace:
        task_id = "P1.315"
    elif compute_initial_token_state:
        task_id = "P1.312"
    elif compute_current_raw_residual:
        task_id = "P1.309"
    elif compute_router_normalization and not router_logits_only:
        task_id = "P1.306"
    elif compute_router_normalization:
        task_id = "P1.305"
    elif compute_router_gather:
        task_id = "P1.303"
    elif compute_router_topk:
        task_id = "P1.302"
    elif compute_router_probabilities:
        task_id = "P1.301" if compute_router_bias else "P1.300"
    elif compute_router_logits:
        task_id = "P1.299"
    elif compute_topk:
        task_id = "P1.297"
    elif main_ffn_mix_raw_trace:
        task_id = "P1.294"
    elif loop_message_raw_trace:
        task_id = "P1.291"
    elif loop_message_trace:
        task_id = "P1.288"
    elif controller_projection_trace:
        task_id = "P1.285"
    else:
        task_id = "P1.279"
    return {
        "task": task_id,
        "model_sha256": MODEL_SHA256,
        "c_control_rms_weight_visits": stage_results,
        "catalog_bound_norm_weight": weight_descriptor,
        "catalog_bound_state_mix_query": query_descriptor,
        "catalog_bound_loop_message_query": loop_query_descriptor,
        "catalog_bound_controller_weights": {
            "ctrl_down": down_descriptor,
            "ctrl_gain": gain_descriptor,
            "ctrl_forget": forget_descriptor,
        }
        if controller_projection_trace
        else None,
        "control_to_rms_join": join,
        "cpu_ffn_branch": branch,
        "computed_normalized_arrays_used_by_projection": True,
        "full_layer_graph_claim": False,
        "full_runtime_claim": False,
        "performance_claim": False,
        "gpu_claim": False,
        "computed_controller_path": controller_projection_trace is not None,
        "computed_loop_message_path": message_trace is not None,
        "raw_loop_message_path": loop_message_raw_trace is not None,
        "raw_main_ffn_mix_path": main_ffn_mix_raw_trace is not None,
        "computed_current_raw_residual_path": compute_current_raw_residual,
        "computed_initial_token_state_path": compute_initial_token_state,
        "computed_layer5_block_state_path": layer5_raw_operands_trace is not None,
        "computed_layer4_block_state_path": layer4_raw_operands_trace is not None,
        "computed_layer3_block_state_path": layer3_raw_operands_trace is not None,
        "computed_layer2_block_state_path": layer2_raw_operands_trace is not None,
        "computed_layer1_block_state_path": layer1_raw_operands_trace is not None,
        "computed_layer0_block_state_path": layer0_raw_operands_trace is not None,
        "ffn_cpu_topk_path": compute_topk,
        "computed_router_logits_path": compute_router_logits,
        "computed_router_probabilities_path": compute_router_probabilities,
        "computed_router_bias_path": compute_router_bias,
        "computed_router_topk_path": compute_router_topk,
        "computed_router_gather_path": compute_router_gather,
        "computed_router_normalization_path": compute_router_normalization,
        "computed_router_result": router_result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--control-trace", type=Path, required=True)
    parser.add_argument("--rms-trace", type=Path, required=True)
    parser.add_argument("--weight-trace", type=Path, required=True)
    parser.add_argument("--convolution-library", type=Path, required=True)
    parser.add_argument("--normalized-trace", type=Path, required=True)
    parser.add_argument("--gate-trace", type=Path, required=True)
    parser.add_argument("--situ-trace", type=Path, required=True)
    parser.add_argument("--down-trace", type=Path, required=True)
    parser.add_argument("--aggregate-trace", type=Path, required=True)
    parser.add_argument("--topk-trace", type=Path, required=True)
    parser.add_argument("--convolution-traces", type=Path, nargs=3, required=True)
    parser.add_argument("--controller-projection-trace", type=Path)
    parser.add_argument("--loop-message-trace", type=Path)
    parser.add_argument("--loop-message-raw-trace", type=Path)
    parser.add_argument("--main-ffn-mix-raw-trace", type=Path)
    parser.add_argument("--layer5-raw-operands-trace", type=Path)
    parser.add_argument("--layer4-raw-operands-trace", type=Path)
    parser.add_argument("--layer3-raw-operands-trace", type=Path)
    parser.add_argument("--layer2-raw-operands-trace", type=Path)
    parser.add_argument("--layer1-raw-operands-trace", type=Path)
    parser.add_argument("--layer0-raw-operands-trace", type=Path)
    parser.add_argument("--compute-current-raw-residual", action="store_true")
    parser.add_argument("--compute-initial-token-state", action="store_true")
    parser.add_argument("--compute-topk", action="store_true")
    parser.add_argument("--compute-router-logits", action="store_true")
    parser.add_argument("--compute-router-probabilities", action="store_true")
    parser.add_argument("--compute-router-bias", action="store_true")
    parser.add_argument("--compute-router-topk", action="store_true")
    parser.add_argument("--compute-router-gather", action="store_true")
    parser.add_argument("--compute-router-normalization", action="store_true")
    parser.add_argument("--router-logits-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(
        args.model,
        args.control_trace,
        args.rms_trace,
        args.weight_trace,
        args.convolution_library,
        args.normalized_trace,
        args.gate_trace,
        args.situ_trace,
        args.down_trace,
        args.aggregate_trace,
        args.topk_trace,
        args.convolution_traces,
        args.controller_projection_trace,
        args.loop_message_trace,
        args.loop_message_raw_trace,
        args.main_ffn_mix_raw_trace,
        args.compute_current_raw_residual,
        args.compute_initial_token_state,
        args.compute_topk,
        args.compute_router_logits,
        args.compute_router_probabilities,
        args.compute_router_bias,
        args.compute_router_topk,
        args.compute_router_gather,
        args.compute_router_normalization,
        args.router_logits_only,
        args.layer5_raw_operands_trace,
        args.layer4_raw_operands_trace,
        args.layer3_raw_operands_trace,
        args.layer2_raw_operands_trace,
        args.layer1_raw_operands_trace,
        args.layer0_raw_operands_trace,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS computed controller/C RMS/catalog-weight outputs through the CPU C FFN branch")


if __name__ == "__main__":
    main()
