"""Validation adapter for baseline C router matrix-vector products."""

from __future__ import annotations

import ctypes
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from verify_inkling_ffn_router_bias_capture import parse as parse_bias
from verify_inkling_ffn_router_capture import (
    EXPERTS,
    INPUTS,
    MODEL_SHA256,
    SOURCE_REVISION,
    TOKENS,
    parse,
)
from verify_inkling_ffn_router_probs_capture import parse as parse_probabilities
from verify_inkling_ffn_router_topk_capture import parse as parse_topk
from verify_inkling_ffn_router_weight_norm_capture import parse as parse_normalization
from verify_inkling_ffn_router_weights_capture import parse as parse_gather

TRACE_SHA256 = "1239dea637233dbe3cbad00d369e46a490d7cdece9affbdeed45a2407926430b"
SLOTS = ("11", "29", "41")
TOLERANCE = 1e-5
PROBABILITY_TRACE_SHA256 = "538c51cdd39bba0fa49cfd458e0d24883ecdb1cdbb15212b9d771411e6541522"
PROBABILITY_TOLERANCE = 5e-7
BIAS_TRACE_SHA256 = "20e37f78a44f84661eea53357e64faee2dd6304c6d6b36097ab3636d1a0913b8"
BIAS_TOLERANCE = 5e-7
TOPK_TRACE_SHA256 = "550941e39181f1ce839f3a21b68580217b7531749c83d1a51406ed0c5298b2c0"
GATHER_TRACE_SHA256 = "6df3f54e74680902e8c9fdafad330e9854f3d3510e1c648a42c798685405f991"
GATHER_TOLERANCE = 5e-7
NORMALIZATION_TRACE_SHA256 = "14be48b8bc44984c1b3e40900c4e53f12dde8cf14798c04033701cfc79249303"
WEIGHT_SCALE_EVIDENCE_SHA256 = "a73379189d382b703feb0b4f89fe6a889953705519e24bfd9298bba9e6d0f125"
TOP_K = 8
ROUTER_EPSILON = 1e-20


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_router_logits(
    root: Path,
    trace: Path,
    activations: dict[str, np.ndarray],
    weights: np.ndarray,
    descriptor: dict,
    compute_probabilities: bool = False,
    bias: np.ndarray | None = None,
    bias_descriptor: dict | None = None,
    compute_bias: bool = False,
    compute_topk: bool = False,
    compute_gather: bool = False,
    compute_normalization: bool = False,
) -> dict:
    if sha256(trace) != TRACE_SHA256:
        raise ValueError("P1.228 trace hash mismatch")
    source_root = root / "build/p1-165-upstream"
    source_revision = subprocess.run(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if source_revision != SOURCE_REVISION:
        raise ValueError("pinned GGML source revision differs")
    sigmoid_source = source_root / "ggml/src/ggml-cpu/unary-ops.cpp"
    if "return 1.f / (1.f + expf(-x));" not in sigmoid_source.read_text():
        raise AssertionError("pinned GGML sigmoid expression differs")
    metadata, visits = parse(trace, "inkling-ffn-router-capture-v1", True)
    if (
        metadata.get("source_revision") != SOURCE_REVISION
        or metadata.get("prompt_token_count") != str(TOKENS)
        or set(visits) != set(SLOTS)
        or set(activations) != set(SLOTS)
    ):
        raise ValueError("router reference or activation visit metadata differs")
    probability_visits = {}
    bias_visits = {}
    if compute_probabilities:
        probability_trace = root / "docs/history/evidence/2026-12-05-p1-229-probs.tsv.gz"
        if sha256(probability_trace) != PROBABILITY_TRACE_SHA256:
            raise ValueError("P1.229 probability trace hash mismatch")
        probability_metadata, probability_visits = parse_probabilities(
            probability_trace, "inkling-ffn-router-probs-capture-v1"
        )
        if (
            probability_metadata.get("source_revision") != SOURCE_REVISION
            or probability_metadata.get("prompt_token_count") != str(TOKENS)
            or set(probability_visits) != set(SLOTS)
        ):
            raise ValueError("P1.229 probability trace identity differs")
    if compute_bias:
        if not compute_probabilities or bias is None or bias_descriptor is None:
            raise ValueError("computed router bias requires probabilities and a catalog-bound bias")
        bias_trace = root / "docs/history/evidence/2026-12-05-p1-230-bias.tsv.gz"
        if sha256(bias_trace) != BIAS_TRACE_SHA256:
            raise ValueError("P1.230 selection-bias trace hash mismatch")
        bias_metadata, bias_visits = parse_bias(bias_trace, "inkling-ffn-router-bias-capture-v1")
        if (
            bias_metadata.get("source_revision") != SOURCE_REVISION
            or bias_metadata.get("prompt_token_count") != str(TOKENS)
            or set(bias_visits) != set(SLOTS)
        ):
            raise ValueError("P1.230 selection-bias trace identity differs")
        bias = np.ascontiguousarray(bias, dtype=np.float32).reshape(EXPERTS)
        for slot in SLOTS:
            captured_bias = bias_visits[slot]["roles"]["selection_bias"]["values"]
            if captured_bias.tobytes() != bias.tobytes():
                raise ValueError(f"catalog selection bias differs from capture at slot {slot}")
    if compute_topk and not compute_bias:
        raise ValueError("computed top-k requires computed biased scores")
    if compute_gather and not compute_topk:
        raise ValueError("computed router gather requires computed top-k IDs")
    if compute_normalization and not compute_gather:
        raise ValueError("computed router normalization requires computed router gather")
    topk_visits = {}
    if compute_topk:
        topk_trace = root / "docs/history/evidence/2026-12-06-p1-231-topk.tsv.gz"
        if sha256(topk_trace) != TOPK_TRACE_SHA256:
            raise ValueError("P1.231 route trace hash mismatch")
        topk_metadata, topk_visits = parse_topk(topk_trace)
        if (
            topk_metadata.get("source_revision") != SOURCE_REVISION
            or topk_metadata.get("prompt_token_count") != str(TOKENS)
            or set(topk_visits) != set(SLOTS)
        ):
            raise ValueError("P1.231 route trace identity differs")
    gather_visits = {}
    if compute_gather:
        gather_trace = root / "docs/history/evidence/2026-12-06-p1-232-weights.tsv.gz"
        if sha256(gather_trace) != GATHER_TRACE_SHA256:
            raise ValueError("P1.232 router-weight trace hash mismatch")
        gather_metadata, gather_visits = parse_gather(
            gather_trace, "inkling-ffn-router-weights-capture-v1"
        )
        if (
            gather_metadata.get("source_revision") != SOURCE_REVISION
            or gather_metadata.get("prompt_token_count") != str(TOKENS)
            or gather_metadata.get("expert_count") != str(EXPERTS)
            or gather_metadata.get("top_k") != str(TOP_K)
            or set(gather_visits) != set(SLOTS)
        ):
            raise ValueError("P1.232 router-weight trace identity differs")
    normalization_visits = {}
    router_weight_scale = 1.0
    if compute_normalization:
        normalization_trace = root / "docs/history/evidence/2026-12-06-p1-233-norm.tsv.gz"
        if sha256(normalization_trace) != NORMALIZATION_TRACE_SHA256:
            raise ValueError("P1.233 normalization trace hash mismatch")
        norm_metadata, normalization_visits = parse_normalization(
            normalization_trace, "inkling-ffn-router-weight-norm-capture-v1"
        )
        if (
            norm_metadata.get("source_revision") != SOURCE_REVISION
            or norm_metadata.get("prompt_token_count") != str(TOKENS)
            or norm_metadata.get("state_slots") != ",".join(SLOTS)
            or set(normalization_visits) != set(SLOTS)
        ):
            raise ValueError("P1.233 normalization trace identity differs")
        if any(
            visit["meta"].get("epsilon") != "1e-20"
            or set(visit["roles"])
            != {
                "selected_weights",
                "weight_sum",
                "weight_denominator",
                "normalized_weights",
            }
            for visit in normalization_visits.values()
        ):
            raise ValueError("P1.233 normalization operation metadata differs")
        scale_evidence = root / "docs/history/evidence/2026-12-06-p1-234-validation.json"
        if sha256(scale_evidence) != WEIGHT_SCALE_EVIDENCE_SHA256:
            raise ValueError("P1.234 model router-weight scale evidence hash mismatch")
        with scale_evidence.open() as stream:
            scale_result = json.load(stream)
        scale_visits = scale_result.get("visits", [])
        if (
            scale_result.get("task") != "P1.234"
            or scale_result.get("model_sha256") != MODEL_SHA256
            or len(scale_visits) != len(SLOTS)
            or any(
                item.get("router_weight_scale") != 8.0
                or item.get("applied_weights_bitwise_match_scale") is not True
                for item in scale_visits
            )
        ):
            raise ValueError("P1.234 model router-weight scale contract differs")
        router_weight_scale = 8.0
        graph_source = source_root / "src/llama-graph.cpp"
        model_source = source_root / "src/models/inkling2.cpp"
        if (
            "weights = ggml_scale(ctx0, weights, w_scale);" not in graph_source.read_text()
            or "ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);"
            not in model_source.read_text()
        ):
            raise ValueError("pinned model router-weight scale source contract differs")
    weights = np.ascontiguousarray(weights, dtype=np.float32).reshape(EXPERTS, INPUTS)

    with tempfile.TemporaryDirectory(prefix="p1-299-router-matvec-") as temp:
        temp_path = Path(temp)
        library_path = temp_path / "libinkling_f32_matvec.so"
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
                "-DINKLING_FORCE_SCALAR",
                "-fPIC",
                "-shared",
                str(root / "shared/inkling_f32_matvec.c"),
                str(root / "shared/inkling_sigmoid.c"),
                str(root / "shared/inkling_router_bias.c"),
                str(root / "shared/inkling_topk.c"),
                str(root / "shared/inkling_router_gather.c"),
                str(root / "shared/inkling_router_normalize.c"),
                "-lm",
                "-o",
                str(library_path),
            ],
            check=True,
        )
        subprocess.run(
            ["python3", str(root / "scripts/audit_isa.py"), "--no-avx", str(library_path)],
            check=True,
        )
        library = ctypes.CDLL(str(library_path))
        function = library.inkling_f32_matvec_apply
        pointer = ctypes.POINTER(ctypes.c_float)
        function.argtypes = [pointer, pointer, ctypes.c_uint64, ctypes.c_uint64, pointer]
        function.restype = ctypes.c_int
        sigmoid = library.inkling_sigmoid_f32_apply
        sigmoid.argtypes = [pointer, ctypes.c_uint64, pointer]
        sigmoid.restype = ctypes.c_int
        bias_add = library.inkling_router_bias_add_f32
        bias_add.argtypes = [pointer, pointer, ctypes.c_uint64, ctypes.c_uint64, pointer]
        bias_add.restype = ctypes.c_int
        topk_function = library.inkling_topk_f32
        index_pointer = ctypes.POINTER(ctypes.c_int32)
        topk_function.argtypes = [
            pointer,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            index_pointer,
        ]
        topk_function.restype = ctypes.c_int
        gather_function = library.inkling_router_gather_f32
        gather_function.argtypes = [
            pointer,
            index_pointer,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            pointer,
        ]
        gather_function.restype = ctypes.c_int
        normalize_function = library.inkling_router_normalize_f32
        normalize_function.argtypes = [
            pointer,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_float,
            pointer,
        ]
        normalize_function.restype = ctypes.c_int
        results = []
        probability_results = []
        biased_results = []
        route_ids = {}
        gathered_weights = {}
        gather_results = []
        normalization_results = []
        normalized_weights = {}
        for slot in SLOTS:
            activation = np.ascontiguousarray(activations[slot], dtype=np.float32).reshape(
                TOKENS, INPUTS
            )
            reference = visits[slot]["roles"]["router_logits"]["values"].reshape(TOKENS, EXPERTS)
            computed = np.empty((TOKENS, EXPERTS), dtype=np.float32)
            for token in range(TOKENS):
                status = function(
                    weights.ctypes.data_as(pointer),
                    activation[token].ctypes.data_as(pointer),
                    EXPERTS,
                    INPUTS,
                    computed[token].ctypes.data_as(pointer),
                )
                if status:
                    raise ValueError(
                        f"baseline C router matvec rejected slot {slot}, token {token}: {status}"
                    )
            errors = np.abs(computed.astype(np.float64) - reference.astype(np.float64))
            max_error = float(errors.max())
            rms_error = float(np.sqrt(np.mean(errors**2)))
            if max_error > TOLERANCE:
                raise AssertionError(
                    f"router logits error at slot {slot}: {max_error} > {TOLERANCE}"
                )
            results.append(
                {
                    "state_slot": int(slot),
                    "logits": TOKENS * EXPERTS,
                    "input_activation_source": "computed branch activation",
                    "catalog_router_weight": "blk.11.ffn_gate_inp.weight",
                    "max_abs_error": max_error,
                    "rms_error": rms_error,
                    "tolerance": TOLERANCE,
                    "within_tolerance": True,
                }
            )
            if compute_probabilities:
                actual_probabilities = np.empty_like(computed)
                status = sigmoid(
                    computed.ctypes.data_as(pointer),
                    computed.size,
                    actual_probabilities.ctypes.data_as(pointer),
                )
                if status:
                    raise ValueError(f"baseline C sigmoid rejected slot {slot}: {status}")
                reference_probabilities = probability_visits[slot]["roles"]["router_probabilities"][
                    "values"
                ].reshape(TOKENS, EXPERTS)
                probability_errors = np.abs(
                    actual_probabilities.astype(np.float64)
                    - reference_probabilities.astype(np.float64)
                )
                probability_max = float(probability_errors.max())
                probability_rms = float(np.sqrt(np.mean(probability_errors**2)))
                if probability_max > PROBABILITY_TOLERANCE:
                    raise AssertionError(
                        f"router probability error at slot {slot}: "
                        f"{probability_max} > {PROBABILITY_TOLERANCE}"
                    )
                probability_results.append(
                    {
                        "state_slot": int(slot),
                        "probability_elements": int(actual_probabilities.size),
                        "max_abs_error": probability_max,
                        "rms_error": probability_rms,
                        "tolerance": PROBABILITY_TOLERANCE,
                        "within_tolerance": True,
                    }
                )
                if compute_bias:
                    actual_biased = np.empty_like(actual_probabilities)
                    status = bias_add(
                        actual_probabilities.ctypes.data_as(pointer),
                        bias.ctypes.data_as(pointer),
                        TOKENS,
                        EXPERTS,
                        actual_biased.ctypes.data_as(pointer),
                    )
                    if status:
                        raise ValueError(f"baseline C bias-add rejected slot {slot}: {status}")
                    reference_biased = bias_visits[slot]["roles"]["biased_scores"][
                        "values"
                    ].reshape(TOKENS, EXPERTS)
                    bias_errors = np.abs(
                        actual_biased.astype(np.float64) - reference_biased.astype(np.float64)
                    )
                    bias_max = float(bias_errors.max())
                    bias_rms = float(np.sqrt(np.mean(bias_errors**2)))
                    if bias_max > BIAS_TOLERANCE:
                        raise AssertionError(
                            f"router biased-score error at slot {slot}: "
                            f"{bias_max} > {BIAS_TOLERANCE}"
                        )
                    biased_results.append(
                        {
                            "state_slot": int(slot),
                            "biased_score_elements": int(actual_biased.size),
                            "max_abs_error": bias_max,
                            "rms_error": bias_rms,
                            "tolerance": BIAS_TOLERANCE,
                            "within_tolerance": True,
                        }
                    )
                    if compute_topk:
                        ids = np.empty((TOKENS, TOP_K), dtype=np.int32)
                        status = topk_function(
                            actual_biased.ctypes.data_as(pointer),
                            TOKENS,
                            EXPERTS,
                            TOP_K,
                            ids.ctypes.data_as(index_pointer),
                        )
                        if status:
                            raise ValueError(
                                f"baseline C top-k rejected biased scores at slot {slot}: {status}"
                            )
                        reference_ids = topk_visits[slot]["roles"]["selected_experts"][
                            "values"
                        ].reshape(TOKENS, TOP_K)
                        if ids.tobytes() != reference_ids.tobytes():
                            raise AssertionError(
                                f"computed biased-score top-k differs at slot {slot}"
                            )
                        sorted_scores = np.sort(actual_biased, axis=1)
                        boundary_margin = float(
                            (sorted_scores[:, -TOP_K] - sorted_scores[:, -TOP_K - 1]).min()
                        )
                        route_ids[slot] = ids.tolist()
                        biased_results[-1]["selected_ids_match_reference"] = True
                        biased_results[-1]["minimum_topk_boundary_margin"] = boundary_margin
                        if compute_gather:
                            actual_gathered = np.empty((TOKENS, TOP_K), dtype=np.float32)
                            status = gather_function(
                                actual_probabilities.ctypes.data_as(pointer),
                                ids.ctypes.data_as(index_pointer),
                                TOKENS,
                                EXPERTS,
                                TOP_K,
                                actual_gathered.ctypes.data_as(pointer),
                            )
                            if status:
                                raise ValueError(
                                    f"baseline C router gather rejected slot {slot}: {status}"
                                )
                            computed_gather_reference = np.take_along_axis(
                                actual_probabilities, ids, axis=1
                            )
                            if actual_gathered.tobytes() != computed_gather_reference.tobytes():
                                raise AssertionError(
                                    f"C router gather differs from computed indexed values at slot {slot}"
                                )
                            reference_visit = gather_visits[slot]["roles"]
                            reference_probabilities = reference_visit["router_probabilities"][
                                "values"
                            ].reshape(TOKENS, EXPERTS)
                            reference_ids = reference_visit["selected_experts"]["values"].reshape(
                                TOKENS, TOP_K
                            )
                            reference_weights = reference_visit["gathered_weights"][
                                "values"
                            ].reshape(TOKENS, TOP_K)
                            if reference_ids.tobytes() != ids.tobytes():
                                raise AssertionError(
                                    f"computed IDs differ from P1.232 gather IDs at slot {slot}"
                                )
                            independent_gather = np.take_along_axis(
                                reference_probabilities, reference_ids, axis=1
                            )
                            if independent_gather.tobytes() != reference_weights.tobytes():
                                raise AssertionError(
                                    f"P1.232 gather capture is inconsistent at slot {slot}"
                                )
                            gather_errors = np.abs(
                                actual_gathered.astype(np.float64)
                                - reference_weights.astype(np.float64)
                            )
                            gather_max = float(gather_errors.max())
                            gather_rms = float(np.sqrt(np.mean(gather_errors**2)))
                            if gather_max > GATHER_TOLERANCE:
                                raise AssertionError(
                                    f"computed gathered router weights differ at slot {slot}: "
                                    f"{gather_max} > {GATHER_TOLERANCE}"
                                )
                            gathered_weights[slot] = actual_gathered.tolist()
                            gather_results.append(
                                {
                                    "state_slot": int(slot),
                                    "gathered_values": int(actual_gathered.size),
                                    "max_abs_error": gather_max,
                                    "rms_error": gather_rms,
                                    "tolerance": GATHER_TOLERANCE,
                                    "within_tolerance": True,
                                    "bitwise_equal_to_computed_indexed_values": True,
                                    "reference_gather_contract_verified": True,
                                }
                            )
                            if compute_normalization:
                                actual_normalized = np.empty_like(actual_gathered)
                                status = normalize_function(
                                    actual_gathered.ctypes.data_as(pointer),
                                    TOKENS,
                                    TOP_K,
                                    ROUTER_EPSILON,
                                    actual_normalized.ctypes.data_as(pointer),
                                )
                                if status:
                                    raise ValueError(
                                        f"baseline C router normalization rejected slot {slot}: {status}"
                                    )
                                reference_normalized = normalization_visits[slot]["roles"][
                                    "normalized_weights"
                                ]["values"].reshape(TOKENS, TOP_K)
                                reference_selected = normalization_visits[slot]["roles"][
                                    "selected_weights"
                                ]["values"].reshape(TOKENS, TOP_K)
                                if (
                                    np.max(
                                        np.abs(
                                            actual_gathered.astype(np.float64)
                                            - reference_selected.astype(np.float64)
                                        )
                                    )
                                    > GATHER_TOLERANCE
                                ):
                                    raise AssertionError(
                                        f"computed P1.303 gather exceeds P1.233 input tolerance at slot {slot}"
                                    )
                                sums_f64 = np.sum(
                                    actual_gathered.astype(np.float64),
                                    axis=1,
                                    dtype=np.float64,
                                ).astype(np.float32)
                                denominators_f32 = sums_f64 * np.float32(1.0) + np.float32(
                                    ROUTER_EPSILON
                                )
                                expected_normalized = actual_gathered / denominators_f32[:, None]
                                if not np.array_equal(
                                    actual_normalized.view(np.uint32),
                                    expected_normalized.view(np.uint32),
                                ):
                                    raise AssertionError(
                                        f"computed normalized weights differ from pinned arithmetic oracle at slot {slot}"
                                    )
                                norm_errors = np.abs(
                                    actual_normalized.astype(np.float64)
                                    - reference_normalized.astype(np.float64)
                                )
                                norm_max = float(norm_errors.max())
                                norm_rms = float(np.sqrt(np.mean(norm_errors**2)))
                                if norm_max > GATHER_TOLERANCE:
                                    raise AssertionError(
                                        f"computed normalized weights exceed P1.233 tolerance at slot {slot}: {norm_max}"
                                    )
                                normalized_weights[slot] = actual_normalized.tolist()
                                normalization_results.append(
                                    {
                                        "state_slot": int(slot),
                                        "normalized_values": int(actual_normalized.size),
                                        "bitwise_equal_to_pinned_arithmetic_oracle": True,
                                        "max_abs_error_vs_p1_233": norm_max,
                                        "rms_error_vs_p1_233": norm_rms,
                                        "tolerance": GATHER_TOLERANCE,
                                        "within_tolerance": True,
                                    }
                                )

    return {
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "sigmoid_source_sha256": sha256(sigmoid_source),
        "reference_trace_sha256": TRACE_SHA256,
        "catalog_weight": descriptor,
        "kernel": "baseline scalar C F32 matvec; F64 accumulation of exact F32 products",
        "visits": results,
        "computed_probabilities": probability_results,
        "computed_biased_scores": biased_results,
        "computed_route_ids_by_slot": route_ids,
        "computed_gathered_weights_by_slot": gathered_weights,
        "computed_router_gather": gather_results,
        "computed_normalized_weights_by_slot": normalized_weights,
        "computed_router_normalization": normalization_results,
        "normalization_kernel": {
            "implementation": "shared/inkling_router_normalize.c",
            "sha256": sha256(root / "shared/inkling_router_normalize.c"),
            "contract": "sequential F64 sum rounded to F32; F32 epsilon add; F32 division",
            "compile_isa": "x86-64 baseline with AVX/FMA disabled",
        }
        if compute_normalization
        else None,
        "computed_topk_path": compute_topk,
        "computed_router_gather_path": compute_gather,
        "computed_router_normalization_path": compute_normalization,
        "router_weight_scale": router_weight_scale,
        "router_weight_scale_source_sha256": {
            "src/llama-graph.cpp": sha256(source_root / "src/llama-graph.cpp"),
            "src/models/inkling2.cpp": sha256(source_root / "src/models/inkling2.cpp"),
        }
        if compute_normalization
        else None,
        "probabilities_computed": compute_probabilities,
        "selection_bias_computed": compute_bias,
        "catalog_bias": bias_descriptor if compute_bias else None,
        "full_runtime_claim": False,
        "gpu_claim": False,
        "performance_claim": False,
    }
