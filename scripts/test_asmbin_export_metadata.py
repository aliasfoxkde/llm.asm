#!/usr/bin/env python3
"""Exercise legacy export and opt-in v3 metadata emission on a tiny synthetic model."""

import contextlib
import io
import json
import os
import struct
import subprocess
import tempfile
import unittest
from itertools import pairwise

import export_weights as ew
import numpy as np
from asmbin_metadata import (
    DTYPE_F32,
    DTYPE_Q4_0,
    DTYPE_Q8,
    LAYOUT_F32,
    LAYOUT_Q4_0,
    LAYOUT_Q8_SPLIT_F16,
    LAYOUT_Q8_SPLIT_F32,
    TENSOR_IDS,
    decode_table,
)
from q4_0_ref import dequantize_q4_0
from verify_ref import AsmBinModel


def write_safetensors(path, tensors):
    header, blobs, offset = {}, [], 0
    for name, array in tensors.items():
        data = np.ascontiguousarray(array, dtype="<f4").tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        blobs.append(data)
        offset += len(data)
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    with open(path, "wb") as stream:
        stream.write(struct.pack("<Q", len(encoded)) + encoded + b"".join(blobs))


def make_fixture(directory, qk_norm=True, tied=True):
    model = os.path.join(directory, "model")
    os.mkdir(model)
    rng = np.random.default_rng(20261204)
    tensors = {
        "model.embed_tokens.weight": rng.normal(size=(256, 32)).astype(np.float32),
        "model.norm.weight": np.ones(32, np.float32),
    }
    if not tied:
        tensors["lm_head.weight"] = rng.normal(size=(256, 32)).astype(np.float32)
    prefix = "model.layers.0"
    tensors[f"{prefix}.input_layernorm.weight"] = np.ones(32, np.float32)
    tensors[f"{prefix}.post_attention_layernorm.weight"] = np.ones(32, np.float32)
    if qk_norm:
        tensors[f"{prefix}.self_attn.q_norm.weight"] = np.ones(32, np.float32)
        tensors[f"{prefix}.self_attn.k_norm.weight"] = np.ones(32, np.float32)
    for name in (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ):
        tensors[f"{prefix}.{name}.weight"] = rng.normal(size=(32, 32)).astype(np.float32)
    write_safetensors(os.path.join(model, "model.safetensors"), tensors)
    cfg = {
        "hidden_size": 32,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "vocab_size": 256,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e6,
        "tie_word_embeddings": tied,
        "eos_token_id": 1,
    }
    with open(os.path.join(model, "config.json"), "w") as stream:
        json.dump(cfg, stream)
    vocab = {piece: i for i, piece in enumerate(ew.bytes_to_unicode().values())}
    tokenizer = {"model": {"vocab": vocab, "merges": [], "unk_token": ""}, "added_tokens": []}
    with open(os.path.join(model, "tokenizer.json"), "w") as stream:
        json.dump(tokenizer, stream)
    return model


def assert_q4_binary_logits(binary, model_path, expected, directory, label):
    dump_path = os.path.join(directory, f"{label}-logits.bin")
    result = subprocess.run(
        [
            binary,
            "-m",
            model_path,
            "--raw",
            "--tokens",
            "1,2",
            "-n",
            "1",
            "-t",
            "1",
            "--dump-logits",
            dump_path,
        ],
        capture_output=True,
        timeout=60,
    )
    if result.returncode:
        raise AssertionError(
            f"{label} Q4 inference exited {result.returncode}: "
            f"{result.stderr[-500:].decode(errors='replace')}"
        )
    actual = np.fromfile(dump_path, dtype="<f4")
    cosine = float(actual @ expected / (np.linalg.norm(actual) * np.linalg.norm(expected)))
    rmse = float(np.sqrt(np.mean((actual - expected) ** 2)))
    max_abs = float(np.max(np.abs(actual - expected)))
    if "safe" in os.path.basename(binary):
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=2e-4,
            atol=2e-4,
            err_msg=f"{label} SAFE_CPU Q4 logits differ from reference",
        )
    else:
        top1_match = int(actual.argmax()) == int(expected.argmax())
        if not np.isfinite(cosine) or cosine < 0.999 or not top1_match:
            raise AssertionError(
                f"{label} AVX2 Q4 logits mismatch: cosine={cosine:.8g}, "
                f"top1_match={top1_match}, max_abs={max_abs:.8g}"
            )
    print(
        f"PASS {label} {os.path.basename(binary)} logits: cosine={cosine:.9f}, "
        f"rmse={rmse:.8g}, max_abs={max_abs:.8g}, top1_match={actual.argmax() == expected.argmax()}"
    )


class ExportMetadataTests(unittest.TestCase):
    def test_legacy_export_stays_v2_and_v3_round_trips_descriptors(self):
        with tempfile.TemporaryDirectory() as td:
            model_dir = make_fixture(td)
            legacy_path = os.path.join(td, "legacy.asmbin")
            legacy_v1_path = os.path.join(td, "legacy-v1.asmbin")
            v3_path = os.path.join(td, "metadata.asmbin")
            v3_fp32_path = os.path.join(td, "metadata-fp32.asmbin")
            v3_q4_path = os.path.join(td, "metadata-q4.asmbin")
            v3_mixed_path = os.path.join(td, "metadata-mixed.asmbin")
            with contextlib.redirect_stdout(io.StringIO()):
                ew.export_model(model_dir, legacy_path, 256)
                ew.export_model(model_dir, legacy_v1_path, 256, scale_dtype="fp32")
                ew.export_model(model_dir, v3_path, 256, tensor_metadata=True)
                ew.export_model(
                    model_dir, v3_fp32_path, 256, scale_dtype="fp32", tensor_metadata=True
                )
                ew.export_model(
                    model_dir,
                    v3_q4_path,
                    256,
                    tensor_metadata=True,
                    q4_tensors={TENSOR_IDS["q_proj"]},
                )
                ew.export_model(
                    model_dir,
                    v3_mixed_path,
                    256,
                    tensor_metadata=True,
                    q4_tensors={
                        TENSOR_IDS["embedding"],
                        TENSOR_IDS["q_proj"],
                        TENSOR_IDS["up_proj"],
                        TENSOR_IDS["down_proj"],
                    },
                )
            with open(legacy_path, "rb") as stream:
                legacy = stream.read()
            self.assertEqual(struct.unpack_from("<I", legacy, 4)[0], ew.VERSION_V2)
            with open(legacy_v1_path, "rb") as stream:
                legacy_v1 = stream.read()
            self.assertEqual(struct.unpack_from("<I", legacy_v1, 4)[0], ew.VERSION_V1)
            with open(v3_path, "rb") as stream:
                v3 = stream.read()
            with open(v3_fp32_path, "rb") as stream:
                v3_fp32 = stream.read()
            with open(v3_q4_path, "rb") as stream:
                v3_q4 = stream.read()
            with open(v3_mixed_path, "rb") as stream:
                v3_mixed = stream.read()
            self.assertEqual(struct.unpack_from("<I", v3, 4)[0], ew.VERSION_V3)
            offset, size, count, entry_size = struct.unpack_from("<QQII", v3, 128)
            binary = os.environ.get("ASM_BIN")
            q4_test_binary = os.environ.get("ASM_Q4_TEST_BIN") or binary
            if binary:
                runtime_outputs = {}
                for old_path in (legacy_v1_path, legacy_path, v3_path, v3_fp32_path):
                    result = subprocess.run(
                        [binary, "-m", old_path, "--raw", "--tokens", "1", "-n", "1", "-t", "1"],
                        capture_output=True,
                        timeout=60,
                    )
                    self.assertEqual(
                        result.returncode,
                        0,
                        f"{old_path}: {result.stderr[-500:].decode(errors='replace')}",
                    )
                    runtime_outputs[old_path] = result.stdout
                self.assertEqual(
                    runtime_outputs[legacy_path],
                    runtime_outputs[v3_path],
                    "Q8 v3 descriptor dispatch changed generated output from v2",
                )
                for model_path, required in (
                    (legacy_v1_path, ("global_precision=Q8_0_F32_SCALE",)),
                    (legacy_path, ("global_precision=Q8_0_F16_SCALE",)),
                    (v3_fp32_path, ("precision=Q8_0_F32_SCALE",)),
                    (
                        v3_mixed_path,
                        ("precision=Q4_0", "precision=Q8_0_F16_SCALE", "precision=F32"),
                    ),
                ):
                    info = subprocess.run(
                        [binary, "-m", model_path, "--model-info"],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    self.assertEqual(info.returncode, 0, info.stderr)
                    for field in required:
                        self.assertIn(field, info.stdout)
                malformed_cases = []
                bad = bytearray(v3)
                struct.pack_into("<I", bad, offset + 16, 99)  # unknown/noncanonical ID
                malformed_cases.append(bad)
                bad = bytearray(v3)
                struct.pack_into(
                    "<Q", bad, offset + 16 + 24, offset + size
                )  # descriptor escapes tensor area
                malformed_cases.append(bad)
                bad = bytearray(v3)
                bad[offset + 16 + 12] = 1  # embedding must be rank 2
                malformed_cases.append(bad)
                bad = bytearray(v3)
                struct.pack_into(
                    "<HH", bad, offset + 16 + 8, 3, 4
                )  # valid Q4 dtype with malformed shape/length
                malformed_cases.append(bad)
                bad = bytearray(v3)
                struct.pack_into("<I", bad, 144, count - 1)  # extension/table count mismatch
                malformed_cases.append(bad)
                bad = bytearray(v3)
                struct.pack_into("<Q", bad, 104, offset)  # declared file size excludes metadata
                malformed_cases.append(bad)
                bad = bytearray(v3)
                struct.pack_into("<Q", bad, 152, 1)  # reserved header extension bytes
                malformed_cases.append(bad)
                malformed_path = os.path.join(td, "malformed.asmbin")
                for malformed in malformed_cases:
                    with open(malformed_path, "wb") as stream:
                        stream.write(malformed)
                    rejected = subprocess.run(
                        [
                            binary,
                            "-m",
                            malformed_path,
                            "--raw",
                            "--tokens",
                            "1",
                            "-n",
                            "1",
                            "-t",
                            "1",
                        ],
                        capture_output=True,
                        timeout=60,
                    )
                    self.assertEqual(rejected.returncode, 2)
                    self.assertIn(b"invalid .asmbin", rejected.stderr)
            self.assertEqual(entry_size, 40)
            self.assertEqual(size, 16 + count * entry_size)
            self.assertLess(len(v3) - offset - size, 64)
            table = decode_table(v3[offset : offset + size], len(v3))
            self.assertEqual(len(table), count)
            self.assertEqual(count, 13)
            self.assertTrue(all(item.offset + item.length <= offset for item in table))
            self.assertEqual({item.tensor_id for item in table}, set(range(1, 14)))
            q4_offset, q4_size, q4_count, _ = struct.unpack_from("<QQII", v3_q4, 128)
            q4_table = decode_table(v3_q4[q4_offset : q4_offset + q4_size], len(v3_q4))
            q4_proj = next(item for item in q4_table if item.tensor_id == TENSOR_IDS["q_proj"])
            self.assertEqual(
                (q4_proj.dtype, q4_proj.layout, q4_proj.dims, q4_proj.length),
                (DTYPE_Q4_0, LAYOUT_Q4_0, (32, 32), 32 * 18),
            )
            self.assertEqual(q4_count, len(q4_table))
            mixed_offset, mixed_size, mixed_count, _ = struct.unpack_from("<QQII", v3_mixed, 128)
            mixed_table = decode_table(
                v3_mixed[mixed_offset : mixed_offset + mixed_size], len(v3_mixed)
            )
            expected_q4_ids = {
                TENSOR_IDS["embedding"],
                TENSOR_IDS["q_proj"],
                TENSOR_IDS["up_proj"],
                TENSOR_IDS["down_proj"],
            }
            self.assertEqual(mixed_count, len(mixed_table))
            self.assertEqual(
                {item.tensor_id for item in mixed_table if item.dtype == DTYPE_Q4_0},
                expected_q4_ids,
            )
            self.assertTrue(
                all(item.layout == LAYOUT_Q4_0 for item in mixed_table if item.dtype == DTYPE_Q4_0)
            )
            self.assertTrue(
                all(
                    item.dtype == DTYPE_Q8
                    and item.layout in (LAYOUT_Q8_SPLIT_F16, LAYOUT_Q8_SPLIT_F32)
                    for item in mixed_table
                    if item.tensor_id in {6, 7, 8, 9, 10, 11, 12}
                    and item.tensor_id not in expected_q4_ids
                )
            )
            self.assertTrue(
                all(
                    item.dtype == DTYPE_F32 and item.layout == LAYOUT_F32
                    for item in mixed_table
                    if item.tensor_id in {2, 3, 4, 5, 13}
                )
            )
            ordered = sorted(mixed_table, key=lambda item: item.offset)
            self.assertTrue(all(a.offset + a.length <= b.offset for a, b in pairwise(ordered)))
            self.assertTrue(all(item.offset + item.length <= mixed_offset for item in mixed_table))
            if q4_test_binary:
                q4_model = AsmBinModel(v3_q4_path)
                try:
                    q4_k = np.zeros((1, 2, 2, 32), dtype=np.float32)
                    q4_v = np.zeros_like(q4_k)
                    q4_model.forward_token(1, 0, q4_k, q4_v, compute_logits=False)
                    q4_logits = q4_model.forward_token(2, 1, q4_k, q4_v)
                    assert_q4_binary_logits(
                        q4_test_binary, v3_q4_path, q4_logits, td, "q4-q-projection"
                    )
                finally:
                    q4_model.close()
            if binary:
                qproj_index = next(
                    i
                    for i, item in enumerate(mixed_table)
                    if item.tensor_id == TENSOR_IDS["q_proj"]
                )
                for field_offset, value in (
                    (
                        mixed_offset + 16 + qproj_index * 40 + 32,
                        mixed_table[qproj_index].length - 1,
                    ),
                    (
                        mixed_offset + 16 + qproj_index * 40 + 24,
                        mixed_table[qproj_index].offset + 1,
                    ),
                ):
                    malformed = bytearray(v3_mixed)
                    struct.pack_into("<Q", malformed, field_offset, value)
                    malformed_path = os.path.join(td, "malformed-mixed.asmbin")
                    with open(malformed_path, "wb") as stream:
                        stream.write(malformed)
                    rejected = subprocess.run(
                        [
                            binary,
                            "-m",
                            malformed_path,
                            "--raw",
                            "--tokens",
                            "1",
                            "-n",
                            "1",
                            "-t",
                            "1",
                        ],
                        capture_output=True,
                        timeout=60,
                    )
                    self.assertEqual(rejected.returncode, 2)
                    self.assertIn(b"tensor metadata malformed", rejected.stderr)
            mixed_model = AsmBinModel(v3_mixed_path)
            try:
                manifest = {
                    (item["tensor_id"], item["layer"]): item["precision"]
                    for item in mixed_model.precision_manifest
                }
                self.assertEqual(len(manifest), len(mixed_table))
                self.assertEqual(
                    set(manifest), {(item.tensor_id, item.layer) for item in mixed_table}
                )
                for item in mixed_table:
                    self.assertEqual(
                        manifest[(item.tensor_id, item.layer)],
                        mixed_model._precision_name(item.dtype, item.layout),
                    )
                self.assertEqual(manifest[(TENSOR_IDS["embedding"], 0xFFFFFFFF)], "Q4_0")
                self.assertEqual(manifest[(TENSOR_IDS["q_proj"], 0)], "Q4_0")
                self.assertEqual(manifest[(TENSOR_IDS["k_proj"], 0)], "Q8_0_F16_SCALE")
                self.assertEqual(manifest[(TENSOR_IDS["input_norm"], 0)], "F32")
                rng = np.random.default_rng(0x11204)
                vectors = {
                    TENSOR_IDS["embedding"]: mixed_model.emb_weight,
                    TENSOR_IDS["q_proj"]: mixed_model.layers[0]["q_proj"],
                    TENSOR_IDS["up_proj"]: mixed_model.layers[0]["up_proj"],
                    TENSOR_IDS["down_proj"]: mixed_model.layers[0]["down_proj"],
                }
                for tensor_id, weight in vectors.items():
                    desc = next(
                        item
                        for item in mixed_table
                        if item.tensor_id == tensor_id and item.dtype == DTYPE_Q4_0
                    )
                    activation = rng.normal(size=desc.dims[1]).astype(np.float32)
                    blocks_per_row = desc.dims[1] // 32
                    row_bytes = blocks_per_row * 18
                    source = mixed_model.buf[desc.offset : desc.offset + desc.length]
                    decoded = np.stack(
                        [
                            np.asarray(
                                dequantize_q4_0(source[row * row_bytes : (row + 1) * row_bytes]),
                                dtype=np.float32,
                            )
                            for row in range(desc.dims[0])
                        ]
                    )
                    expected = decoded @ activation
                    actual = mixed_model.matvec_weight(weight, activation)
                    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
                decoded_q4 = {}
                for weight in vectors.values():
                    tensor_id = next(
                        tid for tid, candidate in vectors.items() if candidate is weight
                    )
                    desc = next(item for item in mixed_table if item.tensor_id == tensor_id)
                    row_bytes = (desc.dims[1] // 32) * 18
                    source = mixed_model.buf[desc.offset : desc.offset + desc.length]
                    decoded_q4[id(weight)] = np.stack(
                        [
                            np.asarray(
                                dequantize_q4_0(source[row * row_bytes : (row + 1) * row_bytes]),
                                dtype=np.float32,
                            )
                            for row in range(desc.dims[0])
                        ]
                    )
                actual_k = np.zeros((1, 2, 2, 32), dtype=np.float32)
                actual_v = np.zeros_like(actual_k)
                mixed_model.forward_token(1, 0, actual_k, actual_v, compute_logits=False)
                logits = mixed_model.forward_token(2, 1, actual_k, actual_v)
                self.assertEqual(logits.shape, (256,))
                self.assertTrue(np.isfinite(logits).all())

                base_matvec = AsmBinModel.matvec_weight
                mixed_model.matvec_weight = lambda weight, x: (
                    decoded_q4[id(weight)] @ x
                    if weight["dtype"] == DTYPE_Q4_0
                    else base_matvec(weight, x)
                )
                base_dequant = AsmBinModel.dequant_weight_row
                mixed_model.dequant_weight_row = lambda weight, row: (
                    decoded_q4[id(weight)][row]
                    if weight["dtype"] == DTYPE_Q4_0
                    else base_dequant(weight, row)
                )
                oracle_k = np.zeros_like(actual_k)
                oracle_v = np.zeros_like(actual_v)
                mixed_model.forward_token(1, 0, oracle_k, oracle_v, compute_logits=False)
                oracle_logits = mixed_model.forward_token(2, 1, oracle_k, oracle_v)
                np.testing.assert_allclose(logits, oracle_logits, rtol=2e-4, atol=2e-4)
                if q4_test_binary:
                    assert_q4_binary_logits(
                        q4_test_binary, v3_mixed_path, oracle_logits, td, "mixed-tied"
                    )
                    all_tied_q4_path = os.path.join(td, "metadata-all-q4.asmbin")
                    all_q4_ids = {TENSOR_IDS["embedding"], *range(6, 13)}
                    with contextlib.redirect_stdout(io.StringIO()):
                        ew.export_model(
                            model_dir,
                            all_tied_q4_path,
                            256,
                            tensor_metadata=True,
                            q4_tensors=all_q4_ids,
                        )
                    all_tied = AsmBinModel(all_tied_q4_path)
                    try:
                        all_k = np.zeros((1, 2, 2, 32), dtype=np.float32)
                        all_v = np.zeros_like(all_k)
                        all_tied.forward_token(1, 0, all_k, all_v, compute_logits=False)
                        all_logits = all_tied.forward_token(2, 1, all_k, all_v)
                        assert_q4_binary_logits(
                            q4_test_binary, all_tied_q4_path, all_logits, td, "all-q4-tied"
                        )
                    finally:
                        all_tied.close()
            finally:
                if "source" in locals():
                    del source
                if "vectors" in locals():
                    del vectors
                if "weight" in locals():
                    del weight
                mixed_model.close()
            model = AsmBinModel(v3_path)
            try:
                self.assertEqual(model.version, 3)
                self.assertEqual(model.tensor_descriptors, table)
                self.assertEqual(len(model.layers), 1)
                self.assertEqual(model.emb_q.shape, (256, 32))
            finally:
                model.close()
            model = AsmBinModel(v3_fp32_path)
            try:
                self.assertEqual(model.version, 3)
                self.assertFalse(model.fp16_scales)
                self.assertTrue(
                    all(item.layout != 2 for item in model.tensor_descriptors if item.dtype == 2)
                )
            finally:
                model.close()
            untied_dir = os.path.join(td, "untied")
            os.mkdir(untied_dir)
            untied_model = make_fixture(untied_dir, qk_norm=False, tied=False)
            untied_path = os.path.join(td, "metadata-untied.asmbin")
            with contextlib.redirect_stdout(io.StringIO()):
                ew.export_model(untied_model, untied_path, 256, tensor_metadata=True)
            untied = AsmBinModel(untied_path)
            try:
                self.assertFalse(untied.tied)
                self.assertFalse(untied.qk_norm)
                self.assertEqual(len(untied.tensor_descriptors), 14)
                self.assertEqual(
                    {item.tensor_id for item in untied.tensor_descriptors}, set(range(1, 15))
                )
            finally:
                untied.close()
            if binary:
                result = subprocess.run(
                    [binary, "-m", untied_path, "--raw", "--tokens", "1", "-n", "1", "-t", "1"],
                    capture_output=True,
                    timeout=60,
                )
                self.assertEqual(
                    result.returncode, 0, result.stderr[-500:].decode(errors="replace")
                )
            if q4_test_binary:
                untied_q4_path = os.path.join(td, "metadata-untied-q4.asmbin")
                with contextlib.redirect_stdout(io.StringIO()):
                    ew.export_model(
                        untied_model,
                        untied_q4_path,
                        256,
                        tensor_metadata=True,
                        q4_tensors={TENSOR_IDS["embedding"], TENSOR_IDS["lm_head"]},
                    )
                untied_q4 = AsmBinModel(untied_q4_path)
                try:
                    untied_k = np.zeros((1, 2, 2, 32), dtype=np.float32)
                    untied_v = np.zeros_like(untied_k)
                    untied_q4.forward_token(1, 0, untied_k, untied_v, compute_logits=False)
                    untied_logits = untied_q4.forward_token(2, 1, untied_k, untied_v)
                    assert_q4_binary_logits(
                        q4_test_binary, untied_q4_path, untied_logits, td, "untied"
                    )
                    info = subprocess.run(
                        [binary, "-m", untied_q4_path, "--model-info"],  # type: ignore[list-item]
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    self.assertEqual(info.returncode, 0, info.stderr)
                    self.assertIn("tensor_id=14 layer=4294967295 precision=Q4_0", info.stdout)
                finally:
                    untied_q4.close()
                all_untied_q4_path = os.path.join(td, "metadata-untied-all-q4.asmbin")
                with contextlib.redirect_stdout(io.StringIO()):
                    ew.export_model(
                        untied_model,
                        all_untied_q4_path,
                        256,
                        tensor_metadata=True,
                        q4_tensors={TENSOR_IDS["embedding"], TENSOR_IDS["lm_head"], *range(6, 13)},
                    )
                all_untied = AsmBinModel(all_untied_q4_path)
                try:
                    all_k = np.zeros((1, 2, 2, 32), dtype=np.float32)
                    all_v = np.zeros_like(all_k)
                    all_untied.forward_token(1, 0, all_k, all_v, compute_logits=False)
                    all_logits = all_untied.forward_token(2, 1, all_k, all_v)
                    assert_q4_binary_logits(
                        q4_test_binary, all_untied_q4_path, all_logits, td, "all-q4-untied"
                    )
                finally:
                    all_untied.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
