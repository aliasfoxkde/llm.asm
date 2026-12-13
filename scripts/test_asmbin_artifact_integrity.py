#!/usr/bin/env python3
"""Immutable-artifact / mapped-view integrity tests for .asmbin (P8.11).

Proves the immutable-storage contract in
docs/contracts/asmbin-artifact-integrity-v1.md:

* a content digest (SHA-256) detects in-place mutation of a valid artifact;
* the runtime's structural validation rejects malformed headers/sections but
  accepts a structurally valid file whose weight bytes were altered, which is
  the documented limitation (integrity is enforced by digest-pinning tooling,
  not by the runtime load path).
"""

import json
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import export_weights as ew
import numpy as np
from bench_helpers import sha256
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


def make_model(directory):
    model = os.path.join(directory, "model")
    os.mkdir(model)
    rng = np.random.default_rng(20261213)
    tensors = {
        "model.embed_tokens.weight": rng.normal(size=(256, 32)).astype(np.float32),
        "model.norm.weight": np.ones(32, np.float32),
    }
    prefix = "model.layers.0"
    tensors[f"{prefix}.input_layernorm.weight"] = np.ones(32, np.float32)
    tensors[f"{prefix}.post_attention_layernorm.weight"] = np.ones(32, np.float32)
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
        "tie_word_embeddings": True,
        "eos_token_id": 1,
    }
    with open(os.path.join(model, "config.json"), "w") as stream:
        json.dump(cfg, stream)
    vocab = {piece: i for i, piece in enumerate(ew.bytes_to_unicode().values())}
    tokenizer = {"model": {"vocab": vocab, "merges": [], "unk_token": ""}, "added_tokens": []}
    with open(os.path.join(model, "tokenizer.json"), "w") as stream:
        json.dump(tokenizer, stream)
    return model


def mutate_first_weight_byte(path):
    """Flip one byte inside the embedding section (after the 128-byte header)."""
    with open(path, "r+b") as stream:
        stream.seek(ew.HEADER_SIZE + 64)
        byte = stream.read(1)
        stream.seek(ew.HEADER_SIZE + 64)
        stream.write(bytes([byte[0] ^ 0xFF]))


class ArtifactIntegrityTests(unittest.TestCase):
    def build_asmbin(self, directory):
        model = make_model(directory)
        path = os.path.join(directory, "model.asmbin")
        ew.export_model(model, path, 256)
        return path

    def test_digest_detects_in_place_weight_mutation(self):
        with tempfile.TemporaryDirectory() as td:
            path = self.build_asmbin(td)
            before = sha256(Path(path))
            mutate_first_weight_byte(path)
            after = sha256(Path(path))
            self.assertNotEqual(
                before, after, "SHA-256 must change when weight bytes are mutated"
            )

    def test_runtime_accepts_structurally_valid_content_mutated_file(self):
        """Documented limitation: the runtime validates structure, not content."""
        binary = os.environ.get("ASM_BIN")
        if not binary:
            self.skipTest("ASM_BIN not set")
        with tempfile.TemporaryDirectory() as td:
            path = self.build_asmbin(td)
            mutate_first_weight_byte(path)
            result = subprocess.run(
                [binary, "-m", path, "--raw", "--tokens", "1", "-n", "1", "-t", "1"],
                capture_output=True,
                timeout=60,
            )
            self.assertEqual(
                result.returncode,
                0,
                "runtime must accept a structurally valid content-mutated file "
                "(integrity is enforced by digest-pinning tooling, not the runtime)",
            )

    def test_runtime_rejects_structural_corruption(self):
        binary = os.environ.get("ASM_BIN")
        if not binary:
            self.skipTest("ASM_BIN not set")
        with tempfile.TemporaryDirectory() as td:
            path = self.build_asmbin(td)
            with open(path, "r+b") as stream:
                stream.seek(0)
                stream.write(b"XXXX")  # corrupt magic
            result = subprocess.run(
                [binary, "-m", path, "--raw", "--tokens", "1", "-n", "1", "-t", "1"],
                capture_output=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn(b"failed to load .asmbin", result.stderr)

    def test_python_reference_loader_accepts_content_mutation(self):
        """AsmBinModel mirrors the runtime: structural checks only."""
        with tempfile.TemporaryDirectory() as td:
            path = self.build_asmbin(td)
            model = AsmBinModel(path)
            model.close()
            mutate_first_weight_byte(path)
            mutated = AsmBinModel(path)  # must not raise: structure is intact
            mutated.close()


if __name__ == "__main__":
    unittest.main()
