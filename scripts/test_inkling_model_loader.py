#!/usr/bin/env python3
"""Tests for Inkling model loader."""

from __future__ import annotations

import struct
import tempfile
from pathlib import Path

import pytest
from inkling_model_loader import GGUFReader, InklingModelLoader


def create_synthetic_gguf(path: Path) -> None:
    """Create a minimal synthetic GGUF file for testing."""
    with open(path, "wb") as f:
        # Magic: "GGUF"
        f.write(struct.pack("<I", 0x46554747))
        # Version: 3
        f.write(struct.pack("<I", 3))
        # Tensor count: 2
        f.write(struct.pack("<Q", 2))
        # Metadata KV count: 1
        f.write(struct.pack("<Q", 1))
        # Alignment: 32
        f.write(struct.pack("<Q", 32))

        # Metadata: one key-value pair
        # Key: "general.architecture"
        key = b"general.architecture"
        f.write(struct.pack("<Q", len(key)))
        f.write(key)
        # Type: string (8)
        f.write(struct.pack("<I", 8))
        # Value: "inkling2_loop"
        value = b"inkling2_loop"
        f.write(struct.pack("<Q", len(value)))
        f.write(value)

        # Tensor 1: "blk.0.attn_q.weight"
        name1 = b"blk.0.attn_q.weight"
        f.write(struct.pack("<Q", len(name1)))
        f.write(name1)
        # Dimensions: 2 (4096, 4096)
        f.write(struct.pack("<I", 2))
        f.write(struct.pack("<Q", 4096))
        f.write(struct.pack("<Q", 4096))
        # Type: Q4_K (14)
        f.write(struct.pack("<I", 14))
        # Offset: 0
        f.write(struct.pack("<Q", 0))

        # Tensor 2: "blk.0.attn_k.weight"
        name2 = b"blk.0.attn_k.weight"
        f.write(struct.pack("<Q", len(name2)))
        f.write(name2)
        # Dimensions: 2 (4096, 1024)
        f.write(struct.pack("<I", 2))
        f.write(struct.pack("<Q", 4096))
        f.write(struct.pack("<Q", 1024))
        # Type: Q4_K (14)
        f.write(struct.pack("<I", 14))
        # Offset: 1024
        f.write(struct.pack("<Q", 1024))

        # Dummy tensor data (just some bytes)
        f.write(b"\x00" * 2048)


def test_gguf_reader_header():
    """Test reading GGUF header."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.gguf"
        create_synthetic_gguf(path)

        reader = GGUFReader(path)
        header = reader.read_header()

        assert header.magic == 0x46554747
        assert header.version == 3
        assert header.tensor_count == 2
        assert header.metadata_kv_count == 1
        assert header.alignment == 32


def test_gguf_reader_metadata():
    """Test reading GGUF metadata."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.gguf"
        create_synthetic_gguf(path)

        reader = GGUFReader(path)
        reader.read_header()
        metadata = reader.read_metadata()

        assert "general.architecture" in metadata
        assert metadata["general.architecture"] == "inkling2_loop"


def test_gguf_reader_tensors():
    """Test reading GGUF tensor metadata."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.gguf"
        create_synthetic_gguf(path)

        reader = GGUFReader(path)
        reader.read_header()
        reader.read_metadata()
        tensors = reader.read_tensors()

        assert len(tensors) == 2
        assert tensors[0].name == "blk.0.attn_q.weight"
        assert tensors[0].n_dimensions == 2
        assert tensors[0].dimensions == [4096, 4096]
        assert tensors[0].ggml_type == 14
        assert tensors[0].offset == 0

        assert tensors[1].name == "blk.0.attn_k.weight"
        assert tensors[1].dimensions == [4096, 1024]
        assert tensors[1].offset == 1024


def test_model_loader():
    """Test Inkling model loader."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.gguf"
        create_synthetic_gguf(path)

        loader = InklingModelLoader(path)
        loader.load()

        assert loader.loaded
        assert len(loader.list_tensors()) == 2
        assert "blk.0.attn_q.weight" in loader.list_tensors()
        assert "blk.0.attn_k.weight" in loader.list_tensors()


def test_model_loader_get_tensor():
    """Test getting tensor data."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.gguf"
        create_synthetic_gguf(path)

        loader = InklingModelLoader(path)
        loader.load()

        data = loader.get_tensor("blk.0.attn_q.weight")
        assert data is not None
        assert data.dtype.name == "uint8"

        # Non-existent tensor
        data = loader.get_tensor("nonexistent")
        assert data is None


def test_model_loader_not_loaded():
    """Test error when model not loaded."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.gguf"
        create_synthetic_gguf(path)

        loader = InklingModelLoader(path)

        with pytest.raises(ValueError, match="Model not loaded"):
            loader.list_tensors()

        with pytest.raises(ValueError, match="Model not loaded"):
            loader.get_tensor("test")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
