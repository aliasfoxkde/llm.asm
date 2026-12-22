"""Test read_capture function in verify_inkling_layer1_moe_ffn."""

import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

sys.path.insert(0, "scripts")
from verify_inkling_layer1_moe_ffn import read_capture


def test_read_capture_basic():
    """Test read_capture with a simple TSV file."""
    with NamedTemporaryFile(mode="w", delete=False, suffix=".tsv") as f:
        f.write("key1\tvalue1\nkey2\tvalue2\n")
        f.flush()
        try:
            metadata, stages = read_capture(Path(f.name))
            assert isinstance(metadata, dict)
            assert isinstance(stages, dict)
            assert metadata["key1"] == "value1"
            assert metadata["key2"] == "value2"
            assert len(stages) == 0
        finally:
            Path(f.name).unlink()


def test_read_capture_with_stages():
    """Test read_capture with stage data."""
    with NamedTemporaryFile(mode="w", delete=False, suffix=".tsv") as f:
        f.write("key1\tvalue1\n")
        f.write("[stage1]\n")
        f.write("field1\tvalue1\n")
        f.flush()
        try:
            metadata, stages = read_capture(Path(f.name))
            assert isinstance(metadata, dict)
            assert isinstance(stages, dict)
            assert metadata["key1"] == "value1"
        finally:
            Path(f.name).unlink()
