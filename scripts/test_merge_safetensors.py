#!/usr/bin/env python3
"""Tests for sharded safetensors merging."""

import json
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, "scripts")

import merge_safetensors


def _shard(path: Path, tensors: dict[str, tuple[list, bytes]]) -> None:
    """Write a shard: tensors maps name -> (shape, payload)."""
    header: dict[str, object] = {}
    offset = 0
    for name, (shape, payload) in tensors.items():
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [offset, offset + len(payload)],
        }
        offset += len(payload)
    hb = json.dumps(header).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with path.open("wb") as stream:
        stream.write(struct.pack("<Q", len(hb)))
        stream.write(hb)
        for _, (_, payload) in tensors.items():
            stream.write(payload)


def _read(path: Path) -> tuple[dict, bytes]:
    with path.open("rb") as stream:
        (n,) = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(n))
        return header, stream.read()


def test_merge_rebuilds_offsets_and_payload(tmp_path, capsys):
    shard_a = tmp_path / "a.safetensors"
    shard_b = tmp_path / "b.safetensors"
    _shard(shard_a, {"first": ([4], b"AAAA"), "second": ([2], b"BB")})
    _shard(shard_b, {"third": ([8], b"CCCCCCCC")})
    out = tmp_path / "merged.safetensors"
    sys.argv = ["merge_safetensors", str(out), str(shard_a), str(shard_b)]
    assert merge_safetensors.main() == 0

    header, data = _read(out)
    assert set(header) == {"first", "second", "third"}
    assert header["first"]["data_offsets"] == [0, 4]
    assert header["second"]["data_offsets"] == [4, 6]
    assert header["third"]["data_offsets"] == [6, 14]
    assert data == b"AAAABB" + b"CCCCCCCC"
    assert "merged 3 tensors" in capsys.readouterr().out


def test_metadata_entry_skipped(tmp_path):
    shard = tmp_path / "a.safetensors"
    _shard(shard, {"weight": ([2], b"AB")})
    with shard.open("ab") as stream:
        pass  # payload already written; append a metadata-only shard
    meta_shard = tmp_path / "meta.safetensors"
    header = json.dumps({"__metadata__": {"format": "pt"}}).encode()
    header += b" " * ((8 - len(header) % 8) % 8)
    with meta_shard.open("wb") as stream:
        stream.write(struct.pack("<Q", len(header)))
        stream.write(header)
    out = tmp_path / "merged.safetensors"
    sys.argv = ["merge_safetensors", str(out), str(shard), str(meta_shard)]
    assert merge_safetensors.main() == 0
    merged_header, data = _read(out)
    assert set(merged_header) == {"weight"}
    assert data == b"AB"


def test_truncated_shard_rejected(tmp_path):
    shard = tmp_path / "a.safetensors"
    _shard(shard, {"weight": ([2], b"AB")})
    # Corrupt the header to claim more data than the shard holds.
    with shard.open("rb") as stream:
        (n,) = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(n))
    header["weight"]["data_offsets"] = [0, 999]
    hb = json.dumps(header).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with shard.open("wb") as stream:
        stream.write(struct.pack("<Q", len(hb)))
        stream.write(hb)
        stream.write(b"AB")
    out = tmp_path / "merged.safetensors"
    sys.argv = ["merge_safetensors", str(out), str(shard)]
    with pytest.raises(EOFError):
        merge_safetensors.main()


def test_missing_arguments_prints_usage(tmp_path, capsys):
    sys.argv = ["merge_safetensors"]
    assert merge_safetensors.main() == 2
    assert "Merge sharded" in capsys.readouterr().err
