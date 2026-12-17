#!/usr/bin/env python3
"""Tests for the GGUF inventory vs C API dump crosscheck."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, "scripts")

import check_gguf_crosscheck


def _inventory(tensors, data_offset=4096, arch="inkling2_loop"):
    return {
        "data_offset": data_offset,
        "metadata": {"general.architecture": arch},
        "tensor_count": len(tensors),
        "tensors": tensors,
    }


def _tensor(name, shape, type_id, offset, byte_size):
    return {
        "name": name,
        "shape": shape,
        "type_id": type_id,
        "offset": offset,
        "byte_size": byte_size,
    }


def _meta_line(version=2, alignment=32, data_offset=4096, arch="inkling2_loop", count=1):
    return f"#meta\tversion\t{version}\talignment\t{alignment}\textra\t{data_offset}\textra\t{arch}\textra\t{count}"


def _run(tmp_path: Path, inventory: dict, dump_lines: list[str]) -> None:
    inv_path = tmp_path / "inventory.json"
    dump_path = tmp_path / "dump.tsv"
    inv_path.write_text(json.dumps(inventory), encoding="utf-8")
    dump_path.write_text("\n".join(dump_lines) + "\n", encoding="utf-8")
    sys.argv = ["check_gguf_crosscheck", str(inv_path), str(dump_path)]
    check_gguf_crosscheck.main()


def test_matching_inventory_passes(tmp_path, capsys):
    tensor = _tensor("blk.0.attn_q.weight", [64, 64], 8, 4096, 68)
    _run(
        tmp_path,
        _inventory([tensor]),
        [
            _meta_line(count=1),
            "blk.0.attn_q.weight\t8\t64,64\t4096\t68",
        ],
    )
    assert "PASS" in capsys.readouterr().out


def test_missing_meta_header_rejected(tmp_path):
    with pytest.raises(SystemExit):
        _run(tmp_path, _inventory([_tensor("t", [8], 8, 4096, 34)]), ["no header"])


def test_malformed_meta_header_rejected(tmp_path):
    with pytest.raises(SystemExit):
        _run(tmp_path, _inventory([_tensor("t", [8], 8, 4096, 34)]), ["#meta\twrong\t2"])


def test_data_offset_mismatch_rejected(tmp_path):
    with pytest.raises(SystemExit):
        _run(
            tmp_path,
            _inventory([_tensor("t", [8], 8, 4096, 34)], data_offset=8192),
            [_meta_line(data_offset=4096), "t\t8\t8\t4096\t34"],
        )


def test_architecture_mismatch_rejected(tmp_path):
    with pytest.raises(SystemExit):
        _run(
            tmp_path,
            _inventory([_tensor("t", [8], 8, 4096, 34)], arch="llama"),
            [_meta_line(arch="inkling2_loop"), "t\t8\t8\t4096\t34"],
        )


def test_tensor_count_mismatch_rejected(tmp_path):
    with pytest.raises(SystemExit):
        _run(
            tmp_path,
            _inventory([_tensor("t", [8], 8, 4096, 34)]),
            [_meta_line(count=2), "t\t8\t8\t4096\t34"],
        )


def test_duplicate_c_api_tensor_rejected(tmp_path):
    with pytest.raises(SystemExit):
        _run(
            tmp_path,
            _inventory([_tensor("t", [8], 8, 4096, 34)]),
            [_meta_line(), "t\t8\t8\t4096\t34", "t\t8\t8\t4096\t34"],
        )


def test_unaligned_offset_rejected(tmp_path):
    with pytest.raises(SystemExit):
        _run(
            tmp_path,
            _inventory([_tensor("t", [8], 8, 4097, 34)]),
            [_meta_line(), "t\t8\t8\t4097\t34"],
        )


def test_field_mismatch_rejected(tmp_path):
    with pytest.raises(SystemExit):
        _run(
            tmp_path,
            _inventory([_tensor("t", [8], 8, 4096, 34)]),
            [_meta_line(), "t\t8\t8\t4096\t68"],
        )
