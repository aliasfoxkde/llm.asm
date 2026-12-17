#!/usr/bin/env python3
"""Tests for the header-only Q8_0 block-layout inventory check."""

import sys

sys.path.insert(0, "scripts")

from check_gguf_q8_layout import check_inventory


def _inventory(tensors, alignment=32):
    return {
        "architecture": "inkling2_loop",
        "alignment": alignment,
        "tensors": tensors,
    }


def _q8_tensor(name, shape, byte_size):
    return {"name": name, "type_id": 8, "shape": shape, "byte_size": byte_size}


def test_valid_inventory_summarizes_blocks():
    inventory = _inventory(
        [
            _q8_tensor("blk.0.attn_q.weight", [4096, 4096], 4096 * 4096 // 32 * 34),
            _q8_tensor("blk.0.ffn_down.weight", [4096, 1024], 4096 * 1024 // 32 * 34 + 16),
        ]
    )
    summary = check_inventory(inventory)
    assert summary["architecture"] == "inkling2_loop"
    assert summary["tensor_count"] == 2
    assert summary["block_bytes"] == 34
    assert summary["block_elements"] == 32
    first = summary["tensors"][0]
    assert first["elements"] == 4096 * 4096
    assert first["blocks"] == 4096 * 4096 // 32
    assert first["container_padding_bytes"] == 0
    second = summary["tensors"][1]
    assert second["container_padding_bytes"] == 16


def test_non_q8_tensors_ignored():
    inventory = _inventory(
        [
            {"name": "token_embd", "type_id": 0, "shape": [4096], "byte_size": 16384},
            _q8_tensor("blk.0.attn_q.weight", [64, 64], 64 * 64 // 32 * 34),
        ]
    )
    summary = check_inventory(inventory)
    assert summary["tensor_count"] == 1
    assert summary["tensors"][0]["name"] == "blk.0.attn_q.weight"


def test_unaligned_elements_rejected():
    inventory = _inventory([_q8_tensor("bad", [33], 34)])
    try:
        check_inventory(inventory)
    except ValueError as exc:
        assert "block aligned" in str(exc)
    else:
        raise AssertionError("unaligned Q8_0 tensor was not rejected")


def test_oversized_padding_rejected():
    inventory = _inventory([_q8_tensor("bad", [64], 34 * 2 + 32)])
    try:
        check_inventory(inventory)
    except ValueError as exc:
        assert "byte size disagrees" in str(exc)
    else:
        raise AssertionError("padding at or above alignment was not rejected")


def test_undersized_payload_rejected():
    inventory = _inventory([_q8_tensor("bad", [64], 34)])
    try:
        check_inventory(inventory)
    except ValueError as exc:
        assert "byte size disagrees" in str(exc)
    else:
        raise AssertionError("payload smaller than block layout was not rejected")


def test_empty_q8_inventory_rejected():
    inventory = _inventory([{"name": "token_embd", "type_id": 0, "shape": [8], "byte_size": 32}])
    try:
        check_inventory(inventory)
    except ValueError as exc:
        assert "no Q8_0 tensors" in str(exc)
    else:
        raise AssertionError("inventory without Q8_0 tensors was not rejected")


def test_wrong_architecture_rejected():
    inventory = _inventory([_q8_tensor("blk.0.attn_q.weight", [64], 68)])
    inventory["architecture"] = "llama"
    try:
        check_inventory(inventory)
    except ValueError as exc:
        assert "unexpected architecture" in str(exc)
    else:
        raise AssertionError("wrong architecture was not rejected")


if __name__ == "__main__":
    raise SystemExit(0)
