#!/usr/bin/env python3
"""Tests for check_inkling_model_metadata helpers and validate function."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from check_inkling_model_metadata import _expect, _routing_scale, validate

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = json.loads(
    (ROOT / "docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json").read_text()
)
MANIFEST = json.loads(
    (ROOT / "docs/history/evidence/2026-12-04-inkling-model-manifest.json").read_text()
)


def _check(inventory=None, manifest=None):
    return validate(
        copy.deepcopy(inventory or INVENTORY),
        copy.deepcopy(manifest or MANIFEST),
        "fixture.json",
        "0" * 64,
    )


def test_routing_scale_valid() -> None:
    """_routing_scale parses valid routing strings."""
    result = _routing_scale("sigmoid top-8 routing scale 2.5")
    assert isinstance(result, float)
    assert result == 2.5


def test_routing_scale_invalid() -> None:
    """_routing_scale raises ValueError for invalid strings."""
    with pytest.raises(ValueError):
        _routing_scale("invalid routing")


def test_expect_accepts_matching_value() -> None:
    """_expect passes when the value matches."""
    _expect({"key": 5}, "key", 5)


def test_expect_rejects_missing_key() -> None:
    """_expect raises when the key is absent."""
    with pytest.raises(ValueError, match="missing"):
        _expect({}, "key", 5)


def test_expect_rejects_mismatched_value() -> None:
    """_expect raises when the value differs."""
    with pytest.raises(ValueError, match="mismatch"):
        _expect({"key": 5}, "key", 6)


def test_expect_compares_floats_with_tolerance() -> None:
    """_expect compares float values within tolerance."""
    _expect({"key": 2.5}, "key", 2.5)
    with pytest.raises(ValueError, match="mismatch"):
        _expect({"key": 2.6}, "key", 2.5)


def test_validate_accepts_pinned_fixture() -> None:
    """validate returns the pinned result for the committed fixture."""
    result = _check()
    assert result["architecture"] == "inkling2_loop"
    assert result["validated_tensor_count"] == 704
    assert result["runtime_executable"] is False


def test_validate_rejects_unpinned_candidate() -> None:
    """validate raises when the inventory file is not a pinned candidate."""
    manifest = copy.deepcopy(MANIFEST)
    manifest["gguf_candidates"] = [{"file": "other.gguf", "bytes": 0, "sha256": "0" * 64}]
    with pytest.raises(ValueError, match="not a pinned model candidate"):
        _check(manifest=manifest)


def test_validate_rejects_inventory_hash_mismatch() -> None:
    """validate raises when the recorded inventory hash differs from the candidate."""
    inventory = copy.deepcopy(INVENTORY)
    inventory["artifact_sha256_pinned_not_recomputed"] = "f" * 64
    with pytest.raises(ValueError, match="hash does not match"):
        _check(inventory=inventory)


def test_validate_rejects_unsupported_attention_pattern() -> None:
    """validate raises when the attention pattern description is unsupported."""
    manifest = copy.deepcopy(MANIFEST)
    manifest["base_model"]["config"]["attention_pattern"] = "wrong"
    with pytest.raises(ValueError, match="attention pattern"):
        _check(manifest=manifest)


def test_validate_rejects_unaligned_layer_count() -> None:
    """validate raises when the layer count is not aligned to the six-layer pattern."""
    manifest = copy.deepcopy(MANIFEST)
    manifest["base_model"]["config"]["layers"] = 7
    with pytest.raises(ValueError, match="six-layer attention pattern"):
        _check(manifest=manifest)


def test_validate_rejects_outside_routing_contract() -> None:
    """validate raises when shared experts or routing are outside the pinned contract."""
    manifest = copy.deepcopy(MANIFEST)
    manifest["base_model"]["config"]["routing"] = "linear top-4 routing scale 2.5"
    with pytest.raises(ValueError, match="expert_weights_scale"):
        _check(manifest=manifest)


def test_validate_rejects_nonzero_shared_experts() -> None:
    """validate raises when shared_experts is not zero."""
    manifest = copy.deepcopy(MANIFEST)
    manifest["base_model"]["config"]["shared_experts"] = 1
    with pytest.raises(ValueError, match="routing contract"):
        _check(manifest=manifest)


def test_validate_rejects_tokenizer_template_revision_mismatch() -> None:
    """validate raises when tokenizer/template revisions differ from the model revision."""
    manifest = copy.deepcopy(MANIFEST)
    manifest["base_model"]["chat_template"]["repository_revision"] = "a" * 40
    with pytest.raises(ValueError, match="revisions do not match"):
        _check(manifest=manifest)


def test_validate_rejects_invalid_tokenizer_revision_format() -> None:
    """validate raises when the tokenizer revision is not a 40-char hex string."""
    manifest = copy.deepcopy(MANIFEST)
    manifest["base_model"]["tokenizer"]["repository_revision"] = "xyz"
    with pytest.raises(ValueError, match="revision/hash/size is invalid"):
        _check(manifest=manifest)


def test_validate_rejects_invalid_template_sha256_format() -> None:
    """validate raises when the chat template sha256 is not a 64-char hex string."""
    manifest = copy.deepcopy(MANIFEST)
    manifest["base_model"]["chat_template"]["sha256"] = "zz"
    with pytest.raises(ValueError, match="revision/hash/size is invalid"):
        _check(manifest=manifest)


def test_validate_rejects_nonpositive_tokenizer_bytes() -> None:
    """validate raises when the tokenizer byte size is not positive."""
    manifest = copy.deepcopy(MANIFEST)
    manifest["base_model"]["tokenizer"]["bytes"] = 0
    with pytest.raises(ValueError, match="revision/hash/size is invalid"):
        _check(manifest=manifest)


def test_validate_rejects_list_metadata_mismatch() -> None:
    """validate raises when a list-valued metadata key differs."""
    inventory = copy.deepcopy(INVENTORY)
    inventory["metadata"]["inkling2_loop.attention.head_count"] = [8] * 24
    with pytest.raises(ValueError, match="head_count"):
        _check(inventory=inventory)


def test_validate_rejects_float_metadata_mismatch() -> None:
    """validate raises when a float-valued metadata key differs beyond tolerance."""
    inventory = copy.deepcopy(INVENTORY)
    inventory["metadata"]["inkling2_loop.expert_weights_scale"] = 9.9
    with pytest.raises(ValueError, match="expert_weights_scale"):
        _check(inventory=inventory)
