#!/usr/bin/env python3
"""Tests for pinned Inkling model-derived cache geometry."""

from __future__ import annotations

import copy
import json
import unittest
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from typing import Any

from inkling_graph_plan import build_visit_plan
from inkling_loop_reference import InklingLoopConfig
from inkling_state_layout import (
    _layer_values,
    _positive_int,
    build_conv_state_slices,
    build_state_layout,
    resolve_kv_cache_cells,
)
from inkling_tensor_views import InklingTensorCatalog

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"


def load(name: str) -> dict:
    return json.loads((EVIDENCE / name).read_text())  # type: ignore[no-any-return]


class InklingStateLayoutTests(unittest.TestCase):
    catalog: Any
    inventory: dict[str, Any]
    layout: Any
    visits: Any

    def setUp(self) -> None:
        self.inventory = load("2026-12-04-t5500-inkling-iq3s-runtime-tensors.json")
        self.catalog = InklingTensorCatalog.from_evidence(
            load("2026-12-04-inkling-model-manifest.json"),
            self.inventory,
            load("2026-12-05-p1-132-inkling-sidecar-v1.json"),
            load("2026-12-05-p1-122-inkling-tensor-role-map.json"),
        )
        config = InklingLoopConfig.from_gguf_metadata(self.inventory["metadata"])
        self.visits = build_visit_plan(self.catalog, config)
        self.layout = build_state_layout(self.inventory["metadata"], self.visits)

    def test_pinned_layer_slot_state_geometry(self) -> None:
        layout = self.layout
        self.assertEqual((layout.physical_layers, layout.cache_slots), (24, 48))
        self.assertEqual((layout.full_attention_slots, layout.swa_slots), (8, 40))
        self.assertEqual(layout.shortconv_cache_length, 4)
        self.assertEqual(layout.max_shortconv_channels, 6656)
        self.assertEqual(layout.recurrent_elements_per_slot, 19968)
        self.assertEqual(layout.recurrent_f32_bytes_per_slot, 79872)
        self.assertEqual(layout.recurrent_f32_bytes_per_sequence, 3833856)
        self.assertEqual(layout.base_kv_elements_per_cell, 16384)
        self.assertEqual(layout.swa_kv_elements_per_cell, 81920)
        self.assertTrue(all(slot.key_elements_per_token == 1024 for slot in layout.slots))
        self.assertTrue(all(slot.value_elements_per_token == 1024 for slot in layout.slots))
        self.assertFalse(self.catalog.payloads_read)

    def test_kv_capacity_uses_upstream_swa_padding_rule(self) -> None:
        self.assertEqual(
            resolve_kv_cache_cells(
                self.layout, kv_size=2048, n_swa=1024, n_seq_max=1, n_ubatch=128, unified=False
            ),
            (2048, 1280),
        )
        self.assertEqual(
            resolve_kv_cache_cells(
                self.layout, kv_size=2048, n_swa=1024, n_seq_max=2, n_ubatch=128, unified=True
            ),
            (2048, 2048),
        )
        self.assertEqual(
            resolve_kv_cache_cells(
                self.layout,
                kv_size=2048,
                n_swa=1024,
                n_seq_max=1,
                n_ubatch=128,
                unified=False,
                swa_full=True,
            ),
            (2048, 2048),
        )

    def test_convolution_slices_cover_every_physical_layer_without_overlap(self) -> None:
        slices = build_conv_state_slices(self.inventory["metadata"], self.catalog)
        self.assertEqual(len(slices), 24 * 4)
        self.assertEqual(max(item.channel_end for item in slices), 6656)
        by_layer = {}  # type: ignore[var-annotated]
        for item in slices:
            by_layer.setdefault(item.physical_layer, []).append(item)
        for _layer, items in by_layer.items():
            ordered = sorted(items, key=lambda item: item.channel_offset)
            self.assertEqual(ordered[0].channel_offset, 0)
            self.assertEqual(ordered[-1].channel_end, 6656)
            for left, right in pairwise(ordered):
                self.assertEqual(left.channel_end, right.channel_offset)
        layer5 = {item.operation: item for item in by_layer[5]}
        self.assertEqual(
            [
                (layer5[key].channel_offset, layer5[key].channel_end)
                for key in ("attn_k", "attn_v", "attn_post", "ffn_post")
            ],
            [(0, 1024), (1024, 2048), (2048, 4352), (4352, 6656)],
        )
        self.assertEqual(layer5["attn_k"].dynamic_tensor_name, "blk.5.attn_k_conv_proj.weight")
        self.assertEqual(layer5["attn_v"].dynamic_tensor_name, "blk.5.attn_v_conv_proj.weight")
        swa = {item.operation: item for item in by_layer[0]}
        self.assertIsNone(swa["attn_k"].dynamic_tensor_name)
        self.assertIsNone(swa["attn_v"].dynamic_tensor_name)

    def test_convolution_slices_reject_missing_dynamic_tensors_and_descriptor_drift(self) -> None:
        metadata = self.inventory["metadata"]
        missing = copy.copy(self.catalog)
        missing._tensors = dict(self.catalog._tensors)
        del missing._tensors["blk.5.attn_k_conv_proj.weight"]
        with self.assertRaisesRegex(ValueError, "presence differs"):
            build_conv_state_slices(metadata, missing)

        drifted = copy.copy(self.catalog)
        drifted._tensors = dict(self.catalog._tensors)
        name = "blk.5.attn_v_conv.weight"
        drifted._tensors[name] = replace(drifted.get(name), shape=(4, 1025))
        with self.assertRaisesRegex(ValueError, "type/shape"):
            build_conv_state_slices(metadata, drifted)

        changed = copy.deepcopy(metadata)
        changed["inkling2_loop.attention.head_count_kv"][5] = 9
        with self.assertRaisesRegex(ValueError, "type/shape"):
            build_conv_state_slices(changed, self.catalog)

    def test_malformed_model_dimensions_and_capacity_overflow_reject(self) -> None:
        mutations = (
            ("inkling2_loop.attention.sliding_window_pattern", [True]),
            ("inkling2_loop.attention.key_length_swa", 0),
            ("inkling2_loop.shortconv.l_cache", 1),
        )
        for key, value in mutations:
            with self.subTest(key=key):
                metadata = copy.deepcopy(self.inventory["metadata"])
                metadata[key] = value
                with self.assertRaises(ValueError):
                    build_state_layout(metadata, self.visits)
        with self.assertRaisesRegex(ValueError, "overflows uint32"):
            resolve_kv_cache_cells(
                self.layout,
                kv_size=2048,
                n_swa=(1 << 32) - 1,
                n_seq_max=2,
                n_ubatch=128,
                unified=True,
            )
        with self.assertRaisesRegex(ValueError, "positive uint32"):
            resolve_kv_cache_cells(
                self.layout, kv_size=1 << 32, n_swa=1024, n_seq_max=1, n_ubatch=128, unified=False
            )

    def test_positive_int_helper_rejects_invalid_values(self) -> None:
        """_positive_int rejects missing, zero, negative, and non-integer values."""
        with self.assertRaisesRegex(ValueError, "positive integer"):
            _positive_int({}, "x")
        with self.assertRaisesRegex(ValueError, "positive integer"):
            _positive_int({"x": 0}, "x")
        with self.assertRaisesRegex(ValueError, "positive integer"):
            _positive_int({"x": -1}, "x")
        with self.assertRaisesRegex(ValueError, "positive integer"):
            _positive_int({"x": "3"}, "x")
        self.assertEqual(_positive_int({"x": 3}, "x"), 3)

    def test_layer_values_helper_rejects_invalid_values(self) -> None:
        """_layer_values rejects missing, wrong-length, and non-positive lists."""
        with self.assertRaisesRegex(ValueError, "one value per physical layer"):
            _layer_values({}, "x", 2)
        with self.assertRaisesRegex(ValueError, "one value per physical layer"):
            _layer_values({"x": [1]}, "x", 2)
        with self.assertRaisesRegex(ValueError, "positive integers"):
            _layer_values({"x": [1, 0]}, "x", 2)
        with self.assertRaisesRegex(ValueError, "positive integers"):
            _layer_values({"x": [1, "2"]}, "x", 2)
        self.assertEqual(_layer_values({"x": [1, 2]}, "x", 2), [1, 2])

    def test_state_layout_rejects_cache_length_outside_limits(self) -> None:
        """build_state_layout rejects a short-conv cache length outside upstream limits."""
        for cache_length in (1, 65):
            with self.subTest(cache_length=cache_length):
                metadata = copy.deepcopy(self.inventory["metadata"])
                metadata["inkling2_loop.shortconv.l_cache"] = cache_length
                with self.assertRaisesRegex(ValueError, "outside upstream limits"):
                    build_state_layout(metadata, self.visits)

    def test_state_layout_rejects_non_boolean_pattern(self) -> None:
        """build_state_layout rejects a sliding-window pattern without booleans."""
        metadata = copy.deepcopy(self.inventory["metadata"])
        metadata["inkling2_loop.attention.sliding_window_pattern"] = [1] * 24
        with self.assertRaisesRegex(ValueError, "one boolean per physical layer"):
            build_state_layout(metadata, self.visits)

    def test_state_layout_rejects_key_value_dimension_mismatch(self) -> None:
        """build_state_layout rejects mismatched key/value head dimensions."""
        metadata = copy.deepcopy(self.inventory["metadata"])
        metadata["inkling2_loop.attention.value_length"] = 1
        with self.assertRaisesRegex(ValueError, "matching key/value head dimensions"):
            build_state_layout(metadata, self.visits)

    def test_state_layout_rejects_wrong_visit_count(self) -> None:
        """build_state_layout rejects a visit plan that is not the 48-visit plan."""
        with self.assertRaisesRegex(ValueError, "48-visit"):
            build_state_layout(self.inventory["metadata"], self.visits[:10])

    def test_conv_slices_reject_key_value_mismatch_and_bad_pattern(self) -> None:
        """build_conv_state_slices rejects K/V mismatch and non-boolean patterns."""
        metadata = copy.deepcopy(self.inventory["metadata"])
        metadata["inkling2_loop.attention.value_length"] = 1
        with self.assertRaisesRegex(ValueError, "matching head widths"):
            build_conv_state_slices(metadata, self.catalog)
        metadata = copy.deepcopy(self.inventory["metadata"])
        metadata["inkling2_loop.attention.sliding_window_pattern"] = [1] * 24
        with self.assertRaisesRegex(ValueError, "one boolean per physical layer"):
            build_conv_state_slices(metadata, self.catalog)

    def test_conv_slices_reject_nonpositive_history(self) -> None:
        """build_conv_state_slices rejects a cache length that leaves no history."""
        metadata = copy.deepcopy(self.inventory["metadata"])
        metadata["inkling2_loop.shortconv.l_cache"] = 1
        with self.assertRaisesRegex(ValueError, "positive history"):
            build_conv_state_slices(metadata, self.catalog)

    def test_kv_cache_cells_reject_non_boolean_flags(self) -> None:
        """resolve_kv_cache_cells rejects non-boolean unified/swa_full flags."""
        base = {"kv_size": 2048, "n_swa": 1024, "n_seq_max": 1, "n_ubatch": 128, "unified": False}
        with self.assertRaisesRegex(ValueError, "must be booleans"):
            resolve_kv_cache_cells(self.layout, **{**base, "unified": "yes"})
        with self.assertRaisesRegex(ValueError, "must be booleans"):
            resolve_kv_cache_cells(self.layout, **{**base, "swa_full": "yes"})

    def test_kv_cache_cells_reject_nonpositive_dimensions(self) -> None:
        """resolve_kv_cache_cells rejects non-positive uint32 dimensions."""
        base = {"kv_size": 2048, "n_swa": 1024, "n_seq_max": 1, "n_ubatch": 128, "unified": False}
        with self.assertRaisesRegex(ValueError, "positive uint32"):
            resolve_kv_cache_cells(self.layout, **{**base, "kv_size": 0})
        with self.assertRaisesRegex(ValueError, "positive uint32"):
            resolve_kv_cache_cells(self.layout, **{**base, "n_seq_max": -1})

    def test_kv_cache_cells_reject_capacity_overflows(self) -> None:
        """resolve_kv_cache_cells rejects sliding-window and padded capacity overflows."""
        uint32_max = (1 << 32) - 1
        with self.assertRaisesRegex(ValueError, "sliding-window cache capacity overflows"):
            resolve_kv_cache_cells(
                self.layout,
                kv_size=2048,
                n_swa=uint32_max,
                n_seq_max=2,
                n_ubatch=128,
                unified=True,
            )
        with self.assertRaisesRegex(ValueError, "padded sliding-window cache capacity overflows"):
            resolve_kv_cache_cells(
                self.layout,
                kv_size=uint32_max,
                n_swa=uint32_max - 128,
                n_seq_max=1,
                n_ubatch=128,
                unified=False,
            )

    def test_kv_cache_cells_swa_full_uses_kv_size(self) -> None:
        """resolve_kv_cache_cells returns kv_size for both cells when swa_full is set."""
        self.assertEqual(
            resolve_kv_cache_cells(
                self.layout,
                kv_size=2048,
                n_swa=1024,
                n_seq_max=1,
                n_ubatch=128,
                unified=False,
                swa_full=True,
            ),
            (2048, 2048),
        )


if __name__ == "__main__":
    unittest.main()
