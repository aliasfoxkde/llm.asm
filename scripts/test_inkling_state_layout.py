#!/usr/bin/env python3
"""Tests for pinned Inkling model-derived cache geometry."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from inkling_graph_plan import build_visit_plan
from inkling_loop_reference import InklingLoopConfig
from inkling_state_layout import build_state_layout, resolve_kv_cache_cells
from inkling_tensor_views import InklingTensorCatalog


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"


def load(name: str) -> dict:
    return json.loads((EVIDENCE / name).read_text())


class InklingStateLayoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.inventory = load("2026-12-04-t5500-inkling-iq3s-runtime-tensors.json")
        self.catalog = InklingTensorCatalog.from_evidence(
            load("2026-12-04-inkling-model-manifest.json"), self.inventory,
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
        self.assertEqual(resolve_kv_cache_cells(
            self.layout, kv_size=2048, n_swa=1024, n_seq_max=1,
            n_ubatch=128, unified=False), (2048, 1280))
        self.assertEqual(resolve_kv_cache_cells(
            self.layout, kv_size=2048, n_swa=1024, n_seq_max=2,
            n_ubatch=128, unified=True), (2048, 2048))
        self.assertEqual(resolve_kv_cache_cells(
            self.layout, kv_size=2048, n_swa=1024, n_seq_max=1,
            n_ubatch=128, unified=False, swa_full=True), (2048, 2048))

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
                self.layout, kv_size=2048, n_swa=(1 << 32) - 1,
                n_seq_max=2, n_ubatch=128, unified=True)
        with self.assertRaisesRegex(ValueError, "positive uint32"):
            resolve_kv_cache_cells(
                self.layout, kv_size=1 << 32, n_swa=1024,
                n_seq_max=1, n_ubatch=128, unified=False)


if __name__ == "__main__":
    unittest.main()
