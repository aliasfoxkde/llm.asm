#!/usr/bin/env python3
"""Tests for metadata-only graph visit and tensor binding."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path
from typing import Any

from inkling_graph_plan import build_visit_plan
from inkling_loop_reference import InklingLoopConfig
from inkling_tensor_views import InklingTensorCatalog

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/history/evidence"


def load(name: str) -> dict:
    return json.loads((EVIDENCE / name).read_text())  # type: ignore[no-any-return]


class InklingGraphPlanTests(unittest.TestCase):
    catalog: Any
    config: Any
    inventory: dict[str, Any]

    def setUp(self) -> None:
        self.inventory = load("2026-12-04-t5500-inkling-iq3s-runtime-tensors.json")
        self.catalog = InklingTensorCatalog.from_evidence(
            load("2026-12-04-inkling-model-manifest.json"),
            self.inventory,
            load("2026-12-05-p1-132-inkling-sidecar-v1.json"),
            load("2026-12-05-p1-122-inkling-tensor-role-map.json"),
        )
        self.config = InklingLoopConfig.from_gguf_metadata(self.inventory["metadata"])

    def test_all_visits_bind_validated_layer_tensors_and_unique_state_slots(self) -> None:
        plan = build_visit_plan(self.catalog, self.config)
        self.assertEqual(len(plan), 48)
        self.assertEqual([visit.visit_index for visit in plan], list(range(48)))
        self.assertEqual(len({visit.state_slot for visit in plan}), 48)
        self.assertTrue(all(visit.tensor_names for visit in plan))
        for layer in range(6, 18):
            visits = [visit for visit in plan if visit.physical_layer == layer]
            self.assertEqual(len(visits), 3)
            self.assertEqual(len({visit.tensor_names for visit in visits}), 1)
            self.assertEqual(len({visit.state_slot for visit in visits}), 3)
            self.assertTrue(all(self.catalog.get(name) for name in visits[0].tensor_names))
        self.assertFalse(self.catalog.payloads_read)
        self.assertFalse(self.catalog.runtime_executable)

    def test_plan_rejects_configuration_drift_and_missing_layer_tensors(self) -> None:
        with self.assertRaisesRegex(ValueError, "differs from validated catalog"):
            build_visit_plan(self.catalog, InklingLoopConfig(24, 6, 18, 2, 64))
        catalog = copy.copy(self.catalog)
        catalog._tensors = {
            name: view for name, view in catalog._tensors.items() if not name.startswith("blk.0.")
        }
        with self.assertRaisesRegex(ValueError, "lacks tensors"):
            build_visit_plan(catalog, self.config)


if __name__ == "__main__":
    unittest.main()
