#!/usr/bin/env python3
"""Deterministic tests for the Inkling2Loop slot-mapping reference."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from inkling_loop_reference import InklingLoopConfig, pinned_inkling_mini_config


class InklingLoopReferenceTest(unittest.TestCase):
    def test_pinned_gguf_metadata_builds_the_reference_plan(self) -> None:
        root = Path(__file__).resolve().parents[1]
        inventory = json.loads(
            (
                root / "docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"
            ).read_text()
        )
        config = InklingLoopConfig.from_gguf_metadata(inventory["metadata"])
        self.assertEqual(config, pinned_inkling_mini_config())
        self.assertEqual(len(config.layer_visits()), 48)
        self.assertEqual(config.cache_slot_count, 48)

    def test_metadata_plan_rejects_missing_types_and_unsupported_variation(self) -> None:
        root = Path(__file__).resolve().parents[1]
        inventory = json.loads(
            (
                root / "docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"
            ).read_text()
        )
        metadata = inventory["metadata"]
        for key, value, error in (
            ("inkling2_loop.loop.count", True, "must be an integer"),
            ("inkling2_loop.loop.varying", 0, "must be boolean"),
            ("inkling2_loop.loop.varying", True, "varying loop counts are unsupported"),
        ):
            with self.subTest(key=key, value=value):
                altered = dict(metadata)
                altered[key] = value
                with self.assertRaisesRegex(ValueError, error):
                    InklingLoopConfig.from_gguf_metadata(altered)
        missing = dict(metadata)
        del missing["inkling2_loop.loop.start"]
        with self.assertRaisesRegex(ValueError, "missing required"):
            InklingLoopConfig.from_gguf_metadata(missing)

    def test_pinned_model_visits_and_pass_isolated_state(self) -> None:
        config = pinned_inkling_mini_config()
        visits = config.layer_visits()
        slots = [config.state_slot(layer, pass_index) for layer, pass_index in visits]

        self.assertEqual(config.cache_slot_count, 48)
        self.assertEqual(len(visits), 48)
        self.assertEqual(len(set(slots)), 48)
        self.assertEqual(visits[:6], [(layer, 0) for layer in range(6)])
        self.assertEqual(visits[6:18], [(layer, 0) for layer in range(6, 18)])
        self.assertEqual(visits[18:30], [(layer, 1) for layer in range(6, 18)])
        self.assertEqual(visits[30:42], [(layer, 2) for layer in range(6, 18)])
        self.assertEqual(visits[42:], [(layer, 0) for layer in range(18, 24)])

    def test_loop_passes_alias_physical_weights_but_not_state(self) -> None:
        config = pinned_inkling_mini_config()
        self.assertEqual([config.weight_layer(9)] * 3, [9, 9, 9])
        self.assertEqual([config.state_slot(9, p) for p in range(3)], [9, 27, 39])

    def test_invalid_or_varying_loop_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "varying loop counts"):
            InklingLoopConfig(24, 6, 18, 3, 64, varying=True).validate()
        with self.assertRaisesRegex(ValueError, "loop range"):
            InklingLoopConfig(24, 18, 6, 3, 64).validate()
        with self.assertRaisesRegex(ValueError, "core pass index"):
            pinned_inkling_mini_config().state_slot(9, 3)
        with self.assertRaisesRegex(ValueError, "run once"):
            pinned_inkling_mini_config().state_slot(2, 1)


if __name__ == "__main__":
    unittest.main()
