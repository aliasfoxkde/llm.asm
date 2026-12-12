"""Metadata-only Inkling graph visit plan bound to validated tensor views."""

from __future__ import annotations

from dataclasses import dataclass

from inkling_loop_reference import InklingLoopConfig
from inkling_tensor_views import InklingTensorCatalog


@dataclass(frozen=True)
class GraphVisit:
    visit_index: int
    physical_layer: int
    pass_index: int
    state_slot: int
    tensor_names: tuple[str, ...]


def build_visit_plan(
    catalog: InklingTensorCatalog, config: InklingLoopConfig
) -> tuple[GraphVisit, ...]:
    """Bind ordered loop visits to source tensor names without reading payloads."""
    config.validate()
    architecture = catalog.architecture
    expected = (
        architecture.get("physical_layer_count"),
        architecture.get("loop_start"),
        architecture.get("loop_end_exclusive"),
        architecture.get("loop_passes"),
    )
    actual = (config.physical_layers, config.loop_start, config.loop_end, config.passes)
    if actual != expected:
        raise ValueError("loop plan differs from validated catalog architecture")

    by_layer: dict[int, list[str]] = {layer: [] for layer in range(config.physical_layers)}
    for view in catalog:
        parts = view.name.split(".", 2)
        if len(parts) == 3 and parts[0] == "blk" and parts[1].isdecimal():
            layer = int(parts[1])
            if layer in by_layer:
                by_layer[layer].append(view.name)
    missing = [layer for layer, names in by_layer.items() if not names]
    if missing:
        raise ValueError(f"validated catalog lacks tensors for physical layers: {missing}")

    plan = tuple(
        GraphVisit(
            index, layer, pass_index, config.state_slot(layer, pass_index), tuple(by_layer[layer])
        )
        for index, (layer, pass_index) in enumerate(config.layer_visits())
    )
    slots = [visit.state_slot for visit in plan]
    if len(slots) != config.cache_slot_count or len(set(slots)) != len(slots):
        raise ValueError("graph visit plan does not provide isolated state slots")
    return plan
