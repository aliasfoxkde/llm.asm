"""Pure reference for Inkling2Loop physical weights and pass state slots."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class InklingLoopConfig:
    physical_layers: int
    loop_start: int
    loop_end: int
    passes: int
    gate_rank: int
    varying: bool = False

    @classmethod
    def from_gguf_metadata(cls, metadata: dict[str, object]) -> "InklingLoopConfig":
        """Build a fail-closed visit plan from validated source GGUF metadata."""
        keys = {
            "physical_layers": "inkling2_loop.block_count",
            "loop_start": "inkling2_loop.loop.start",
            "loop_end": "inkling2_loop.loop.end",
            "passes": "inkling2_loop.loop.count",
            "gate_rank": "inkling2_loop.loop.gate_rank",
            "varying": "inkling2_loop.loop.varying",
        }
        missing = [key for key in keys.values() if key not in metadata]
        if missing:
            raise ValueError(f"missing required Inkling loop metadata: {', '.join(missing)}")
        values = {field: metadata[key] for field, key in keys.items()}
        for field in ("physical_layers", "loop_start", "loop_end", "passes", "gate_rank"):
            if type(values[field]) is not int:
                raise ValueError(f"{keys[field]} must be an integer")
        if type(values["varying"]) is not bool:
            raise ValueError("inkling2_loop.loop.varying must be boolean")
        config = cls(**values)
        config.validate()
        return config

    def validate(self) -> None:
        if self.physical_layers <= 0:
            raise ValueError("physical_layers must be positive")
        if not 0 <= self.loop_start < self.loop_end <= self.physical_layers:
            raise ValueError("loop range must be a nonempty in-bounds half-open interval")
        if self.passes <= 0:
            raise ValueError("passes must be positive")
        if self.gate_rank <= 0:
            raise ValueError("gate_rank must be positive")
        if self.varying:
            raise ValueError("varying loop counts are unsupported by this reference")

    @property
    def core_width(self) -> int:
        self.validate()
        return self.loop_end - self.loop_start

    @property
    def cache_slot_count(self) -> int:
        self.validate()
        return self.physical_layers + (self.passes - 1) * self.core_width

    def weight_layer(self, physical_layer: int) -> int:
        self._check_layer(physical_layer)
        return physical_layer

    def state_slot(self, physical_layer: int, pass_index: int = 0) -> int:
        """Map a physical layer visit to its independent KV/conv state slot."""
        self.validate()
        self._check_layer(physical_layer)
        if self.loop_start <= physical_layer < self.loop_end:
            if not 0 <= pass_index < self.passes:
                raise ValueError("core pass index out of range")
            if pass_index == 0:
                return physical_layer
            return (
                self.physical_layers
                + (pass_index - 1) * self.core_width
                + (physical_layer - self.loop_start)
            )
        if pass_index != 0:
            raise ValueError("prelude and suffix layers run once")
        return physical_layer

    def layer_visits(self) -> list[tuple[int, int]]:
        """Return (physical layer, pass index) in graph execution order."""
        self.validate()
        visits = [(layer, 0) for layer in range(self.loop_start)]
        for pass_index in range(self.passes):
            visits.extend(
                (layer, pass_index)
                for layer in range(self.loop_start, self.loop_end)
            )
        visits.extend(
            (layer, 0) for layer in range(self.loop_end, self.physical_layers)
        )
        return visits

    def _check_layer(self, physical_layer: int) -> None:
        if not 0 <= physical_layer < self.physical_layers:
            raise ValueError("physical layer index out of range")


def pinned_inkling_mini_config() -> InklingLoopConfig:
    """Metadata for the pinned Inkling-2-Mini IQ3_S fixture model."""
    return InklingLoopConfig(
        physical_layers=24,
        loop_start=6,
        loop_end=18,
        passes=3,
        gate_rank=64,
    )
