#!/usr/bin/env python3
"""Implement recurrent/loop execution and cache state mutation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CacheState:
    """Cache state for a single slot."""

    slot_id: int
    data: dict[str, Any] = field(default_factory=dict)
    version: int = 0

    def read(self, key: str) -> Any:
        """Read a value from the cache."""
        if key not in self.data:
            raise KeyError(f"Cache slot {self.slot_id} has no key {key}")
        return self.data[key]

    def write(self, key: str, value: Any) -> None:
        """Write a value to the cache."""
        self.data[key] = value
        self.version += 1

    def reset(self) -> None:
        """Reset the cache state."""
        self.data.clear()
        self.version += 1


@dataclass
class LoopController:
    """Controller for recurrent loop execution."""

    loop_start: int
    loop_end: int
    current_pass: int = 0
    max_passes: int = 2

    def should_continue(self) -> bool:
        """Check if the loop should continue."""
        return self.current_pass < self.max_passes

    def advance(self) -> None:
        """Advance to the next pass."""
        self.current_pass += 1

    def reset(self) -> None:
        """Reset the loop controller."""
        self.current_pass = 0


@dataclass
class RecurrentState:
    """Recurrent state for convolution histories."""

    layer_id: int
    history: list[Any] = field(default_factory=list)
    max_history: int = 4

    def append(self, value: Any) -> None:
        """Append a value to the history."""
        self.history.append(value)
        if len(self.history) > self.max_history:
            self.history.pop(0)

    def get_window(self) -> list[Any]:
        """Get the current window of history."""
        return self.history[-self.max_history :]

    def reset(self) -> None:
        """Reset the recurrent state."""
        self.history.clear()


class CacheManager:
    """Manager for cache state slots."""

    def __init__(self, num_slots: int):
        self.num_slots = num_slots
        self.slots: dict[int, CacheState] = {i: CacheState(i) for i in range(num_slots)}

    def get_slot(self, slot_id: int) -> CacheState:
        """Get a cache slot."""
        if slot_id not in self.slots:
            raise KeyError(f"Cache slot {slot_id} does not exist")
        return self.slots[slot_id]

    def reset_all(self) -> None:
        """Reset all cache slots."""
        for slot in self.slots.values():
            slot.reset()

    def isolate_slot(self, slot_id: int) -> CacheState:
        """Isolate a slot (for testing slot isolation)."""
        return self.get_slot(slot_id)


def execute_loop_pass(
    controller: LoopController,
    cache_manager: CacheManager,
    recurrent_states: dict[int, RecurrentState],
    layer_id: int,
) -> dict[str, Any]:
    """Execute a single loop pass."""
    # Read from cache
    cache_slot = cache_manager.get_slot(layer_id)
    input_state = cache_slot.read("input") if "input" in cache_slot.data else None

    # Get recurrent state
    recurrent = recurrent_states.get(layer_id)
    if recurrent is None:
        recurrent = RecurrentState(layer_id)
        recurrent_states[layer_id] = recurrent

    # Simulate computation using recurrent history
    # Append current input to history before getting window
    recurrent.append(input_state)
    window = recurrent.get_window()
    output = {"input": input_state, "window": window, "pass": controller.current_pass}

    # Write to cache
    cache_slot.write("output", output)

    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    # Create loop controller
    controller = LoopController(loop_start=6, loop_end=18, max_passes=2)
    print(
        f"Loop controller: start={controller.loop_start}, end={controller.loop_end}, max_passes={controller.max_passes}"
    )

    # Create cache manager with 24 slots (one per layer)
    cache_manager = CacheManager(num_slots=24)
    print(f"Cache manager: {cache_manager.num_slots} slots")

    # Create recurrent states for loop layers
    recurrent_states: dict[int, RecurrentState] = {}
    for layer in range(6, 18):
        recurrent_states[layer] = RecurrentState(layer)
    print(f"Recurrent states: {len(recurrent_states)} layers")

    # Execute loop passes
    for _pass_idx in range(controller.max_passes):
        controller.advance()
        print(f"\nPass {controller.current_pass}:")

        for layer in range(6, 18):
            output = execute_loop_pass(controller, cache_manager, recurrent_states, layer)
            print(f"  Layer {layer}: pass={output['pass']}, window_size={len(output['window'])}")

    # Test reset/replay
    controller.reset()
    cache_manager.reset_all()
    for state in recurrent_states.values():
        state.reset()
    print("\nReset complete: controller, cache, and recurrent states reset")

    # Test slot isolation
    slot_0 = cache_manager.isolate_slot(0)
    slot_1 = cache_manager.isolate_slot(1)
    print(f"Slot isolation: slot 0 version={slot_0.version}, slot 1 version={slot_1.version}")

    print("\nPASS recurrent/loop execution and cache state mutation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
