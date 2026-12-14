#!/usr/bin/env python3
"""Deterministic tests for recurrent/loop execution and cache state mutation."""

from __future__ import annotations

import unittest

from implement_inkling_loop_execution import (
    CacheManager,
    CacheState,
    LoopController,
    RecurrentState,
    execute_loop_pass,
)


class LoopExecutionTest(unittest.TestCase):
    def test_loop_controller_initial_state(self) -> None:
        controller = LoopController(loop_start=6, loop_end=18, max_passes=2)
        self.assertEqual(controller.current_pass, 0)
        self.assertTrue(controller.should_continue())

    def test_loop_controller_advance(self) -> None:
        controller = LoopController(loop_start=6, loop_end=18, max_passes=2)
        controller.advance()
        self.assertEqual(controller.current_pass, 1)
        self.assertTrue(controller.should_continue())
        controller.advance()
        self.assertEqual(controller.current_pass, 2)
        self.assertFalse(controller.should_continue())

    def test_loop_controller_reset(self) -> None:
        controller = LoopController(loop_start=6, loop_end=18, max_passes=2)
        controller.advance()
        controller.reset()
        self.assertEqual(controller.current_pass, 0)

    def test_cache_state_read_write(self) -> None:
        cache = CacheState(slot_id=0)
        cache.write("key", "value")
        self.assertEqual(cache.read("key"), "value")
        self.assertEqual(cache.version, 1)

    def test_cache_state_reset(self) -> None:
        cache = CacheState(slot_id=0)
        cache.write("key", "value")
        cache.reset()
        self.assertEqual(cache.version, 2)
        with self.assertRaises(KeyError):
            cache.read("key")

    def test_cache_manager_slots(self) -> None:
        manager = CacheManager(num_slots=24)
        self.assertEqual(manager.num_slots, 24)
        slot = manager.get_slot(0)
        self.assertEqual(slot.slot_id, 0)

    def test_cache_manager_reset_all(self) -> None:
        manager = CacheManager(num_slots=3)
        for i in range(3):
            slot = manager.get_slot(i)
            slot.write("key", "value")
        manager.reset_all()
        for i in range(3):
            slot = manager.get_slot(i)
            self.assertEqual(slot.version, 2)

    def test_cache_manager_slot_isolation(self) -> None:
        manager = CacheManager(num_slots=3)
        slot_0 = manager.isolate_slot(0)
        slot_1 = manager.isolate_slot(1)
        slot_0.write("key", "value0")
        slot_1.write("key", "value1")
        self.assertEqual(slot_0.read("key"), "value0")
        self.assertEqual(slot_1.read("key"), "value1")

    def test_recurrent_state_append_and_window(self) -> None:
        state = RecurrentState(layer_id=0, max_history=4)
        for i in range(6):
            state.append(i)
        window = state.get_window()
        self.assertEqual(len(window), 4)
        self.assertEqual(window, [2, 3, 4, 5])

    def test_recurrent_state_reset(self) -> None:
        state = RecurrentState(layer_id=0)
        state.append(1)
        state.reset()
        self.assertEqual(len(state.history), 0)

    def test_execute_loop_pass(self) -> None:
        controller = LoopController(loop_start=6, loop_end=18, max_passes=2)
        cache_manager = CacheManager(num_slots=24)
        recurrent_states: dict[int, RecurrentState] = {}

        # Write input to cache
        cache_slot = cache_manager.get_slot(6)
        cache_slot.write("input", "test_input")

        controller.advance()
        output = execute_loop_pass(controller, cache_manager, recurrent_states, 6)

        self.assertEqual(output["input"], "test_input")
        self.assertEqual(output["pass"], 1)
        self.assertEqual(len(output["window"]), 1)

    def test_two_pass_execution(self) -> None:
        controller = LoopController(loop_start=6, loop_end=18, max_passes=2)
        cache_manager = CacheManager(num_slots=24)
        recurrent_states: dict[int, RecurrentState] = {}

        cache_slot = cache_manager.get_slot(6)
        cache_slot.write("input", "test_input")

        # First pass
        controller.advance()
        output1 = execute_loop_pass(controller, cache_manager, recurrent_states, 6)
        self.assertEqual(output1["pass"], 1)
        self.assertEqual(len(output1["window"]), 1)

        # Second pass
        controller.advance()
        output2 = execute_loop_pass(controller, cache_manager, recurrent_states, 6)
        self.assertEqual(output2["pass"], 2)
        self.assertEqual(len(output2["window"]), 2)

    def test_no_stale_reads(self) -> None:
        controller = LoopController(loop_start=6, loop_end=18, max_passes=2)
        cache_manager = CacheManager(num_slots=24)
        recurrent_states: dict[int, RecurrentState] = {}

        cache_slot = cache_manager.get_slot(6)
        cache_slot.write("input", "initial")

        controller.advance()
        execute_loop_pass(controller, cache_manager, recurrent_states, 6)

        # Reset and execute again
        controller.reset()
        cache_manager.reset_all()
        for state in recurrent_states.values():
            state.reset()

        cache_slot.write("input", "new_input")
        controller.advance()
        output = execute_loop_pass(controller, cache_manager, recurrent_states, 6)

        self.assertEqual(output["input"], "new_input")
        self.assertEqual(len(output["window"]), 1)


if __name__ == "__main__":
    unittest.main()
