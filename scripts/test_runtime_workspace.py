#!/usr/bin/env python3
"""Deterministic tests for the runtime workspace contract."""

from __future__ import annotations

import unittest

from runtime_workspace import RuntimeWorkspace, WorkspaceSpec


class RuntimeWorkspaceTest(unittest.TestCase):
    def test_valid_spec_creates_workspace(self) -> None:
        spec = WorkspaceSpec(
            max_sequence_length=128,
            max_batch_size=4,
            hidden_size=256,
            num_layers=12,
        )
        workspace = RuntimeWorkspace.create(spec)
        self.assertTrue(workspace._allocated)
        workspace.close()

    def test_invalid_spec_rejects(self) -> None:
        spec = WorkspaceSpec(
            max_sequence_length=0,
            max_batch_size=4,
            hidden_size=256,
            num_layers=12,
        )
        with self.assertRaisesRegex(ValueError, "max_sequence_length must be positive"):
            RuntimeWorkspace.create(spec)

    def test_scratch_overflow_rejects(self) -> None:
        spec = WorkspaceSpec(
            max_sequence_length=2**30,  # Very large sequence length
            max_batch_size=4,
            hidden_size=256,
            num_layers=12,
        )
        with self.assertRaisesRegex(ValueError, "sequence scratch size overflow"):
            RuntimeWorkspace.create(spec)

    def test_get_scratch_returns_buffer(self) -> None:
        spec = WorkspaceSpec(
            max_sequence_length=128,
            max_batch_size=4,
            hidden_size=256,
            num_layers=12,
        )
        workspace = RuntimeWorkspace.create(spec)
        scratch = workspace.get_scratch("sequence")
        self.assertIsInstance(scratch, bytearray)
        self.assertEqual(len(scratch), 128 * 256 * 4)
        workspace.close()

    def test_unknown_scratch_rejects(self) -> None:
        spec = WorkspaceSpec(
            max_sequence_length=128,
            max_batch_size=4,
            hidden_size=256,
            num_layers=12,
        )
        workspace = RuntimeWorkspace.create(spec)
        with self.assertRaisesRegex(ValueError, "unknown scratch buffer"):
            workspace.get_scratch("unknown")
        workspace.close()

    def test_reset_clears_buffers(self) -> None:
        spec = WorkspaceSpec(
            max_sequence_length=128,
            max_batch_size=4,
            hidden_size=256,
            num_layers=12,
        )
        workspace = RuntimeWorkspace.create(spec)
        scratch = workspace.get_scratch("sequence")
        scratch[0] = 1
        workspace.reset()
        self.assertEqual(scratch[0], 0)
        workspace.close()

    def test_closed_workspace_rejects_access(self) -> None:
        spec = WorkspaceSpec(
            max_sequence_length=128,
            max_batch_size=4,
            hidden_size=256,
            num_layers=12,
        )
        workspace = RuntimeWorkspace.create(spec)
        workspace.close()
        with self.assertRaisesRegex(ValueError, "workspace is closed"):
            workspace.get_scratch("sequence")

    def test_context_manager_closes_workspace(self) -> None:
        spec = WorkspaceSpec(
            max_sequence_length=128,
            max_batch_size=4,
            hidden_size=256,
            num_layers=12,
        )
        with RuntimeWorkspace.create(spec) as workspace:
            self.assertTrue(workspace._allocated)
        self.assertTrue(workspace._closed)

    def test_reuse_after_reset(self) -> None:
        spec = WorkspaceSpec(
            max_sequence_length=128,
            max_batch_size=4,
            hidden_size=256,
            num_layers=12,
        )
        workspace = RuntimeWorkspace.create(spec)
        scratch1 = workspace.get_scratch("sequence")
        scratch1[0] = 1
        workspace.reset()
        scratch2 = workspace.get_scratch("sequence")
        self.assertEqual(scratch1, scratch2)  # Same buffer
        self.assertEqual(scratch2[0], 0)  # Reset to zero
        workspace.close()


if __name__ == "__main__":
    unittest.main()
