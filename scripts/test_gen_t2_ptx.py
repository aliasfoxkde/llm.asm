#!/usr/bin/env python3
"""Regression tests for scripts/gen_t2_ptx.py.

The committed shared/kernels_t2.ptx.inc is embedded into the GPU build via incbin.
These tests verify the generator still produces that exact kernel text (modulo
comments), so a future edit to the generator cannot silently diverge from the
shipped PTX.  A leaked loop variable in the attention-prefill quant path once
shifted every %o register index by one; the parity check below catches that
class of bug.

The generator is imported (not run as a subprocess) so its module-level emit
code is exercised under coverage; stdout is captured around the import/reload.
"""

import contextlib
import importlib
import io
import os
import re
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
COMMITTED = os.path.join(ROOT, "shared", "kernels_t2.ptx.inc")

sys.path.insert(0, os.path.join(ROOT, "scripts"))

# Kernel entry points the build expects (shared/gpu.asm incbin + JIT lookup).
EXPECTED_ENTRIES = (
    "q8_to_t2",
    "embed_t2",
    "rmsnorm_q",
    "silu_q",
    "attn_combine_q",
    "attn_part_g",
    "attn_part_g16",
    "matvec_t2q",
    "matmul_t2q",
    "matmul_t2q_mma",
    "attn_prefill",
    "attn_prefill8",
    "attn_dec8",
)


def _run_generator() -> str:
    """Import/reload gen_t2_ptx, capturing the PTX it prints to stdout."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        if "gen_t2_ptx" in sys.modules:
            importlib.reload(sys.modules["gen_t2_ptx"])
        else:
            importlib.import_module("gen_t2_ptx")
    return buf.getvalue()


def _strip_comments(text: str) -> list[str]:
    """Drop PTX line comments and blank lines; keep instruction text only."""
    lines = []
    for line in text.splitlines():
        line = line.split("//")[0].rstrip()
        if line:
            lines.append(line)
    return lines


class TestGenT2Ptx(unittest.TestCase):
    output: str

    @classmethod
    def setUpClass(cls) -> None:
        if not os.path.exists(COMMITTED):
            raise unittest.SkipTest("shared/kernels_t2.ptx.inc not present")
        cls.output = _run_generator()

    def test_output_is_deterministic(self) -> None:
        second = _run_generator()
        self.assertEqual(self.output, second, "generator output is not deterministic")

    def test_matches_committed_parity(self) -> None:
        generated = _strip_comments(self.output)
        with open(COMMITTED, encoding="utf-8") as handle:
            committed = _strip_comments(handle.read())
        self.assertEqual(
            generated,
            committed,
            "generator output diverges from committed shared/kernels_t2.ptx.inc "
            "(a generator edit changed the emitted PTX)",
        )

    def test_expected_entries_present(self) -> None:
        for entry in EXPECTED_ENTRIES:
            self.assertIsNotNone(
                re.search(
                    rf"^\.visible \.entry {re.escape(entry)}\(",
                    self.output,
                    re.MULTILINE,
                ),
                msg=f"missing kernel entry {entry}",
            )


if __name__ == "__main__":
    unittest.main()
