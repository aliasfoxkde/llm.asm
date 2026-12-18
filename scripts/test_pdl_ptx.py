#!/usr/bin/env python3
"""Tests for pdl_ptx Programmatic-Dependent-Launch PTX transformer."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path


def test_has_own_wait_detects_existing_wait() -> None:
    """has_own_wait returns True when kernel already has griddepcontrol."""
    # pdl_ptx.py is a script; test via subprocess with PTX input
    with tempfile.NamedTemporaryFile(mode="w", suffix=".ptx", delete=False) as tmp:
        tmp.write(".target sm_70\n")
        tmp.write(".visible .entry kernel1(\n")
        tmp.write("    .param .u32 p0)\n")
        tmp.write("{\n")
        tmp.write("    griddepcontrol.wait;\n")
        tmp.write("    griddepcontrol.launch_dependents;\n")
        tmp.write("    ret;\n")
        tmp.write("}\n")
        tmp_path = Path(tmp.name)

    try:
        result = subprocess.run(
            ["python3", "scripts/pdl_ptx.py", str(tmp_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        # Should not duplicate griddepcontrol
        assert result.stdout.count("griddepcontrol.wait;") == 1
    finally:
        tmp_path.unlink(missing_ok=True)


def test_has_own_wait_detects_missing_wait() -> None:
    """has_own_wait returns False when kernel lacks griddepcontrol."""
    # pdl_ptx.py is a script; test via subprocess with PTX input
    with tempfile.NamedTemporaryFile(mode="w", suffix=".ptx", delete=False) as tmp:
        tmp.write(".target sm_70\n")
        tmp.write(".visible .entry kernel1(\n")
        tmp.write("    .param .u32 p0)\n")
        tmp.write("{\n")
        tmp.write("    mov.u32 %r1, 42;\n")
        tmp.write("    ret;\n")
        tmp.write("}\n")
        tmp_path = Path(tmp.name)

    try:
        result = subprocess.run(
            ["python3", "scripts/pdl_ptx.py", str(tmp_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        # Should inject griddepcontrol
        assert "griddepcontrol.wait;" in result.stdout
    finally:
        tmp_path.unlink(missing_ok=True)


def test_has_own_wait_stops_at_next_kernel() -> None:
    """has_own_wait stops searching at next .visible .entry."""
    # pdl_ptx.py is a script; test via subprocess with PTX input
    with tempfile.NamedTemporaryFile(mode="w", suffix=".ptx", delete=False) as tmp:
        tmp.write(".target sm_70\n")
        tmp.write(".visible .entry kernel1(\n")
        tmp.write("    .param .u32 p0)\n")
        tmp.write("{\n")
        tmp.write("    mov.u32 %r1, 42;\n")
        tmp.write("}\n")
        tmp.write(".visible .entry kernel2(\n")
        tmp.write("    .param .u32 p0)\n")
        tmp.write("{\n")
        tmp.write("    griddepcontrol.wait;\n")
        tmp.write("}\n")
        tmp_path = Path(tmp.name)

    try:
        result = subprocess.run(
            ["python3", "scripts/pdl_ptx.py", str(tmp_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        # kernel1 should get griddepcontrol, kernel2 should not be duplicated
        assert result.stdout.count("griddepcontrol.wait;") == 2
    finally:
        tmp_path.unlink(missing_ok=True)


def test_pdl_ptx_transforms_target() -> None:
    """pdl_ptx transforms .target to sm_90."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".ptx", delete=False) as tmp:
        tmp.write(".target sm_70\n")
        tmp.write(".visible .entry kernel(\n")
        tmp.write("    .param .u32 p0)\n")
        tmp.write("{\n")
        tmp.write("    ret;\n")
        tmp.write("}\n")
        tmp_path = Path(tmp.name)

    try:
        result = subprocess.run(
            ["python3", "scripts/pdl_ptx.py", str(tmp_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert ".target sm_90" in result.stdout
    finally:
        tmp_path.unlink(missing_ok=True)


def test_pdl_ptx_injects_griddepcontrol() -> None:
    """pdl_ptx injects griddepcontrol.wait and launch_dependents."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".ptx", delete=False) as tmp:
        tmp.write(".target sm_70\n")
        tmp.write(".visible .entry kernel(\n")
        tmp.write("    .param .u32 p0)\n")
        tmp.write("{\n")
        tmp.write("    ret;\n")
        tmp.write("}\n")
        tmp_path = Path(tmp.name)

    try:
        result = subprocess.run(
            ["python3", "scripts/pdl_ptx.py", str(tmp_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "griddepcontrol.wait;" in result.stdout
        assert "griddepcontrol.launch_dependents;" in result.stdout
    finally:
        tmp_path.unlink(missing_ok=True)


def test_pdl_ptx_preserves_existing_griddepcontrol() -> None:
    """pdl_ptx does not inject griddepcontrol when kernel already has it."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".ptx", delete=False) as tmp:
        tmp.write(".target sm_70\n")
        tmp.write(".visible .entry kernel(\n")
        tmp.write("    .param .u32 p0)\n")
        tmp.write("{\n")
        tmp.write("    griddepcontrol.wait;\n")
        tmp.write("    griddepcontrol.launch_dependents;\n")
        tmp.write("    ret;\n")
        tmp.write("}\n")
        tmp_path = Path(tmp.name)

    try:
        result = subprocess.run(
            ["python3", "scripts/pdl_ptx.py", str(tmp_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        # Should appear exactly once (not duplicated)
        assert result.stdout.count("griddepcontrol.wait;") == 1
        assert result.stdout.count("griddepcontrol.launch_dependents;") == 1
    finally:
        tmp_path.unlink(missing_ok=True)


def test_pdl_ptx_handles_multiple_kernels() -> None:
    """pdl_ptx processes multiple kernels in one file."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".ptx", delete=False) as tmp:
        tmp.write(".target sm_70\n")
        tmp.write(".visible .entry kernel1(\n")
        tmp.write("    .param .u32 p0)\n")
        tmp.write("{\n")
        tmp.write("    ret;\n")
        tmp.write("}\n")
        tmp.write(".visible .entry kernel2(\n")
        tmp.write("    .param .u32 p0)\n")
        tmp.write("{\n")
        tmp.write("    ret;\n")
        tmp.write("}\n")
        tmp_path = Path(tmp.name)

    try:
        result = subprocess.run(
            ["python3", "scripts/pdl_ptx.py", str(tmp_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        # Both kernels should get griddepcontrol
        assert result.stdout.count("griddepcontrol.wait;") == 2
        assert result.stdout.count("griddepcontrol.launch_dependents;") == 2
    finally:
        tmp_path.unlink(missing_ok=True)


def test_pdl_ptx_handles_declarations() -> None:
    """pdl_ptx preserves .reg, .shared, .local declarations."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".ptx", delete=False) as tmp:
        tmp.write(".target sm_70\n")
        tmp.write(".visible .entry kernel(\n")
        tmp.write("    .param .u32 p0)\n")
        tmp.write("{\n")
        tmp.write("    .reg .u32 %r<2>;\n")
        tmp.write("    .shared .u32 %sh<1>;\n")
        tmp.write("    ret;\n")
        tmp.write("}\n")
        tmp_path = Path(tmp.name)

    try:
        result = subprocess.run(
            ["python3", "scripts/pdl_ptx.py", str(tmp_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert ".reg .u32 %r<2>;" in result.stdout
        assert ".shared .u32 %sh<1>;" in result.stdout
        assert "griddepcontrol.wait;" in result.stdout
    finally:
        tmp_path.unlink(missing_ok=True)


def test_pdl_ptx_multiple_files() -> None:
    """pdl_ptx processes multiple input files."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".ptx", delete=False) as tmp1:
        tmp1.write(".target sm_70\n")
        tmp1.write(".visible .entry kernel1(\n")
        tmp1.write("    .param .u32 p0)\n")
        tmp1.write("{\n")
        tmp1.write("    ret;\n")
        tmp1.write("}\n")
        tmp1_path = Path(tmp1.name)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".ptx", delete=False) as tmp2:
        tmp2.write(".target sm_70\n")
        tmp2.write(".visible .entry kernel2(\n")
        tmp2.write("    .param .u32 p0)\n")
        tmp2.write("{\n")
        tmp2.write("    ret;\n")
        tmp2.write("}\n")
        tmp2_path = Path(tmp2.name)

    try:
        result = subprocess.run(
            ["python3", "scripts/pdl_ptx.py", str(tmp1_path), str(tmp2_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        # Both files' kernels should be processed
        assert result.stdout.count("griddepcontrol.wait;") == 2
    finally:
        tmp1_path.unlink(missing_ok=True)
        tmp2_path.unlink(missing_ok=True)
