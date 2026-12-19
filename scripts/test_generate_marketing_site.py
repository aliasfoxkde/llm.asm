#!/usr/bin/env python3
"""Tests for generate_marketing_site static site generator."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from generate_marketing_site import _parse_features, _status_class, generate_marketing_site


def test_parse_features_valid_table() -> None:
    """_parse_features extracts capability/status/evidence rows from FEATURES.md."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as tmp:
        tmp.write("""# Features

| Capability | Status | Evidence |
|---|---|---|
| CPU inference | Supported | docs/history/evidence/cpu.json |
| GPU inference | Experimental | docs/history/evidence/gpu.json |
| ARM64 | Planned | docs/research/arm64.md |
""")
        tmp_path = Path(tmp.name)

    try:
        result = _parse_features(tmp_path)
        assert len(result) == 3
        assert result[0] == ("CPU inference", "Supported", "docs/history/evidence/cpu.json")
        assert result[1] == ("GPU inference", "Experimental", "docs/history/evidence/gpu.json")
        assert result[2] == ("ARM64", "Planned", "docs/research/arm64.md")
    finally:
        tmp_path.unlink(missing_ok=True)


def test_parse_features_skips_header() -> None:
    """_parse_features skips header row."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as tmp:
        tmp.write("""| Capability | Status | Evidence |
|---|---|---|
| CPU inference | Supported | evidence.json |
""")
        tmp_path = Path(tmp.name)

    try:
        result = _parse_features(tmp_path)
        assert len(result) == 1
        assert result[0][0] == "CPU inference"
    finally:
        tmp_path.unlink(missing_ok=True)


def test_parse_features_skips_separator() -> None:
    """_parse_features skips separator row."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as tmp:
        tmp.write("""| Capability | Status | Evidence |
|---|---|---|
| CPU inference | Supported | evidence.json |
""")
        tmp_path = Path(tmp.name)

    try:
        result = _parse_features(tmp_path)
        # Should not include the separator row
        assert all(row[0] != "---" for row in result)
    finally:
        tmp_path.unlink(missing_ok=True)


def test_parse_features_skips_links() -> None:
    """_parse_features skips rows starting with [ (links)."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as tmp:
        tmp.write("""| [Link](url) | Status | Evidence |
| CPU inference | Supported | evidence.json |
""")
        tmp_path = Path(tmp.name)

    try:
        result = _parse_features(tmp_path)
        assert len(result) == 1
        assert result[0][0] == "CPU inference"
    finally:
        tmp_path.unlink(missing_ok=True)


def test_parse_features_empty_table() -> None:
    """_parse_features returns empty list for table with no data rows."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as tmp:
        tmp.write("""| Capability | Status | Evidence |
|---|---|---|
""")
        tmp_path = Path(tmp.name)

    try:
        result = _parse_features(tmp_path)
        assert result == []
    finally:
        tmp_path.unlink(missing_ok=True)


def test_status_class_supported() -> None:
    """_status_class returns 'supported' for Supported status."""
    assert _status_class("Supported") == "supported"
    assert _status_class("supported") == "supported"
    assert _status_class("SUPPORTED") == "supported"


def test_status_class_experimental() -> None:
    """_status_class returns 'experimental' for Experimental status."""
    assert _status_class("Experimental") == "experimental"
    assert _status_class("experimental") == "experimental"


def test_status_class_planned() -> None:
    """_status_class returns 'planned' for Planned status."""
    assert _status_class("Planned") == "planned"
    assert _status_class("planned") == "planned"


def test_status_class_blocked() -> None:
    """_status_class returns 'blocked' for Blocked status."""
    assert _status_class("Blocked") == "blocked"
    assert _status_class("blocked") == "blocked"


def test_status_class_unknown() -> None:
    """_status_class returns 'planned' for unknown status."""
    assert _status_class("Unknown") == "planned"
    assert _status_class("") == "planned"


def test_status_class_case_insensitive() -> None:
    """_status_class is case-insensitive."""
    assert _status_class("Supported") == _status_class("supported")
    assert _status_class("Experimental") == _status_class("experimental")
    assert _status_class("Planned") == _status_class("planned")
    assert _status_class("Blocked") == _status_class("blocked")


def test_generate_marketing_site_rejects_missing_features(tmp_path: Path) -> None:
    """generate_marketing_site raises FileNotFoundError when FEATURES.md missing."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    output = tmp_path / "site"
    with pytest.raises(FileNotFoundError, match="missing evidence source"):
        generate_marketing_site(repo_root, output)


def test_generate_marketing_site_writes_pages(tmp_path: Path) -> None:
    """generate_marketing_site writes index.html and feature matrix."""
    repo_root = tmp_path / "repo"
    (repo_root / "docs").mkdir(parents=True)
    (repo_root / "docs" / "FEATURES.md").write_text(
        "| Capability | Status | Evidence |\n"
        "|---|---|---|\n"
        "| CPU inference | Supported | evidence.json |\n"
        "| GPU inference | Experimental | evidence.json |\n"
    )
    output = tmp_path / "site"
    summary = generate_marketing_site(repo_root, output)
    assert summary["pages"] >= 1
    assert summary["supported"] == 1
    assert summary["experimental"] == 1
    assert (output / "index.html").exists()
