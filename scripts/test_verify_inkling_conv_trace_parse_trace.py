"""Test parse_trace function in verify_inkling_conv_trace."""

import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

sys.path.insert(0, "scripts")
from verify_inkling_conv_trace import TRACE_FIELDS, parse_trace


def test_parse_trace_valid():
    """Test parse_trace with a valid trace file."""
    with NamedTemporaryFile(mode="w", delete=False, suffix=".tsv") as f:
        # Write all required fields
        for field in TRACE_FIELDS:
            if field == "format":
                f.write(f"{field}\tinkling-static-conv-trace-v1\n")
            else:
                f.write(f"{field}\ttest_value\n")
        f.flush()
        try:
            result = parse_trace(Path(f.name))
            assert isinstance(result, dict)
            assert result["format"] == "inkling-static-conv-trace-v1"
            assert len(result) == len(TRACE_FIELDS)
        finally:
            Path(f.name).unlink()


def test_parse_trace_missing_field():
    """Test parse_trace with a missing field."""
    with NamedTemporaryFile(mode="w", delete=False, suffix=".tsv") as f:
        # Write only some fields
        f.write("format\tinkling-static-conv-trace-v1\n")
        f.write("prompt\ttest\n")
        f.flush()
        try:
            parse_trace(Path(f.name))
            raise AssertionError("Should have raised ValueError")
        except ValueError as e:
            assert "trace fields or format differ" in str(e)
        finally:
            Path(f.name).unlink()


def test_parse_trace_invalid_format():
    """Test parse_trace with an invalid format."""
    with NamedTemporaryFile(mode="w", delete=False, suffix=".tsv") as f:
        # Write all fields but with wrong format
        for field in TRACE_FIELDS:
            if field == "format":
                f.write(f"{field}\tinvalid-format\n")
            else:
                f.write(f"{field}\ttest_value\n")
        f.flush()
        try:
            parse_trace(Path(f.name))
            raise AssertionError("Should have raised ValueError")
        except ValueError as e:
            assert "trace fields or format differ" in str(e)
        finally:
            Path(f.name).unlink()
