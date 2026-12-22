"""Test validate_binding function in verify_inkling_conv_trace."""

import sys

sys.path.insert(0, "scripts")
from verify_inkling_conv_trace import validate_binding


def test_validate_binding_no_catalog():
    """Test validate_binding with catalog=None."""
    record = {
        "format": "inkling-static-conv-trace-v1",
        "physical_layer": "0",
        "logical_layer": "0",
        "weight_name": "test_weight",
        "weight_type": "test_type",
        "weight_ne": "1",
        "channels": "1",
        "channel_offset": "0",
        "state_slot": "0",
        "pass_index": "0",
        "prompt": "test",
        "prompt_token_count": "1",
        "token_count": "1",
        "history_len": "0",
        "history_hex": "",
        "current_hex": "0x1.0p0",
        "kernel_hex": "0x1.0p0",
        "convolution_hex": "0x1.0p0",
    }
    try:
        validate_binding(record, catalog=None)
        raise AssertionError("Should have raised KeyError")
    except KeyError as e:
        assert "tensor is not present in the pinned Inkling sidecar" in str(e)
