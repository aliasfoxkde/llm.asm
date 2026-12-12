#!/usr/bin/env python3
"""Derive the pinned Inkling FFN history-read and recurrent-write byte ranges."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
L_CACHE = 4
CHANNELS = 6656
ELEMENT_BYTES = 4
FFN_OFFSET = 4352
FFN_CHANNELS = 2304
ROW_ELEMENTS = (L_CACHE - 1) * CHANNELS
ROW_BYTES = ROW_ELEMENTS * ELEMENT_BYTES


def derive_visit(slot: int) -> dict:
    if type(slot) is not int:
        raise TypeError("state slot must be an integer")
    if not 0 <= slot < 48:
        raise ValueError("state slot must be an integer in [0, 48)")
    if FFN_OFFSET + FFN_CHANNELS > CHANNELS:
        raise ValueError("FFN convolution slice exceeds recurrent row")
    byte_offset = FFN_OFFSET * (L_CACHE - 1) * ELEMENT_BYTES
    byte_length = FFN_CHANNELS * (L_CACHE - 1) * ELEMENT_BYTES
    if byte_offset + byte_length > ROW_BYTES:
        raise ValueError("FFN history/write range exceeds recurrent row")
    row_base = slot * ROW_BYTES
    return {
        "state_slot": slot,
        "history_view_byte_offset_in_row": byte_offset,
        "history_view_bytes": byte_length,
        "state_write_byte_offset_in_row": byte_offset,
        "state_write_bytes": byte_length,
        "state_row_base_byte_offset": row_base,
        "state_write_byte_offset_in_sequence": row_base + byte_offset,
        "ffn_channel_slice": [FFN_OFFSET, FFN_OFFSET + FFN_CHANNELS],
    }


def validate(shared_state: Path) -> dict:
    evidence = json.loads(shared_state.read_text())
    if evidence.get("model_sha256") != MODEL_SHA256:
        raise ValueError("shared-state model identity differs")
    if evidence.get("one_state_allocation_across_passes") is not True:
        raise ValueError("cross-pass recurrent-state evidence is not one allocation")
    visits = evidence.get("visits")
    if not isinstance(visits, list):
        raise TypeError("shared-state visits must be a list")
    selected = []
    for visit in visits:
        if visit.get("physical_layer") != 11:
            continue
        role = visit.get("roles", {}).get("ffn_post")
        if not role or (role.get("offset"), role.get("end")) != (FFN_OFFSET, CHANNELS):
            raise ValueError("FFN state slice differs from pinned model/source plan")
        if role.get("outside_slice_unchanged") is not True:
            raise ValueError("FFN state transition did not preserve out-of-slice values")
        selected.append(
            {"pass_index": visit.get("pass_index"), **derive_visit(visit.get("state_slot"))}
        )
    if [(item["pass_index"], item["state_slot"]) for item in selected] != [
        (0, 11),
        (1, 29),
        (2, 41),
    ]:
        raise ValueError("layer-11 core visit slots differ from the validated topology")
    return {
        "task": "P1.236",
        "model_sha256": MODEL_SHA256,
        "source_revision": SOURCE_REVISION,
        "source_contract": {
            "cache_length": L_CACHE,
            "history_elements_per_channel": L_CACHE - 1,
            "recurrent_channels": CHANNELS,
            "recurrent_row_elements": ROW_ELEMENTS,
            "recurrent_row_bytes": ROW_BYTES,
            "element_bytes": ELEMENT_BYTES,
            "state_write_selects_last_history_columns": True,
        },
        "visits": selected,
        "byte_ranges_match": True,
        "full_runtime_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-state", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.shared_state)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS FFN recurrent history/write byte ranges for slots 11/29/41")


if __name__ == "__main__":
    main()
