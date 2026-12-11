#!/usr/bin/env python3
"""Pack the pinned layer-4 IQ4_XS weights and eight Q inputs for the C benchmark."""

from __future__ import annotations

import argparse
import hashlib
import struct
from pathlib import Path

import numpy as np

from verify_inkling_layer4_qkv_projections import read_trace

EXPECTED_WEIGHT_SHA256 = "69a4f1c18709b406ef168f510714fa439d9c4c6b43fabbd2f101d9fed6742e08"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    metadata, stages = read_trace(args.capture)
    if metadata.get("format") != "inkling-layer4-qkv-projection-v1":
        raise ValueError("layer-4 Q/K/V capture identity differs")
    weights = (args.weights / "q.bin").read_bytes()
    if hashlib.sha256(weights).hexdigest() != EXPECTED_WEIGHT_SHA256:
        raise ValueError("IQ4_XS Q weight hash differs from pinned fixture")
    activation = stages["layer4_q_projection_input"]
    if activation["shape"] != (2304, 8, 1, 1) or activation["type"] != "f32":
        raise ValueError("Q activation shape or type differs from pinned fixture")
    values = np.asarray(activation["values"], dtype="<f4")
    if values.size != 2304 * 8 or not np.isfinite(values).all():
        raise ValueError("Q activation values are invalid")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as output:
        output.write(struct.pack("<IIQ", 3072, 8, len(weights)))
        output.write(weights)
        output.write(values.tobytes())
    print(f"wrote {args.out} ({len(weights)} weight bytes, {values.size} activation values)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
