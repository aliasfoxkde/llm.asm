#!/usr/bin/env python3
"""Extract canonical DP4A ternary operators into Volta-only PTX modules."""

from pathlib import Path
import argparse
import re


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "shared/kernels_t2.ptx.inc"
VOLTA_INCOMPATIBLE = re.compile(r"\b(?:mma\.sync|ldmatrix|griddepcontrol)\b")
SUPPORTED_ENTRIES = {"matvec_t2q", "matmul_t2q"}


def extract_entry(source: str, name: str) -> str:
    marker = f".visible .entry {name}("
    start = source.find(marker)
    if start < 0:
        raise ValueError(f"missing canonical PTX entry {name}")
    brace = source.find("{", start)
    if brace < 0:
        raise ValueError(f"missing body for PTX entry {name}")
    depth = 0
    for offset in range(brace, len(source)):
        if source[offset] == "{":
            depth += 1
        elif source[offset] == "}":
            depth -= 1
            if depth == 0:
                entry = source[start:offset + 1]
                incompatible = VOLTA_INCOMPATIBLE.search(entry)
                if incompatible:
                    raise ValueError(
                        f"entry {name} contains CC7.0-incompatible instruction "
                        f"{incompatible.group(0)}"
                    )
                return entry
    raise ValueError(f"unterminated PTX entry {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", choices=sorted(SUPPORTED_ENTRIES), default="matvec_t2q")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    entry = extract_entry(SOURCE.read_text(), args.entry)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "// Generated from shared/kernels_t2.ptx.inc by this script.\n"
        ".version 6.0\n.target sm_70\n.address_size 64\n\n" + entry + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
