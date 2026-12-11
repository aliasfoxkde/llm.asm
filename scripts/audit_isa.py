#!/usr/bin/env python3
"""Fail if an object or executable contains AVX/VEX-prefixed instructions."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


INSTRUCTION_LINE = re.compile(r"^\s*[0-9a-f]+:\s+(.*?)\s*$", re.IGNORECASE)
LEGACY_V_MNEMONICS = {"verr", "verw"}


def vex_mnemonics(path: Path) -> list[str]:
    output = subprocess.run(
        ["objdump", "-d", "-M", "intel", str(path)],
        check=True,
        text=True,
        capture_output=True,
    ).stdout
    matches: list[str] = []
    for line in output.splitlines():
        if not INSTRUCTION_LINE.match(line):
            continue
        columns = line.split("\t")
        if len(columns) < 3:
            continue
        mnemonic = columns[-1].strip().split(maxsplit=1)[0].lower()
        if mnemonic.startswith("v") and mnemonic not in LEGACY_V_MNEMONICS:
            matches.append(mnemonic)
    return matches


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-avx", action="store_true", help="reject VEX/AVX mnemonics")
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    if not args.no_avx:
        parser.error("select an ISA audit mode (currently --no-avx)")
    found = vex_mnemonics(args.binary)
    if found:
        print(f"{args.binary}: VEX/AVX instructions found: {', '.join(found[:12])}")
        return 1
    print(f"{args.binary}: no VEX/AVX instructions found")
    return 0


if __name__ == "__main__":
    sys.exit(main())
