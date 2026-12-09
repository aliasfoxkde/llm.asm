#!/usr/bin/env python3
"""Emit a deterministic static inventory of PTX entries and host dispatch names."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PTX_FILES = (ROOT / "shared/kernels.ptx", ROOT / "shared/kernels_t2.ptx.inc")
GPU_ASM = ROOT / "shared/gpu.asm"

FEATURES = (
    ("dp4a", re.compile(r"\bdp4a\.")),
    ("mma.sync", re.compile(r"\bmma\.sync\.")),
    ("ldmatrix", re.compile(r"\bldmatrix\.")),
    ("griddepcontrol", re.compile(r"\bgriddepcontrol\.")),
    ("shfl.sync", re.compile(r"\bshfl\.sync\.")),
    ("bar.sync", re.compile(r"\bbar\.sync\b")),
    ("atom", re.compile(r"\batom\.")),
    ("fp16-convert", re.compile(r"\bcvt\.(?:rn\.)?f16\.f32|\bcvt\.f32\.f16")),
)


def entries(path: Path) -> list[dict[str, object]]:
    text = path.read_text()
    found: list[dict[str, object]] = []
    pattern = re.compile(r"^\.visible\s+\.entry\s+(\w+)[\s\S]*?^\}", re.M)
    for match in pattern.finditer(text):
        block = match.group(0)
        found.append(
            {
                "name": match.group(1),
                "source": str(path.relative_to(ROOT)),
                "line": text.count("\n", 0, match.start()) + 1,
                "features": [name for name, regex in FEATURES if regex.search(block)],
            }
        )
    return found


def host_names(text: str) -> list[str]:
    dispatch = text.split("fn_names:", 1)[1].split("section .bss", 1)[0]
    symbols = re.findall(r"\bs_(\w+)\b", dispatch)
    strings = {
        symbol: value
        for symbol, value in re.findall(r'^s_(\w+):\s+db\s+"([^"]+)"', text, re.M)
    }
    try:
        names = [strings[symbol] for symbol in symbols]
    except KeyError as exc:
        raise SystemExit(f"host dispatch references an undefined PTX name symbol: {exc}")
    if len(names) != len(set(names)):
        raise SystemExit("duplicate PTX name in host dispatch table")
    return names


def main() -> None:
    gpu = GPU_ASM.read_text()
    modules = [entry for path in PTX_FILES for entry in entries(path)]
    names = [entry["name"] for entry in modules]
    if len(names) != len(set(names)):
        raise SystemExit("duplicate PTX entry name")
    dispatch = host_names(gpu)
    missing = sorted(set(dispatch) - set(names))
    if missing:
        raise SystemExit(f"host dispatch names missing from PTX module: {missing}")

    ptx_text = PTX_FILES[0].read_text()
    version = re.search(r"^\.version\s+([\d.]+)", ptx_text, re.M)
    target = re.search(r"^\.target\s+(\S+)", ptx_text, re.M)
    if not version or not target:
        raise SystemExit("base PTX module lacks version or target declaration")

    for entry in modules:
        entry["host_dispatched"] = entry["name"] in dispatch
    print(
        json.dumps(
            {
                "ptx_version": version.group(1),
                "target": target.group(1),
                "entry_count": len(modules),
                "host_dispatch_count": len(dispatch),
                "unresolved_entries": sorted(set(names) - set(dispatch)),
                "entries": modules,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
