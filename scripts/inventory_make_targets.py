#!/usr/bin/env python3
"""Deterministic Make-target inventory classifier (P8.2).

Parses the repository Makefile, classifies every public rule target into the
P8.2 classes, flags device-affecting targets and their gating, and records
host requirements and side effects. Emits a machine-readable JSON inventory
and a human-readable Markdown table generated from the same parse, so the
catalogue is never a second hand-maintained registry (P8.9).

Classes (P8.2): source-build, unit-oracle, model-backed, integration, docs,
hardware-only, quality, performance, meta.

Usage:
    python3 scripts/inventory_make_targets.py            # write both outputs
    python3 scripts/inventory_make_targets.py --json-only
    python3 scripts/inventory_make_targets.py --check    # verify outputs current

Exit status is nonzero if --check finds the committed outputs stale.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MAKEFILE = REPO_ROOT / "Makefile"
JSON_OUT = REPO_ROOT / "docs" / "tools" / "make-target-inventory.json"
MD_OUT = REPO_ROOT / "docs" / "tools" / "make-target-inventory.md"

# Target-name prefixes that map directly to a class.
PREFIX_CLASS = {
    "build": "source-build",
    "capture": "model-backed",
    "benchmark": "performance",
    "audit": "quality",
    "check": "quality",
    "verify": "quality",
    "docs": "docs",
    "gpu": "hardware-only",
}

# Exact target names that are meta/build orchestration.
META_TARGETS = {"all", "clean", ".PHONY", "inference", "inference-safe"}

# Substrings in a target name that mark hardware/device impact.
DEVICE_NAME_RE = re.compile(r"(gpu|cuda|nvidia|volta|ptx|sm_\d)", re.IGNORECASE)
# Recipe signals that mark actual device usage. A bare ``CUDA_VISIBLE_DEVICES=``
# (empty value) forces CPU-only and is NOT device-affecting; only a non-empty
# assignment (device pinning) counts. ``nvidia-smi``/``GPU_LOCK``/``nvcc`` are
# unambiguous device signals.
DEVICE_RECIPE_RE = re.compile(
    r"(nvidia-smi|GPU_LOCK|nvcc|libcuda|CUDA_VISIBLE_DEVICES=\S)",
)
# Substrings marking remote/privileged host impact.
REMOTE_RECIPE_RE = re.compile(r"\b(ssh|scp|rsync)\b|\bremote\b", re.IGNORECASE)

# Substrings marking model-backed work (needs a model artifact / upstream ref).
MODEL_RE = re.compile(r"(inkling|qwen|model|gguf|mmlu|llama|asmbin|weight)", re.IGNORECASE)

# Substrings marking integration (full runtime/binary wiring, not a single oracle).
INTEGRATION_RE = re.compile(r"(inference|runtime|serve|end.to.end|e2e|full)", re.IGNORECASE)

# Host-requirement signals scanned from the recipe body.
HOST_SIGNALS = {
    "nasm": "NASM assembler",
    "g++": "C++ compiler (g++)",
    "cc ": "C compiler",
    "python3": "Python 3",
    "ld ": "linker",
    "objcopy": "objcopy",
    "ssh": "SSH to a remote host",
    "nvidia-smi": "NVIDIA driver / GPU",
    "CUDA_VISIBLE_DEVICES": "CUDA device selection",
    "flock": "file lock (flock)",
    "cmake": "CMake",
    "make ": "recursive make",
}

# Side-effect signals scanned from the recipe body.
SIDE_EFFECT_SIGNALS = {
    "docs/history/evidence": "writes evidence artifacts",
    "build/": "writes build artifacts",
    "gzip": "compresses artifacts",
    "rm ": "deletes files",
    "> ": "redirects output to files",
    "cmp": "compares against archived fixtures",
}

# A rule target line: starts at column 0, name then colon, not an assignment.
RULE_RE = re.compile(r"^([A-Za-z0-9_.\-]+)\s*:(?!=|::|\?)")
# Variable assignment lines to skip when looking for recipes.
ASSIGN_RE = re.compile(r"^[A-Za-z0-9_.\-]+\s*(:=|\?=|::=|\+=)")


def parse_makefile(text: str) -> dict[str, dict]:
    """Return {target: {"prereqs": str, "recipe": [lines]}} for every rule."""
    targets: dict[str, dict] = {}
    current: str | None = None
    for raw in text.splitlines():
        # Recipe lines are tab-indented; attach to the current target.
        if raw.startswith("\t") and current is not None:
            targets[current]["recipe"].append(raw.strip())
            continue
        if not raw.strip() or raw.lstrip().startswith("#"):
            # Blank/comment lines do not end a recipe in Make, but a non-tab
            # non-blank line does. Keep current target for blank lines only.
            if raw.strip():
                current = None
            continue
        if ASSIGN_RE.match(raw):
            current = None
            continue
        m = RULE_RE.match(raw)
        if m:
            name = m.group(1)
            prereqs = raw[m.end() :].strip()
            # A target may be defined multiple times; merge recipes.
            if name in targets:
                targets[name]["prereqs"] = (targets[name]["prereqs"] + " " + prereqs).strip()
                current = name
            else:
                targets[name] = {"prereqs": prereqs, "recipe": []}
                current = name
        else:
            current = None
    return targets


INCLUDE_RE = re.compile(r"^\s*-?include\s+(.+)$")


def parse_makefile_with_includes(path: Path, base: Path | None = None) -> dict[str, dict]:
    """Parse a Makefile and every ``include`` fragment it pulls in (P8.7).

    ``base`` is the directory include tokens resolve against; defaults to the
    repository root.
    """
    root = base if base is not None else REPO_ROOT
    targets = parse_makefile(path.read_text(encoding="utf-8"))
    seen: set[Path] = {path.resolve()}
    queue = [path]
    while queue:
        current = queue.pop(0)
        for raw in current.read_text(encoding="utf-8").splitlines():
            m = INCLUDE_RE.match(raw)
            if not m:
                continue
            for token in m.group(1).split():
                frag = (root / token).resolve()
                if frag in seen or not frag.is_file():
                    continue
                seen.add(frag)
                for name, info in parse_makefile(frag.read_text(encoding="utf-8")).items():
                    if name in targets:
                        targets[name]["prereqs"] = (
                            targets[name]["prereqs"] + " " + info["prereqs"]
                        ).strip()
                        targets[name]["recipe"].extend(info["recipe"])
                    else:
                        targets[name] = info
                queue.append(frag)
    return targets


def classify(name: str, prereqs: str, recipe: list[str]) -> str:
    blob = name + " " + prereqs + " " + " ".join(recipe)
    # Hardware-only wins: GPU/CUDA/PTX/Volta in the name or a real device signal
    # in the recipe (empty CUDA_VISIBLE_DEVICES= is CPU-only, not device).
    if is_device_affecting(name, recipe):
        return "hardware-only"
    if name in META_TARGETS:
        return "meta"
    prefix = name.split("-", 1)[0]
    if prefix in PREFIX_CLASS:
        return PREFIX_CLASS[prefix]
    if name.startswith("test-"):
        # Model-backed if it references a model artifact or upstream reference.
        if MODEL_RE.search(blob):
            return "model-backed"
        # Integration if it wires the full runtime/binary.
        if INTEGRATION_RE.search(blob):
            return "integration"
        return "unit-oracle"
    if prefix in {"os", "train", "extract", "analyze", "p1"}:
        return "source-build"
    # Fallback: a test target with no model/integration signal is unit-oracle.
    if name.startswith("test"):
        return "unit-oracle"
    return "source-build"


def is_device_affecting(name: str, recipe: list[str]) -> bool:
    """True if the target name or recipe indicates real GPU/device usage."""
    if DEVICE_NAME_RE.search(name):
        return True
    blob = " ".join(recipe)
    return bool(DEVICE_RECIPE_RE.search(blob))


def device_gating(name: str, recipe: list[str]) -> str | None:
    """Describe how a device-affecting target is gated, or None."""
    if not is_device_affecting(name, recipe):
        return None
    blob = " ".join(recipe)
    gates = []
    if "GPU_LOCK" in blob or "flock" in blob:
        gates.append("GPU lock (flock)")
    if re.search(r"CUDA_VISIBLE_DEVICES=\S", blob):
        gates.append("CUDA_VISIBLE_DEVICES pinning")
    if "nvidia-smi" in blob:
        gates.append("nvidia-smi preflight")
    if re.search(r"\bssh\b", blob, re.IGNORECASE):
        gates.append("remote host (SSH)")
    return ", ".join(gates) if gates else "device-affecting (gating not detected in recipe)"


def host_requirements(recipe: list[str]) -> list[str]:
    blob = " ".join(recipe)
    found = []
    for signal, label in HOST_SIGNALS.items():
        if signal in blob:
            found.append(label)
    return found


def side_effects(recipe: list[str]) -> list[str]:
    blob = " ".join(recipe)
    found = []
    for signal, label in SIDE_EFFECT_SIGNALS.items():
        if signal in blob:
            found.append(label)
    return found


# P8.9: deterministic purpose derived from the target name (no second registry).
PURPOSE_PREFIX = {
    "test": "Test",
    "benchmark": "Benchmark",
    "capture": "Capture",
    "gpu": "GPU",
    "docs": "Docs",
    "check": "Check",
    "audit": "Audit",
    "build": "Build",
    "verify": "Verify",
}


def derive_purpose(name: str) -> str:
    """Human-readable purpose from the target name; deterministic, no registry."""
    parts = name.split("-")
    head = PURPOSE_PREFIX.get(parts[0], parts[0].capitalize())
    rest = " ".join(parts[1:]) if len(parts) > 1 else ""
    return f"{head} {rest}".strip() if rest else head


# P8.9: coarse expected-runtime buckets, estimated from class + recipe signals.
RUNTIME_BY_CLASS = {
    "meta": "seconds",
    "source-build": "seconds-minutes",
    "unit-oracle": "seconds-minutes",
    "docs": "seconds",
    "quality": "seconds-minutes",
    "model-backed": "minutes",
    "integration": "minutes-tens of minutes",
    "hardware-only": "minutes-hours (host-dependent)",
    "performance": "hours (sweep)",
}


def estimate_runtime(cls: str, recipe: list[str]) -> str:
    """Coarse expected-runtime bucket; an estimate, not a measurement."""
    blob = " ".join(recipe)
    base = RUNTIME_BY_CLASS.get(cls, "unknown")
    if re.search(r"\bqemu\b", blob):
        return "tens of minutes (emulation)"
    if re.search(r"\b(curl|wget|hf_hub|download)\b", blob, re.IGNORECASE):
        return base + " + download"
    return base


def build_inventory() -> dict:
    targets = parse_makefile_with_includes(MAKEFILE)
    rows = []
    for name in sorted(targets):
        if name == ".PHONY":
            continue
        info = targets[name]
        cls = classify(name, info["prereqs"], info["recipe"])
        rows.append(
            {
                "target": name,
                "purpose": derive_purpose(name),
                "class": cls,
                "expected_runtime": estimate_runtime(cls, info["recipe"]),
                "prereqs": info["prereqs"],
                "device_affecting": cls == "hardware-only",
                "gating": device_gating(name, info["recipe"]),
                "host_requirements": host_requirements(info["recipe"]),
                "side_effects": side_effects(info["recipe"]),
                "recipe_lines": len(info["recipe"]),
            }
        )
    class_counts: dict[str, int] = {}
    for row in rows:
        class_counts[row["class"]] = class_counts.get(row["class"], 0) + 1
    device_count = sum(1 for r in rows if r["device_affecting"])
    return {
        "schema": "make-target-inventory-v1",
        "source": "Makefile",
        "total_targets": len(rows),
        "class_counts": dict(sorted(class_counts.items())),
        "device_affecting_count": device_count,
        "targets": rows,
    }


def render_markdown(inv: dict) -> str:
    lines = [
        "# Make target inventory",
        "",
        "**Generated by** `scripts/inventory_make_targets.py` **from** `Makefile`.",
        "**Do not edit by hand;** regenerate with `python3 scripts/inventory_make_targets.py`.",
        "",
        f"- Total public rule targets: **{inv['total_targets']}**",
        f"- Device-affecting targets: **{inv['device_affecting_count']}** (explicitly gated)",
        "",
        "## Class summary",
        "",
        "| Class | Count |",
        "|---|---:|",
    ]
    for cls, count in inv["class_counts"].items():
        lines.append(f"| {cls} | {count} |")
    lines += [
        "",
        "## Device-affecting targets",
        "",
        "These targets touch GPU/CUDA/PTX/Volta or a remote host and are gated.",
        "They must not run in the default hardware-free PR lane (P8.3/P8.4).",
        "",
        "| Target | Gating |",
        "|---|---|",
    ]
    for row in inv["targets"]:
        if row["device_affecting"]:
            lines.append(f"| `{row['target']}` | {row['gating'] or '—'} |")
    lines += [
        "",
        "## Full target catalog",
        "",
        "Purpose and expected runtime are derived from the target name and class",
        "(deterministic estimates, not measurements). Regenerate, never hand-edit.",
        "",
        "| Target | Purpose | Class | Expected runtime | Device | Host requirements | Side effects |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in inv["targets"]:
        dev = "yes" if row["device_affecting"] else ""
        host = ", ".join(row["host_requirements"]) or "—"
        side = ", ".join(row["side_effects"]) or "—"
        lines.append(
            f"| `{row['target']}` | {row['purpose']} | {row['class']} "
            f"| {row['expected_runtime']} | {dev} | {host} | {side} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json-only", action="store_true", help="write only the JSON inventory")
    ap.add_argument("--check", action="store_true", help="verify committed outputs are current")
    args = ap.parse_args()

    inv = build_inventory()
    json_text = json.dumps(inv, indent=2, sort_keys=False) + "\n"
    md_text = render_markdown(inv)

    if args.check:
        stale = []
        if not JSON_OUT.exists() or JSON_OUT.read_text(encoding="utf-8") != json_text:
            stale.append(str(JSON_OUT.relative_to(REPO_ROOT)))
        if not MD_OUT.exists() or MD_OUT.read_text(encoding="utf-8") != md_text:
            stale.append(str(MD_OUT.relative_to(REPO_ROOT)))
        if stale:
            print("Make-target inventory stale: " + ", ".join(stale), file=sys.stderr)
            return 1
        print("Make-target inventory is current.")
        return 0

    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json_text, encoding="utf-8")
    print(f"wrote {JSON_OUT.relative_to(REPO_ROOT)} ({inv['total_targets']} targets)")
    if not args.json_only:
        MD_OUT.write_text(md_text, encoding="utf-8")
        print(f"wrote {MD_OUT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
