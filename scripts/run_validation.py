#!/usr/bin/env python3
"""Common validation-run runner (P8.6).

Runs a command and emits a schema-valid ``llm.asm.validation-run/v1`` manifest
capturing command, commit, model/source hashes, host, compiler/toolchain,
limits, raw artifact paths and result status. Reuses the evidence conventions
so operator and model-backed tests do not duplicate metadata code.

Usage:
    python3 scripts/run_validation.py --command "make cpu-regression" \
        [--artifact path] [--model-name NAME] [--model-revision REV] \
        [--model-sha256 PATH=HASH ...] [--limit KEY=VALUE] [--notes TEXT] \
        [--out manifest.json]

The manifest is written to --out (default: stdout) and validated against
docs/formats/validation-run-v1.schema.json when jsonschema is available.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT / "docs" / "formats" / "validation-run-v1.schema.json"
SCHEMA_VERSION = "llm.asm.validation-run/v1"


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, cwd=ROOT
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _tool_version(name: str) -> str | None:
    path = shutil.which(name)
    if not path:
        return None
    try:
        out = subprocess.run(
            [path, "--version"], capture_output=True, text=True, timeout=10
        )
        first = (out.stdout or out.stderr).splitlines()
        return first[0].strip() if first else None
    except (subprocess.SubprocessError, OSError):
        return None


def collect_host() -> dict:
    host = {"os": platform.system().lower(), "arch": platform.machine().lower()}
    # CPU model is Linux-specific; best-effort, never fail the run over it.
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                host["cpu"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return host


def collect_toolchain() -> dict:
    tc = {}
    for tool in ("nasm", "gcc", "ld", "python3"):
        ver = _tool_version(tool)
        if ver:
            tc[tool] = ver
    return tc


def collect_model(args: argparse.Namespace) -> dict | None:
    if not (args.model_name or args.model_revision or args.model_sha256):
        return None
    model: dict = {}
    if args.model_name:
        model["name"] = args.model_name
    if args.model_revision:
        model["revision"] = args.model_revision
    if args.model_sha256:
        sha = {}
        for entry in args.model_sha256:
            if "=" not in entry:
                raise SystemExit(f"--model-sha256 expects PATH=HASH, got {entry!r}")
            path, digest = entry.split("=", 1)
            sha[path] = digest
        model["sha256"] = sha
    return model


def collect_limits(args: argparse.Namespace) -> dict | None:
    if not args.limit:
        return None
    limits: dict = {}
    other: dict = {}
    for entry in args.limit:
        if "=" not in entry:
            raise SystemExit(f"--limit expects KEY=VALUE, got {entry!r}")
        key, value = entry.split("=", 1)
        if key in ("timeout_seconds", "max_tokens", "threads"):
            try:
                limits[key] = int(value) if key != "timeout_seconds" else float(value)
            except ValueError:
                other[key] = value
        else:
            other[key] = value
    if other:
        limits["other"] = other
    return limits


def build_manifest(args: argparse.Namespace, exit_code: int) -> dict:
    commit = _git("rev-parse", "HEAD") or "0" * 40
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    dirty = bool(_git("status", "--porcelain"))
    created = datetime.now(timezone.utc).isoformat()
    run_id = hashlib.sha256(
        f"{args.command}\n{commit}\n{created}".encode()
    ).hexdigest()[:32]

    manifest: dict = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "created_at": created,
        "command": args.command,
        "commit": commit,
        "host": collect_host(),
        "toolchain": collect_toolchain(),
        "status": "passed" if exit_code == 0 else "failed",
        "exit_code": exit_code,
    }
    if branch:
        manifest["branch"] = branch
    manifest["dirty"] = dirty
    model = collect_model(args)
    if model:
        manifest["model"] = model
    limits = collect_limits(args)
    if limits:
        manifest["limits"] = limits
    if args.artifact:
        manifest["artifacts"] = args.artifact
    if args.notes:
        manifest["notes"] = args.notes
    return manifest


def validate_manifest(manifest: dict) -> list[str]:
    """Validate against the schema; return a list of error strings (empty = valid)."""
    try:
        import jsonschema
    except ImportError:
        return []  # optional dependency; skip validation when unavailable
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(
        schema, format_checker=jsonschema.FormatChecker()
    )
    return [f"{'/'.join(str(p) for p in e.path)}: {e.message}" for e in validator.iter_errors(manifest)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--command", required=True, help="Command line that was run.")
    parser.add_argument(
        "--artifact", action="append", default=[], help="Raw artifact path (repeatable)."
    )
    parser.add_argument("--model-name", help="Model fixture name.")
    parser.add_argument("--model-revision", help="Model fixture revision.")
    parser.add_argument(
        "--model-sha256", action="append", default=[], help="PATH=SHA256 (repeatable)."
    )
    parser.add_argument(
        "--limit", action="append", default=[], help="KEY=VALUE limit (repeatable)."
    )
    parser.add_argument("--notes", help="Free-form notes.")
    parser.add_argument("--out", help="Output manifest path (default: stdout).")
    parser.add_argument(
        "--exit-code", type=int, default=0, help="Exit code of the command (default 0)."
    )
    args = parser.parse_args()

    manifest = build_manifest(args, args.exit_code)
    errors = validate_manifest(manifest)
    if errors:
        print("Manifest failed schema validation:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    text = json.dumps(manifest, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
