#!/usr/bin/env python3
"""Convert supported legacy asm-llm CLI flags into runtime config v1."""

from __future__ import annotations

import argparse
import json
import re
from typing import Sequence


HASH_RE = re.compile(r"^[0-9a-f]{64}$")


class StrictArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise ValueError(message)


def migrate_cli_args(
    cli_args: Sequence[str],
    *,
    model_sha256: str,
    backend: str = "cpu",
    device_uuid: str | None = None,
) -> dict:
    if not HASH_RE.fullmatch(model_sha256):
        raise ValueError("a verified lowercase model SHA-256 is required")
    if backend not in {"cpu", "cuda-sm80", "cuda-volta"}:
        raise ValueError(f"unsupported backend: {backend}")
    if backend == "cpu" and device_uuid is not None:
        raise ValueError("CPU backend must not specify a device UUID")
    if backend != "cpu" and (device_uuid is None or not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", device_uuid)):
        raise ValueError("CUDA backend requires a full GPU UUID")

    parser = StrictArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("-m", dest="model_path", required=True)
    parser.add_argument("-t", dest="threads", default="auto")
    parser.add_argument("-c", dest="context_tokens", type=int, default=2048)
    parser.add_argument("-n", dest="max_new_tokens", type=int, default=128)
    parser.add_argument("--temp", dest="temperature", type=float, default=0.0)
    parser.add_argument("--topp", dest="top_p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--think", action="store_true")
    args = parser.parse_args(list(cli_args))

    if args.threads != "auto":
        try:
            args.threads = int(args.threads)
        except ValueError as exc:
            raise ValueError("threads must be 'auto' or an integer") from exc
        if not 1 <= args.threads <= 256:
            raise ValueError("threads must be between 1 and 256")
    if not 1 <= args.context_tokens <= 32768:
        raise ValueError("context must be between 1 and 32768 tokens")
    if not 1 <= args.max_new_tokens <= 32768:
        raise ValueError("max generated tokens must be between 1 and 32768")
    if not 0 <= args.temperature <= 2:
        raise ValueError("temperature must be between 0 and 2")
    if not 0 < args.top_p <= 1:
        raise ValueError("top-p must be greater than 0 and at most 1")
    if not 0 <= args.seed <= 4294967295:
        raise ValueError("seed must be an unsigned 32-bit integer")
    return {
        "schema_version": 1,
        "policy": {"mode": "manual"},
        "model": {"path": args.model_path, "sha256": model_sha256},
        "selection": {"backend": backend, "device_uuid": device_uuid},
        "runtime": {"threads": args.threads, "context_tokens": args.context_tokens, "max_new_tokens": args.max_new_tokens},
        "sampling": {"temperature": args.temperature, "top_p": args.top_p, "seed": args.seed, "think": args.think},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda-sm80", "cuda-volta"), default="cpu")
    parser.add_argument("--device-uuid")
    parser.add_argument("legacy_args", nargs=argparse.REMAINDER, help="legacy asm-llm options after --")
    args = parser.parse_args()
    try:
        legacy_args = args.legacy_args[1:] if args.legacy_args[:1] == ["--"] else args.legacy_args
        config = migrate_cli_args(legacy_args, model_sha256=args.model_sha256, backend=args.backend, device_uuid=args.device_uuid)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(config, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
