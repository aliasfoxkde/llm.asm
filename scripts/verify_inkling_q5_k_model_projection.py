#!/usr/bin/env python3
"""Capture a pinned upstream Inkling head activation and verify one actual Q5_K row."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, cast

import numpy as np
from verify_inkling_q5_k_projection_row import verify_row

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "What is 1 + 1?"
EXPECTED_LOGICAL_LAYERS = 48
EXPECTED_EMBEDDING_WIDTH = 2304


def parse_capture(path: Path) -> tuple[np.ndarray, float, dict]:
    fields: dict[str, Any] = {}
    for line in path.read_text().splitlines():
        key, value = line.split("\t", 1)
        if key == "activation_hex":
            fields[key] = value.split(",") if value else []
        elif key in fields:
            raise ValueError(f"duplicate upstream capture field: {key}")
        else:
            fields[key] = value
    required = {
        "format",
        "prompt",
        "prompt_token_count",
        "last_prompt_token_id",
        "logical_layer_count",
        "capture_layer_id",
        "embedding_width",
        "output_logit_token_id",
        "output_logit_hex",
        "activation_hex",
    }
    allowed = required | {"output_logit_count"}
    if (
        not required.issubset(fields)
        or not set(fields).issubset(allowed)
        or fields["format"] != "inkling-output-projection-input-v1"
    ):
        raise ValueError("upstream capture fields or format are invalid")
    if fields["prompt"] != PROMPT:
        raise ValueError("captured prompt differs from the fixed reference prompt")
    width = int(cast("int", fields["embedding_width"]))
    layers = int(cast("int", fields["logical_layer_count"]))
    if (
        width != EXPECTED_EMBEDDING_WIDTH
        or layers != EXPECTED_LOGICAL_LAYERS
        or int(cast("int", fields["capture_layer_id"])) != layers
        or int(cast("int", fields["output_logit_token_id"])) != 0
    ):
        raise ValueError("captured layer, embedding or output-row identity is unexpected")
    if len(cast("list[str]", fields["activation_hex"])) != width:
        raise ValueError("upstream activation width is incomplete")
    activation = np.asarray(
        [float.fromhex(value) for value in cast("list[str]", fields["activation_hex"])],
        dtype=np.float32,
    )
    if not np.isfinite(activation).all():
        raise ValueError("upstream activation contains non-finite values")
    logit = float.fromhex(cast("str", fields["output_logit_hex"]))
    metadata = {
        key: fields[key] for key in fields if key not in {"activation_hex", "output_logit_hex"}
    }
    return activation, logit, metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--capture-executable", type=Path)
    source.add_argument("--capture-file", type=Path)
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument(
        "--capture-output",
        type=Path,
        help="preserve the upstream capture here when using --capture-executable",
    )
    parser.add_argument(
        "--upstream-logits-output",
        type=Path,
        help="write all unpadded upstream logits here; requires --capture-executable",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.capture_file:
        if args.capture_output or args.upstream_logits_output:
            parser.error("capture output options are only valid with --capture-executable")
        activation, upstream_logit, capture_metadata = parse_capture(args.capture_file)
        capture_run_stat = None
    else:

        def file_identity(path: Path) -> tuple[int, int, int, int]:
            st = path.stat()
            return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns

        before = file_identity(args.model)
        if args.capture_output:
            capture = args.capture_output
            capture.parent.mkdir(parents=True, exist_ok=True)
            command = [str(args.capture_executable), str(args.model), str(capture), PROMPT]
            if args.upstream_logits_output:
                args.upstream_logits_output.parent.mkdir(parents=True, exist_ok=True)
                command.append(str(args.upstream_logits_output))
            subprocess.run(command, check=True)
            activation, upstream_logit, capture_metadata = parse_capture(capture)
        else:
            with tempfile.TemporaryDirectory(prefix="inkling-head-input-") as tmp:
                capture = Path(tmp) / "capture.tsv"
                command = [str(args.capture_executable), str(args.model), str(capture), PROMPT]
                if args.upstream_logits_output:
                    args.upstream_logits_output.parent.mkdir(parents=True, exist_ok=True)
                    command.append(str(args.upstream_logits_output))
                subprocess.run(command, check=True)
                activation, upstream_logit, capture_metadata = parse_capture(capture)
        after = file_identity(args.model)
        if before != after:
            raise ValueError("pinned model file changed during upstream CPU inference")
        capture_run_stat = {
            "device": before[0],
            "inode": before[1],
            "bytes": before[2],
            "mtime_ns": before[3],
        }
    result = verify_row(args.model, args.row, activation, upstream_logit)
    result["upstream_capture"] = {
        **capture_metadata,
        "activation_sha256": hashlib.sha256(activation.tobytes()).hexdigest(),
        "api": "llama_set_embeddings_layer_inp(ctx, llama_model_n_layer(model), true) / llama_get_embeddings_layer_inp",
        "pinned_llama_cpp_revision": "171527522610996f5f0acf12334e185156ca8f44",
        "cpu_only": True,
        "capture_executable_sha256": (
            hashlib.sha256(args.capture_executable.read_bytes()).hexdigest()
            if args.capture_executable
            else None
        ),
        "model_stat_before_after_capture": capture_run_stat,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: upstream final activation dot matches output.weight row {args.row}; "
        f"softcapped logit token 0 error {result['upstream_output_row_logit_check']['absolute_error']:.7g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
