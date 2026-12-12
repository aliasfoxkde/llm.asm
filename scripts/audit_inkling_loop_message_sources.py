#!/usr/bin/env python3
"""Audit the two raw states normalized into the captured FFN loop message."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from audit_inkling_controller_message import load_catalog
from verify_inkling_control_projection_capture import parse
from verify_inkling_ffn_multivisit_mix import MODEL_SHA256, REVISION

MESSAGE_SHA256 = "ab9e24d9d2f0da08beb755e06b1629f483a2dabd842c9af1c5265c3cde7c93bf"
SLOTS = ("29", "41")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(root: Path, sidecar: Path) -> dict:
    source_root = root / "build/p1-165-upstream"
    source_paths = {
        "inkling2.cpp": source_root / "src/models/inkling2.cpp",
        "inkling2-loop.cpp": source_root / "src/models/inkling2-loop.cpp",
    }
    revision = subprocess.run(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if revision != REVISION:
        raise ValueError(f"pinned source revision differs: {revision}")
    source = {name: path.read_text() for name, path in source_paths.items()}
    required = {
        "inkling2.cpp": (
            "ggml_tensor * llama_model_inkling2::graph::mix_stack(",
            "ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, list.back(), n_embd, 1, n_tokens), 1e-6f)",
            "ggml_tensor * states = mix_stack({cur});",
            "states = ggml_concat(ctx0, mix_stack(blocks), states, 1);",
        ),
        "inkling2-loop.cpp": (
            "bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());",
            "bank_out = cur;",
            "mix(bank, bank_out, loop.msg_query)",
        ),
    }
    for name, snippets in required.items():
        if any(snippet not in source[name] for snippet in snippets):
            raise AssertionError(f"pinned raw-state lineage differs in {name}")
    if sha256(sidecar) != MESSAGE_SHA256:
        raise ValueError("P1.287 message sidecar hash mismatch")
    metadata, visits = parse(sidecar)
    if (
        metadata.get("format") != "inkling-ffn-loop-message-v1"
        or metadata.get("source_revision") != REVISION
        or metadata.get("prompt_token_count") != "8"
        or metadata.get("state_slots") != ",".join(SLOTS)
        or set(visits) != set(SLOTS)
    ):
        raise ValueError("P1.287 message capture identity differs")

    state_visits = {}
    for slot in SLOTS:
        record = visits[slot]["normalized_message_state_stack"]
        if (
            record.get("op") != "CONCAT"
            or record.get("type") != "f32"
            or record.get("shape") != "2304,2,8,1"
            or record.get("query_tensor") != "blk.11.loop_msg_query.weight"
            or record.get("query_index") != "3"
        ):
            raise ValueError(f"normalized message stack metadata differs at slot {slot}")
        state_visits[slot] = {
            "normalized_state_count": 2,
            "state_0_source": "the single prior-pass bank block output",
            "state_1_source": "the prior-pass bank_out final core output",
            "normalization": "RMSNorm(epsilon=1e-6) per state before concatenation",
            "raw_source_capture_missing": True,
        }

    catalog = load_catalog(root)
    query = catalog.get("blk.11.loop_msg_query.weight")
    if (query.ggml_type_id, query.rank, query.shape, query.byte_size) != (
        0,
        2,
        (2304, 4),
        2304 * 4 * 4,
    ):
        raise ValueError("catalog loop-message query descriptor differs")
    return {
        "task": "P1.289",
        "model_sha256": MODEL_SHA256,
        "source_revision": REVISION,
        "source_files": {name: {"sha256": sha256(path)} for name, path in source_paths.items()},
        "message_sidecar_sha256": MESSAGE_SHA256,
        "visits": state_visits,
        "catalog_bound_query": {
            "name": query.name,
            "ggml_type_id": query.ggml_type_id,
            "rank": query.rank,
            "shape": list(query.shape),
            "byte_size": query.byte_size,
            "offset": query.offset,
        },
        "raw_state_connector": {
            "state_0": "capture the sole tensor in bank before mix_stack RMS normalization",
            "state_1": "capture bank_out before mix_stack RMS normalization",
            "target_shape": [2304, 1, 8, 1],
            "epsilon": 1e-6,
            "next_task": "P1.290 capture both raw message-mix source states and validate C RMS normalization",
        },
        "full_runtime_claim": False,
        "gpu_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--message-sidecar", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root, args.message_sidecar)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS pinned source lineage and two raw loop-message RMS inputs")


if __name__ == "__main__":
    main()
