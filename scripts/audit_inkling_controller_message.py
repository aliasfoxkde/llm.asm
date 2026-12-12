#!/usr/bin/env python3
"""Audit the remaining layer-11 loop-message input against pinned graph data."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from inkling_tensor_views import InklingTensorCatalog
from verify_inkling_ffn_multivisit_mix import (
    MODEL_SHA256,
    REVISION,
)
from verify_inkling_ffn_multivisit_mix import (
    parse as parse_control,
)

EXPECTED_TRACE_SHA256 = "790953c29a9f68d559b549919f3e74517f0d24ddf96f89ccbb6e6c88776b7635"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_catalog(root: Path) -> InklingTensorCatalog:
    evidence = root / "docs/history/evidence"
    return InklingTensorCatalog.from_evidence(
        json.loads((evidence / "2026-12-04-inkling-model-manifest.json").read_text()),
        json.loads((evidence / "2026-12-04-t5500-inkling-iq3s-runtime-tensors.json").read_text()),
        json.loads((evidence / "2026-12-05-p1-132-inkling-sidecar-v1.json").read_text()),
        json.loads((evidence / "2026-12-05-p1-122-inkling-tensor-role-map.json").read_text()),
    )


def audit(root: Path, trace: Path) -> dict:
    upstream = root / "build/p1-165-upstream"
    source_files = {
        "inkling2.cpp": upstream / "src/models/inkling2.cpp",
        "inkling2-loop.cpp": upstream / "src/models/inkling2-loop.cpp",
    }
    revision = subprocess.run(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if revision != REVISION:
        raise ValueError(f"pinned source revision differs: {revision}")
    source = {name: path.read_text() for name, path in source_files.items()}
    required = {
        "inkling2.cpp": (
            "ggml_tensor * llama_model_inkling2::graph::mix(",
            "ggml_tensor * states = mix_stack({cur});",
            "ggml_soft_max_ext(ctx0, scores",
            "ggml_tensor * llama_model_inkling2::graph::control(",
            "auto message = [&](int ctrl)",
            "control(cur, message(LOOP_CTRL_FFN), *loop, LOOP_CTRL_FFN)",
        ),
        "inkling2-loop.cpp": (
            "bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());",
            "mix(bank, bank_out, loop.msg_query)",
        ),
    }
    for name, snippets in required.items():
        if any(snippet not in source[name] for snippet in snippets):
            raise AssertionError(f"pinned graph source contract differs in {name}")

    if sha256(trace) != EXPECTED_TRACE_SHA256:
        raise ValueError("P1.263 control trace hash mismatch")
    metadata, visits = parse_control(trace, "inkling-ffn-control-capture-v2")
    if (
        metadata.get("source_revision") != REVISION
        or metadata.get("prompt_token_count") != "8"
        or metadata.get("state_slots") != "29,41"
        or set(visits) != {"29", "41"}
    ):
        raise ValueError("pinned control capture metadata differs")
    for slot in ("29", "41"):
        message = visits[slot]["message"]
        state_stack = visits[slot]["normalized_state_stack"]
        if (
            message["meta"].get("shape") != "2304,8,1,1"
            or message["values"].size != 2304 * 8
            or state_stack["meta"].get("shape") != "2304,3,8,1"
            or state_stack["values"].size != 2304 * 3 * 8
        ):
            raise ValueError(f"captured main FFN mix/message dimensions differ at slot {slot}")

    catalog = load_catalog(root)
    query = catalog.get("blk.11.loop_msg_query.weight")
    if (query.ggml_type_id, query.rank, query.shape, query.byte_size) != (
        0,
        2,
        (2304, 4),
        2304 * 4 * 4,
    ):
        raise ValueError("loop message query tensor descriptor differs")
    inventory = json.loads(
        (
            root / "docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json"
        ).read_text()
    )
    loop_config = inventory["metadata"]
    if (
        loop_config.get("inkling2_loop.loop.start") != 6
        or loop_config.get("inkling2_loop.loop.end") != 18
        or loop_config.get("inkling2_loop.loop.count") != 3
        or loop_config.get("inkling2_loop.loop.gate_rank") != 64
    ):
        raise ValueError("loop topology metadata differs from the pinned model")

    return {
        "task": "P1.286",
        "model_sha256": MODEL_SHA256,
        "source_revision": REVISION,
        "source_files": {
            name: {"path": str(path), "sha256": sha256(path)} for name, path in source_files.items()
        },
        "capture_sha256": EXPECTED_TRACE_SHA256,
        "captured_message": {
            slot: {
                "elements": int(visits[slot]["message"]["values"].size),
                "shape": [2304, 8, 1, 1],
            }
            for slot in ("29", "41")
        },
        "main_ffn_mix_state_stack_capture": {
            "shape": [2304, 3, 8, 1],
            "message_mix_input": False,
        },
        "catalog_bound_loop_message_query": {
            "name": query.name,
            "ggml_type_id": query.ggml_type_id,
            "rank": query.rank,
            "shape": list(query.shape),
            "byte_size": query.byte_size,
            "offset": query.offset,
        },
        "loop_topology": {
            "start_layer": 6,
            "end_layer_exclusive": 18,
            "passes": 3,
            "controller_rank": 64,
        },
        "missing_minimum_connector": "normalized previous-pass bank state stack and message-mix output ancestry at slots 29/41",
        "next_task": "P1.287 capture the normalized loop message-mix state stack, bind the layer-11 loop_msg_query tensor, and validate computed message output",
        "full_runtime_claim": False,
        "gpu_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root, args.trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS pinned loop-message graph, capture boundary, topology and catalog query audit")


if __name__ == "__main__":
    main()
