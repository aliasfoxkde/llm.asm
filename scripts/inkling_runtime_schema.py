#!/usr/bin/env python3
"""Build a non-executable Inkling runtime metadata proposal from pinned headers."""

from __future__ import annotations

import hashlib
import json
import argparse
from pathlib import Path

from inkling_loop_reference import InklingLoopConfig


UNSUPPORTED_FEATURES = (
    "inkling2_loop_attention_and_relative_bias",
    "recurrent_convolution_state_execution",
    "cross_pass_message_controller_execution",
    "sigmoid_top8_moe_execution",
    "inkling_quantized_tensor_decoding",
    "inkling_tokenizer_chat_template_and_adapter_execution",
)


def build_proposal(inventory: dict, model_manifest: dict, inventory_path: str) -> dict:
    model = model_manifest["base_model"]
    config = model["config"]
    architecture = inventory.get("architecture")
    if architecture != "inkling2_loop":
        raise ValueError("unsupported architecture")
    if "inkling2_loop" not in model.get("architecture", ""):
        raise ValueError("pinned model manifest is not Inkling2Loop")
    candidate = next(
        (
            item
            for item in model_manifest.get("gguf_candidates", [])
            if item.get("file") == inventory.get("file")
        ),
        None,
    )
    if candidate is None or candidate.get("bytes") != inventory.get("file_size"):
        raise ValueError("inventory does not match a pinned GGUF candidate")

    meta = inventory.get("metadata", {})
    expected = {
        "inkling2_loop.block_count": config["layers"],
        "inkling2_loop.embedding_length": config["hidden_size"],
        "inkling2_loop.loop.start": config["loop_start_layer"],
        "inkling2_loop.loop.end": config["loop_end_layer"],
        "inkling2_loop.loop.count": config["loop_passes"],
        "inkling2_loop.loop.gate_rank": 64,
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"GGUF metadata mismatch for {key}")
    if meta.get("inkling2_loop.loop.varying") is not False:
        raise ValueError("only fixed-count loop metadata is supported")

    loop = InklingLoopConfig(
        physical_layers=config["layers"],
        loop_start=config["loop_start_layer"],
        loop_end=config["loop_end_layer"],
        passes=config["loop_passes"],
        gate_rank=expected["inkling2_loop.loop.gate_rank"],
    )
    visits = []
    for visit_id, (physical_layer, pass_index) in enumerate(loop.layer_visits()):
        visits.append(
            {
                "visit_id": visit_id,
                "physical_layer": physical_layer,
                "pass_index": pass_index,
                "weight_key": f"blk.{physical_layer}",
                "state_slot": loop.state_slot(physical_layer, pass_index),
            }
        )
    names = [item.get("name") for item in inventory.get("tensors", [])]
    if len(names) != inventory.get("tensor_count") or len(set(names)) != len(names):
        raise ValueError("physical tensor inventory count or names are invalid")
    return {
        "schema": "llm.asm.inkling-runtime-proposal",
        "schema_version": 1,
        "architecture": architecture,
        "base_model_revision": model["revision"],
        "source_gguf": candidate["file"],
        "source_gguf_sha256": candidate["sha256"],
        "source_inventory": inventory_path,
        "source_tensor_count": len(names),
        "physical_layers": config["layers"],
        "loop": {
            "start": config["loop_start_layer"],
            "end_exclusive": config["loop_end_layer"],
            "passes": config["loop_passes"],
            "gate_rank": expected["inkling2_loop.loop.gate_rank"],
            "varying": False,
        },
        "weight_identity": "physical_layer_shared_across_visits",
        "state_identity": "unique_state_slot_per_visit",
        "visits": visits,
        "unimplemented_features": list(UNSUPPORTED_FEATURES),
        "runtime_executable": False,
    }


def validate_proposal(proposal: dict) -> None:
    if (
        proposal.get("schema") != "llm.asm.inkling-runtime-proposal"
        or proposal.get("schema_version") != 1
    ):
        raise ValueError("unsupported proposal schema")
    if proposal.get("runtime_executable") is not False:
        raise ValueError("proposal must remain non-executable")
    if proposal.get("unimplemented_features") != list(UNSUPPORTED_FEATURES):
        raise ValueError("unimplemented architecture features must be explicit")
    loop = proposal.get("loop", {})
    cfg = InklingLoopConfig(
        physical_layers=proposal.get("physical_layers", 0),
        loop_start=loop.get("start", -1),
        loop_end=loop.get("end_exclusive", -1),
        passes=loop.get("passes", 0),
        gate_rank=loop.get("gate_rank", 0),
        varying=loop.get("varying", True),
    )
    expected = [
        {
            "visit_id": i,
            "physical_layer": layer,
            "pass_index": pass_index,
            "weight_key": f"blk.{layer}",
            "state_slot": cfg.state_slot(layer, pass_index),
        }
        for i, (layer, pass_index) in enumerate(cfg.layer_visits())
    ]
    visits = proposal.get("visits")
    if visits != expected:
        raise ValueError("execution visits or per-visit state slots are invalid")
    if len({item["state_slot"] for item in visits}) != len(visits):
        raise ValueError("state slots must be unique per visit")


def load_and_build(inventory_path: Path, manifest_path: Path) -> dict:
    raw = inventory_path.read_bytes()
    inventory = json.loads(raw)
    manifest = json.loads(manifest_path.read_text())
    proposal = build_proposal(inventory, manifest, inventory_path.name)
    proposal["source_inventory_sha256"] = hashlib.sha256(raw).hexdigest()
    validate_proposal(proposal)
    return proposal


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("model_manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    proposal = load_and_build(args.inventory, args.model_manifest)
    args.out.write_text(json.dumps(proposal, indent=2) + "\n")
    print(
        f"PASS: non-executable schema proposal; {len(proposal['visits'])} visits, "
        f"{proposal['source_tensor_count']} physical tensors"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
