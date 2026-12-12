#!/usr/bin/env python3
"""Audit source producers for the captured main FFN raw-state stack."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

SOURCE_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
MODEL_SHA256 = "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"
RAW_CAPTURE_SHA256 = "764f959b72e0fb784019a5c5d9b9ebaf2bd376aba7001158c35d8c3cd42e0548"
P293_VALIDATION_SHA256 = "30645b5a078da8e6ce99b60698b47e53d3b0d62580e580250d3ce35d912fb401"
ANCHORS = {
    "src/models/inkling2.cpp": (
        "ggml_tensor * llama_model_inkling2::graph::mix_stack(const std::vector<ggml_tensor *> & list)",
        "ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, list.back(), n_embd, 1, n_tokens), 1e-6f)",
        "ggml_tensor * llama_model_inkling2::graph::mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query)",
        "ggml_tensor * states = mix_stack({cur});",
        "states = ggml_concat(ctx0, mix_stack(blocks), states, 1);",
        "ggml_mul_mat(ctx0, states, queries)",
        "return ggml_mul_mat(ctx0, scores, ggml_cont(ctx0, ggml_transpose(ctx0, states)));",
        "ggml_tensor * inpSA = cur;",
        "blocks.push_back(inpSA);",
        "cur = ggml_add(ctx0, inpSA, cur);",
        "ggml_tensor * ffn_inp = cur;",
        "mix(blocks, cur, layer.ffn_res_query)",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(upstream: Path, evidence: Path) -> dict:
    revision = subprocess.run(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if revision != SOURCE_REVISION:
        raise ValueError(f"upstream source revision mismatch: {revision}")
    source_hashes = {}
    for relative, anchors in ANCHORS.items():
        source_path = upstream / relative
        source = source_path.read_text()
        missing = [anchor for anchor in anchors if anchor not in source]
        if missing:
            raise AssertionError(f"source contract differs in {relative}: {missing}")
        source_hashes[relative] = {"sha256": sha256(source_path), "verified_anchors": len(anchors)}

    validation_path = evidence / "2026-12-06-p1-293-validation.json"
    raw_path = evidence / "2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz"
    if sha256(validation_path) != P293_VALIDATION_SHA256:
        raise ValueError("P1.293 raw-state validation evidence hash mismatch")
    if sha256(raw_path) != RAW_CAPTURE_SHA256:
        raise ValueError("P1.293 raw-state capture hash mismatch")
    validation = json.loads(validation_path.read_text())
    if (
        validation.get("task") != "P1.293"
        or validation.get("model_sha256") != MODEL_SHA256
        or validation.get("raw_sidecar_sha256") != RAW_CAPTURE_SHA256
        or set(validation.get("visits", {})) != {"29", "41"}
        or any(
            not visit.get("bitwise") or not visit.get("all_finite")
            for visit in validation["visits"].values()
        )
    ):
        raise ValueError("P1.293 validated raw-state identity differs")

    return {
        "task": "P1.307",
        "source_revision": revision,
        "model_sha256": MODEL_SHA256,
        "p1_293_validation_sha256": P293_VALIDATION_SHA256,
        "raw_capture_sha256": RAW_CAPTURE_SHA256,
        "source_files": source_hashes,
        "state_roles": {
            "block_last_raw_state": "latest residual stream saved when ip modulo attn_res_block_size is zero",
            "block_previous_raw_state": "previous saved residual stream, recursively RMS-normalized in mix_stack",
            "current_raw_state": "current attention residual stream before FFN residual mixing",
            "mix": "learned ffn_res_query scores normalized state stack; softmax probabilities mix the normalized states",
        },
        "next_computation_boundary": "derive the raw residual stream values from upstream attention/layer outputs and recurrent state rather than consuming P1.293 raw sidecar values",
        "full_runtime_claim": False,
        "gpu_or_performance_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path("build/p1-165-upstream"))
    parser.add_argument("--evidence", type=Path, default=Path("docs/history/evidence"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.upstream, args.evidence)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS P1.307 pinned raw FFN state producer/source audit")


if __name__ == "__main__":
    main()
