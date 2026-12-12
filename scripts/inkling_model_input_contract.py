#!/usr/bin/env python3
"""Bind the pinned Inkling runtime proposal to verified tokenizer/template fixtures.

This emits metadata only. It does not encode prompts, convert weights, or enable runtime use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


SCHEMA = "llm.asm.inkling-model-input-contract"
SCHEMA_VERSION = 1


def build_contract(
    proposal: dict, manifest: dict, fixture: dict, proposal_sha256: str | None = None
) -> dict:
    if (
        proposal.get("schema") != "llm.asm.inkling-runtime-proposal"
        or proposal.get("schema_version") != 1
    ):
        raise ValueError("unsupported runtime proposal")
    if proposal.get("runtime_executable") is not False:
        raise ValueError("runtime proposal must remain non-executable")

    model = manifest.get("base_model", {})
    revision = model.get("revision")
    if not revision or "inkling2_loop" not in model.get("architecture", ""):
        raise ValueError("pinned model manifest is not Inkling2Loop")
    if (
        proposal.get("architecture") != "inkling2_loop"
        or proposal.get("base_model_revision") != revision
    ):
        raise ValueError("runtime proposal does not match pinned Inkling architecture/revision")

    candidate = next(
        (
            x
            for x in manifest.get("gguf_candidates", [])
            if x.get("file") == proposal.get("source_gguf")
        ),
        None,
    )
    if candidate is None or candidate.get("sha256") != proposal.get("source_gguf_sha256"):
        raise ValueError("runtime proposal GGUF identity does not match manifest")

    tokenizer = model.get("tokenizer", {})
    template = model.get("chat_template", {})
    checks = (
        ("model_revision", revision),
        ("tokenizer_file", tokenizer.get("file")),
        ("tokenizer_bytes", tokenizer.get("bytes")),
        ("tokenizer_sha256", tokenizer.get("sha256")),
        ("chat_template_file", template.get("file")),
        ("chat_template_bytes", template.get("bytes")),
        ("chat_template_sha256", template.get("sha256")),
    )
    for key, expected in checks:
        if expected is None or fixture.get(key) != expected:
            raise ValueError(f"tokenizer fixture does not match pinned manifest: {key}")
    ids = fixture.get("token_ids")
    prompt = fixture.get("prompt_utf8")
    if (
        fixture.get("schema") != "llm.asm.inkling-tokenizer-fixture-validation"
        or fixture.get("schema_version") != 1
        or not fixture.get("matches_upstream_fixture")
        or not fixture.get("jinja_syntax_parses")
        or fixture.get("runtime_executable") is not False
        or type(fixture.get("add_special_tokens")) is not bool
        or not isinstance(prompt, str)
        or not prompt
        or not isinstance(ids, list)
        or not ids
        or any(
            type(token_id) is not int
            or not 0 <= token_id < model.get("config", {}).get("vocab_size", 0)
            for token_id in ids
        )
    ):
        raise ValueError("tokenizer fixture is incomplete, invalid, or executable")

    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "architecture": "inkling2_loop",
        "model_revision": revision,
        "source_gguf": candidate["file"],
        "source_gguf_sha256": candidate["sha256"],
        "vocab_size": model["config"]["vocab_size"],
        "tokenizer": {
            "file": tokenizer["file"],
            "bytes": tokenizer["bytes"],
            "sha256": tokenizer["sha256"],
            "fixture_prompt_utf8": prompt,
            "fixture_add_special_tokens": fixture.get("add_special_tokens"),
            "fixture_token_ids": ids,
        },
        "chat_template": {
            "file": template["file"],
            "bytes": template["bytes"],
            "sha256": template["sha256"],
            "syntax_parses": True,
            "rendered": False,
        },
        "runtime_proposal_sha256": proposal_sha256,
        "runtime_executable": False,
        "unimplemented_features": list(proposal.get("unimplemented_features", [])),
    }


def validate_contract(contract: dict) -> None:
    if contract.get("schema") != SCHEMA or contract.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported model input contract")
    if contract.get("runtime_executable") is not False:
        raise ValueError("model input contract must remain non-executable")
    if contract.get("architecture") != "inkling2_loop":
        raise ValueError("unsupported model input architecture")
    vocab_size = contract.get("vocab_size", 0)
    tok = contract.get("tokenizer", {})
    ids = tok.get("fixture_token_ids")
    if (
        not isinstance(vocab_size, int)
        or vocab_size <= 0
        or not isinstance(ids, list)
        or not ids
        or any(type(token_id) is not int or not 0 <= token_id < vocab_size for token_id in ids)
    ):
        raise ValueError("tokenizer IDs exceed the pinned vocabulary")
    template = contract.get("chat_template", {})
    if template.get("syntax_parses") is not True or template.get("rendered") is not False:
        raise ValueError("chat template must be syntax-checked and not claimed rendered")
    for field in ("file", "sha256"):
        if not tok.get(field) or not template.get(field):
            raise ValueError("tokenizer/template identity is incomplete")


def load_contract(proposal_path: Path, manifest_path: Path, fixture_path: Path) -> dict:
    proposal_raw = proposal_path.read_bytes()
    result = build_contract(
        json.loads(proposal_raw),
        json.loads(manifest_path.read_text()),
        json.loads(fixture_path.read_text()),
        hashlib.sha256(proposal_raw).hexdigest(),
    )
    validate_contract(result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposal", type=Path)
    parser.add_argument("model_manifest", type=Path)
    parser.add_argument("tokenizer_fixture", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    contract = load_contract(args.proposal, args.model_manifest, args.tokenizer_fixture)
    args.out.write_text(json.dumps(contract, indent=2) + "\n")
    print("PASS: pinned tokenizer/template attached to non-executable Inkling input contract")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
