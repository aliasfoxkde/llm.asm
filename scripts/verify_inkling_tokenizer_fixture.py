#!/usr/bin/env python3
"""Verify pinned Inkling tokenizer/template bytes and upstream prompt token IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import ClassVar

from jinja2 import Environment, nodes, select_autoescape
from jinja2.ext import Extension
from tokenizers import Tokenizer


class GenerationBlockExtension(Extension):
    """Recognize Transformers' nonstandard generation marker for syntax checking."""

    tags: ClassVar[set[str]] = {"generation"}  # type: ignore[misc]

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.Output([], lineno=lineno)


def validate_assets(
    tokenizer_bytes: bytes, template_bytes: bytes, manifest: dict, fixture: dict
) -> dict:
    model = manifest["base_model"]
    tokenizer = model["tokenizer"]
    template = model["chat_template"]
    for label, data, pinned in (
        ("tokenizer", tokenizer_bytes, tokenizer),
        ("chat_template", template_bytes, template),
    ):
        if len(data) != pinned["bytes"]:
            raise ValueError(f"{label} byte count differs from pinned manifest")
        actual_hash = hashlib.sha256(data).hexdigest()
        if actual_hash != pinned["sha256"]:
            raise ValueError(f"{label} SHA256 differs from pinned manifest")
        if pinned["repository_revision"] != model["revision"]:
            raise ValueError(f"{label} revision differs from pinned model")

    tokenizer_obj = Tokenizer.from_str(tokenizer_bytes.decode("utf-8"))
    prompt = fixture["input"]["prompt_utf8"]
    ids = tokenizer_obj.encode(prompt, add_special_tokens=fixture["input"]["add_special"]).ids
    expected_ids = fixture["input"]["token_ids"]
    if ids != expected_ids:
        raise ValueError(f"tokenizer IDs differ from upstream fixture: {ids} != {expected_ids}")

    try:
        template_text = template_bytes.decode("utf-8")
        Environment(
            extensions=[GenerationBlockExtension], autoescape=select_autoescape(["html", "xml"])
        ).parse(template_text)
    except Exception as exc:
        raise ValueError(
            f"pinned chat template does not parse as Jinja: {type(exc).__name__}"
        ) from exc

    return {
        "schema": "llm.asm.inkling-tokenizer-fixture-validation",
        "schema_version": 1,
        "model_revision": model["revision"],
        "tokenizer_file": tokenizer["file"],
        "tokenizer_bytes": len(tokenizer_bytes),
        "tokenizer_sha256": hashlib.sha256(tokenizer_bytes).hexdigest(),
        "chat_template_file": template["file"],
        "chat_template_bytes": len(template_bytes),
        "chat_template_sha256": hashlib.sha256(template_bytes).hexdigest(),
        "prompt_utf8": prompt,
        "add_special_tokens": fixture["input"]["add_special"],
        "token_ids": ids,
        "matches_upstream_fixture": True,
        "jinja_syntax_parses": True,
        "runtime_executable": False,
    }


def _fetch_asset(asset: dict) -> bytes:
    import requests

    url = f"https://huggingface.co/{asset['repository']}/resolve/{asset['repository_revision']}/{asset['file']}"
    response = requests.get(url, timeout=(30, 180))
    response.raise_for_status()
    return response.content  # type: ignore[no-any-return]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_manifest", type=Path)
    parser.add_argument("upstream_fixture", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.model_manifest.read_text())
    fixture = json.loads(args.upstream_fixture.read_text())
    tokenizer_bytes = _fetch_asset(manifest["base_model"]["tokenizer"])
    template_bytes = _fetch_asset(manifest["base_model"]["chat_template"])
    result = validate_assets(tokenizer_bytes, template_bytes, manifest, fixture)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: {len(result['token_ids'])} fixture token IDs match; "
        f"chat template parses; assets not persisted"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
