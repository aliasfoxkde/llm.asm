#!/usr/bin/env python3
"""Render the pinned Inkling chat template with Hugging Face Transformers, without inference."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import cast

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast
from transformers import __version__ as TRANSFORMERS_VERSION
from transformers.tokenization_utils_base import BatchEncoding


def render_template(
    tokenizer_bytes: bytes, template_bytes: bytes, manifest: dict, context: dict
) -> dict:
    model = manifest["base_model"]
    for label, data, pinned in (
        ("tokenizer", tokenizer_bytes, model["tokenizer"]),
        ("chat template", template_bytes, model["chat_template"]),
    ):
        if len(data) != pinned["bytes"]:
            raise ValueError(f"{label} byte count differs from the pinned manifest")
        if hashlib.sha256(data).hexdigest() != pinned["sha256"]:
            raise ValueError(f"{label} hash differs from the pinned manifest")
        if pinned["repository_revision"] != model["revision"]:
            raise ValueError(f"{label} revision differs from model manifest")

    messages = context.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("template context must contain messages")
    if type(context.get("add_generation_prompt")) is not bool:
        raise ValueError("add_generation_prompt must be an explicit boolean")
    kwargs = context.get("template_kwargs", {})
    if not isinstance(kwargs, dict):
        raise ValueError("template_kwargs must be an object")

    raw_tokenizer = Tokenizer.from_str(tokenizer_bytes.decode("utf-8"))
    template_text = template_bytes.decode("utf-8")
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw_tokenizer, chat_template=template_text
    )
    rendered = cast(
        "str",
        hf_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=context["add_generation_prompt"],
            **kwargs,
        ),
    )
    hf_encoded = cast(
        "BatchEncoding",
        hf_tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=context["add_generation_prompt"],
            **kwargs,
        ),
    )
    alternate_rendered = cast(
        "str",
        hf_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=not context["add_generation_prompt"],
            **kwargs,
        ),
    )
    direct_ids = raw_tokenizer.encode(rendered, add_special_tokens=False).ids
    ids = hf_encoded["input_ids"]
    if ids != direct_ids:
        raise ValueError(
            "Transformers tokenized template output differs from direct pinned-tokenizer encoding"
        )
    if not ids or any(
        type(token_id) is not int or token_id < 0 or token_id >= model["config"]["vocab_size"]
        for token_id in ids
    ):
        raise ValueError("rendered token IDs are empty or outside the pinned model vocabulary")

    return {
        "schema": "llm.asm.inkling-chat-template-render",
        "schema_version": 1,
        "model_revision": model["revision"],
        "tokenizer_sha256": model["tokenizer"]["sha256"],
        "chat_template_sha256": model["chat_template"]["sha256"],
        "transformers_version": TRANSFORMERS_VERSION,
        "tokenizers_version": __import__("tokenizers").__version__,
        "context": context,
        "rendered_prompt": rendered,
        "rendered_prompt_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
        "token_ids": ids,
        "token_count": len(ids),
        "alternate_generation_prompt_rendered_sha256": hashlib.sha256(
            alternate_rendered.encode("utf-8")
        ).hexdigest(),
        "generation_prompt_changes_render": alternate_rendered != rendered,
        "transformers_ids_match_direct_encoding": True,
        "template_rendered": True,
        "model_inference_performed": False,
        "runtime_executable": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_manifest", type=Path)
    parser.add_argument("context", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from verify_inkling_tokenizer_fixture import _fetch_asset

    manifest = json.loads(args.model_manifest.read_text())
    context = json.loads(args.context.read_text())
    tok = _fetch_asset(manifest["base_model"]["tokenizer"])
    template = _fetch_asset(manifest["base_model"]["chat_template"])
    result = render_template(tok, template, manifest, context)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"PASS: rendered pinned template and verified {result['token_count']} token IDs; no inference"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
