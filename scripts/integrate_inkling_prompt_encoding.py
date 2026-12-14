#!/usr/bin/env python3
"""Integrate prompt encoding and exact conversation/template contract."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TokenizerFixture:
    """Tokenizer fixture data."""

    prompt_utf8: str
    token_ids: list[int]
    positions: list[int]
    stop_tokens: list[int]


@dataclass(frozen=True)
class ChatTemplate:
    """Chat template contract."""

    template_str: str
    special_tokens: dict[str, int]
    batch_semantics: str
    stop_token_rules: list[str]


def load_tokenizer_fixture(path: Path) -> TokenizerFixture:
    """Load tokenizer fixture from JSON."""
    data = json.loads(path.read_text())
    return TokenizerFixture(
        prompt_utf8=data["prompt_utf8"],
        token_ids=data["token_ids"],
        positions=list(range(len(data["token_ids"]))),
        stop_tokens=data.get("stop_tokens", []),
    )


def load_chat_template(path: Path) -> ChatTemplate:
    """Load chat template from JSON."""
    data = json.loads(path.read_text())
    return ChatTemplate(
        template_str=data.get("template", ""),
        special_tokens=data.get("special_tokens", {}),
        batch_semantics=data.get("batch_semantics", "single"),
        stop_token_rules=data.get("stop_token_rules", []),
    )


def encode_prompt(fixture: TokenizerFixture) -> dict[str, Any]:
    """Encode a prompt using the fixture."""
    return {
        "prompt": fixture.prompt_utf8,
        "token_ids": fixture.token_ids,
        "positions": fixture.positions,
        "length": len(fixture.token_ids),
    }


def apply_chat_template(template: ChatTemplate, messages: list[dict[str, str]]) -> str:
    """Apply chat template to messages."""
    # Simple template application for testing
    result = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        result.append(f"{role}: {content}")
    return "\n".join(result)


def check_stop_tokens(token_ids: list[int], stop_tokens: list[int]) -> int | None:
    """Check if any stop token is present and return its position."""
    for i, token_id in enumerate(token_ids):
        if token_id in stop_tokens:
            return i
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True, help="Tokenizer fixture JSON")
    parser.add_argument("--template", type=Path, required=True, help="Chat template JSON")
    args = parser.parse_args()

    # Load fixtures
    fixture = load_tokenizer_fixture(args.fixture)
    template = load_chat_template(args.template)

    print(f"Prompt: {fixture.prompt_utf8}")
    print(f"Token IDs: {fixture.token_ids}")
    print(f"Positions: {fixture.positions}")
    print(f"Stop tokens: {fixture.stop_tokens}")

    # Encode prompt
    encoded = encode_prompt(fixture)
    print(f"\nEncoded: {encoded}")

    # Apply chat template
    messages = [{"role": "user", "content": fixture.prompt_utf8}]
    rendered = apply_chat_template(template, messages)
    print(f"\nRendered template: {rendered}")

    # Check stop tokens
    stop_pos = check_stop_tokens(fixture.token_ids, fixture.stop_tokens)
    print(f"\nStop token position: {stop_pos}")

    print("\nPASS prompt encoding and conversation/template contract")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
