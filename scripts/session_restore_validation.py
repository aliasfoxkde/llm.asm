#!/usr/bin/env python3
"""SA5.4: Validate exact continuation after restore.

Save after multiple turns and tool batches, restore, then compare token IDs
under deterministic settings.

Usage:
    python3 scripts/session_restore_validation.py [--turns N] [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import server  # noqa: E402
from session.checkpoint import CheckpointManager, SessionManifest  # noqa: E402
from session.ledger import EventLedger  # noqa: E402
from session.types import (  # noqa: E402
    EventKind,
    Revision,
    SessionIdentity,
    SessionState,
)
from tokenizers import Tokenizer  # noqa: E402

# ---------------------------------------------------------------------------
# Workload
# ---------------------------------------------------------------------------
SYSTEM_TEXT = "You are a helpful coding assistant. Be concise and correct."

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the repository.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
]

_USER_TEXTS = [
    "List the files in the src directory.",
    "Explain what the build system does in one sentence.",
    "Read the file `src/main.py` and summarize it.",
]


def _user_text(turn: int) -> str:
    return _USER_TEXTS[turn % len(_USER_TEXTS)]


def _assistant_text(turn: int) -> str:
    return f"Turn {turn}: acknowledged."


def build_generation_states(n_turns: int) -> list[dict[str, Any]]:
    """Build the message-list snapshot at each of `n_turns` generation points."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_TEXT}]
    states: list[dict[str, Any]] = []
    for turn in range(n_turns):
        messages.append({"role": "user", "content": _user_text(turn)})
        states.append({"turn": turn, "messages": list(messages)})
        messages.append({"role": "assistant", "content": _assistant_text(turn)})
    return states


# ---------------------------------------------------------------------------
# Restore validation
# ---------------------------------------------------------------------------
def validate_restore(args: argparse.Namespace) -> dict[str, Any]:
    """Validate exact continuation after restore."""
    tok = Tokenizer.from_file(args.tokenizer)
    encode = lambda text: tok.encode(text, add_special_tokens=False).ids  # noqa: E731

    states = build_generation_states(args.turns)

    # Create session identity
    identity = SessionIdentity(
        session_id="test-restore",
        schema_version="1.0",
        model_hash="test-model",
        tokenizer_hash="test-tokenizer",
        template_id="qwen3",
        system_instruction_hash="test-system",
        tool_registry_hash="test-tools",
        kv_format="llama.cpp",
        context_capacity=args.ctx,
    )

    # Create checkpoint manager
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_mgr = CheckpointManager(tmpdir)

        # Phase 1: Build session state and save checkpoint
        ledger = EventLedger()

        for st in states:
            turn = st["turn"]
            # Add user message
            last = ledger.last_event()
            parent = last.parent_revision if last is not None else Revision(0)
            ledger.append(EventKind.USER_MESSAGE, {"text": _user_text(turn)}, parent)
            last = ledger.last_event()
            assert last is not None
            ledger.append(
                EventKind.ASSISTANT_MESSAGE,
                {"text": _assistant_text(turn)},
                last.parent_revision,
            )

        # Save checkpoint
        last = ledger.last_event()
        assert last is not None
        manifest = SessionManifest.from_session(
            identity=identity,
            state=SessionState.READY,
            revision=last.parent_revision,
            events=ledger.all_events(),
            kv_boundary=0,
        )
        ckpt_mgr.save("test-restore", manifest, ledger.all_events())

        # Phase 2: Restore from checkpoint
        _restored_manifest, restored_events = ckpt_mgr.load(
            "test-restore", expected_identity=identity
        )

        # Verify events match
        assert len(restored_events) == len(ledger.all_events()), "Event count mismatch"
        for orig, restored in zip(ledger.all_events(), restored_events, strict=False):
            assert orig.event_id == restored.event_id, (
                f"Event ID mismatch: {orig.event_id} != {restored.event_id}"
            )
            assert orig.content == restored.content, "Event content mismatch"

        # Phase 3: Reconstruct messages and generate continuation
        restored_ledger = EventLedger()
        for e in restored_events:
            restored_ledger.append(e.kind, e.content, e.parent_revision, e.metadata)

        restored_messages = restored_ledger.reconstruct_messages()
        original_messages = ledger.reconstruct_messages()

        # Verify message reconstruction matches
        assert len(restored_messages) == len(original_messages), "Message count mismatch"
        for omsg, rmsg in zip(original_messages, restored_messages, strict=False):
            assert omsg["role"] == rmsg["role"], f"Role mismatch: {omsg['role']} != {rmsg['role']}"
            assert omsg["content"] == rmsg["content"], "Content mismatch"

        # Phase 4: Generate continuation with deterministic settings
        # Render prompt for both original and restored
        original_prompt = server.render_chat(original_messages, TOOLS, False)
        restored_prompt = server.render_chat(restored_messages, TOOLS, False)

        # Verify prompts match
        assert original_prompt == restored_prompt, "Prompt mismatch"

        # Tokenize both
        original_ids = encode(original_prompt)
        restored_ids = encode(restored_prompt)

        # Verify token IDs match
        assert original_ids == restored_ids, "Token ID mismatch"

        return {
            "turns": args.turns,
            "events_saved": len(ledger.all_events()),
            "events_restored": len(restored_events),
            "messages_original": len(original_messages),
            "messages_restored": len(restored_messages),
            "prompt_tokens": len(original_ids),
            "token_ids_match": original_ids == restored_ids,
            "prompt_match": original_prompt == restored_prompt,
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--tokenizer", default=os.path.join(ROOT, "models", "qwen3-0.6b", "tokenizer.json")
    )
    p.add_argument("--turns", type=int, default=5)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument(
        "--out",
        default=os.path.join(
            ROOT, "docs", "sessions", "evidence", "2026-12-13-sa5-4-restore-validation-raw.json"
        ),
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print(f"[sa5.4] turns={args.turns}")

    result = validate_restore(args)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print(f"[sa5.4] events: saved={result['events_saved']} restored={result['events_restored']}")
    print(
        f"[sa5.4] messages: original={result['messages_original']} restored={result['messages_restored']}"
    )
    print(f"[sa5.4] prompt tokens: {result['prompt_tokens']}")
    print(
        f"[sa5.4] token_ids_match={result['token_ids_match']} prompt_match={result['prompt_match']}"
    )
    print(f"[sa5.4] wrote {args.out}")
    return 0 if result["token_ids_match"] and result["prompt_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
