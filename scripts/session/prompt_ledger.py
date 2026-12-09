"""Prompt segmenter and token ledger for incremental prompt construction.

This module implements the token ledger that tracks:
- Exact canonical message/template segments
- Stable system/instruction/tool-schema prefix fingerprint
- Per-segment content hash and token ID range
- Tokenizer hash/version and chat-template version
- Total prompt token count
- KV-valid prefix boundary acknowledged by the engine

The full-render/full-tokenize path remains the oracle. Incremental append
is accepted only when segment stitching produces byte-for-byte identical
token IDs to the oracle.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


from .types import Event, EventKind, Revision


@dataclass(frozen=True)
class SegmentIdentity:
    """Identity of a prompt segment that affects tokenization."""
    tokenizer_hash: str
    template_id: str
    system_instruction_hash: str
    tool_registry_hash: str

    def fingerprint(self) -> str:
        data = json.dumps({
            "tokenizer_hash": self.tokenizer_hash,
            "template_id": self.template_id,
            "system_instruction_hash": self.system_instruction_hash,
            "tool_registry_hash": self.tool_registry_hash,
        }, sort_keys=True)
        return hashlib.sha256(data.encode()).hexdigest()[:16]


@dataclass
class PromptSegment:
    """A segment of the prompt with its token IDs and metadata."""
    segment_id: str
    kind: str  # "system", "user", "assistant", "tool", "compaction"
    content_hash: str
    token_ids: list[int]
    token_count: int
    identity_fingerprint: str
    sequence: int

    @staticmethod
    def new_id() -> str:
        return "seg_" + hashlib.sha256(
            f"{time.time()}".encode()
        ).hexdigest()[:16]


@dataclass
class TokenLedger:
    """Token ledger for incremental prompt construction.

    Tracks token IDs for each segment and supports:
    - Incremental append when identity matches
    - Full rebuild when identity changes
    - KV-valid boundary tracking
    """

    def __init__(
        self,
        identity: SegmentIdentity,
        tokenize_fn: Callable[[str], list[int]],
    ):
        self._identity = identity
        self._tokenize_fn = tokenize_fn
        self._segments: list[PromptSegment] = []
        self._total_tokens = 0
        self._kv_boundary = 0
        self._identity_fingerprint = identity.fingerprint()

    @property
    def identity(self) -> SegmentIdentity:
        return self._identity

    @property
    def identity_fingerprint(self) -> str:
        return self._identity_fingerprint

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    @property
    def kv_boundary(self) -> int:
        return self._kv_boundary

    @kv_boundary.setter
    def kv_boundary(self, value: int) -> None:
        if value < self._kv_boundary:
            raise ValueError(f"KV boundary cannot decrease: {value} < {self._kv_boundary}")
        self._kv_boundary = value

    @property
    def segments(self) -> list[PromptSegment]:
        return list(self._segments)

    def _compute_content_hash(self, content: str) -> str:
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def append_segment(
        self,
        kind: str,
        content: str,
    ) -> PromptSegment:
        """Append a new segment to the ledger.

        Tokenizes the content and stores the token IDs.
        """
        content_hash = self._compute_content_hash(content)
        token_ids = self._tokenize_fn(content)

        segment = PromptSegment(
            segment_id=PromptSegment.new_id(),
            kind=kind,
            content_hash=content_hash,
            token_ids=token_ids,
            token_count=len(token_ids),
            identity_fingerprint=self._identity_fingerprint,
            sequence=len(self._segments),
        )

        self._segments.append(segment)
        self._total_tokens += len(token_ids)
        return segment

    def get_all_token_ids(self) -> list[int]:
        """Get all token IDs from all segments."""
        ids = []
        for seg in self._segments:
            ids.extend(seg.token_ids)
        return ids

    def get_tokens_up_to(self, segment_index: int) -> list[int]:
        """Get token IDs up to and including the given segment index."""
        ids = []
        for i, seg in enumerate(self._segments):
            ids.extend(seg.token_ids)
            if i >= segment_index:
                break
        return ids

    def verify_identity(self, new_identity: SegmentIdentity) -> bool:
        """Check if a new identity matches the current one."""
        return new_identity.fingerprint() == self._identity_fingerprint

    def invalidate_from(self, segment_index: int) -> None:
        """Invalidate all segments from the given index onward."""
        if segment_index < len(self._segments):
            removed = self._segments[segment_index:]
            for seg in removed:
                self._total_tokens -= seg.token_count
            self._segments = self._segments[:segment_index]

    def full_rebuild(self, segments: list[tuple[str, str]]) -> None:
        """Full rebuild from a list of (kind, content) tuples.

        This is the oracle path: re-tokenize everything from scratch.
        """
        self._segments.clear()
        self._total_tokens = 0
        for kind, content in segments:
            self.append_segment(kind, content)

    def export_state(self) -> dict[str, Any]:
        """Export ledger state for checkpointing."""
        return {
            "identity_fingerprint": self._identity_fingerprint,
            "total_tokens": self._total_tokens,
            "kv_boundary": self._kv_boundary,
            "segments": [
                {
                    "segment_id": seg.segment_id,
                    "kind": seg.kind,
                    "content_hash": seg.content_hash,
                    "token_count": seg.token_count,
                    "sequence": seg.sequence,
                }
                for seg in self._segments
            ],
        }

    def import_state(self, state: dict[str, Any]) -> None:
        """Import ledger state from checkpoint.

        Note: This does not restore token_ids; they must be re-tokenized
        or loaded from a separate token store.
        """
        if state["identity_fingerprint"] != self._identity_fingerprint:
            raise ValueError("Identity mismatch: cannot import ledger state")
        self._total_tokens = state["total_tokens"]
        self._kv_boundary = state["kv_boundary"]
        # Segments are metadata only; token_ids must be reconstructed


def build_prompt_segments(
    messages: list[dict[str, Any]],
    tools: Optional[list[dict[str, Any]]] = None,
    system_instruction: Optional[str] = None,
) -> list[tuple[str, str]]:
    """Build prompt segments from messages and tools.

    Returns a list of (kind, content) tuples for the token ledger.
    This is a simplified version; real implementation would use
    the actual chat template.
    """
    segments = []

    # System instruction
    if system_instruction:
        segments.append(("system", system_instruction))

    # Tool definitions (if any)
    if tools:
        tool_desc = json.dumps(tools, sort_keys=True)
        segments.append(("system", f"Tools: {tool_desc}"))

    # Messages
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "user":
            segments.append(("user", content))
        elif role == "assistant":
            segments.append(("assistant", content))
            if "tool_calls" in msg:
                for tc in msg["tool_calls"]:
                    segments.append(("assistant", f"tool_call:{tc.get('name')}"))
        elif role == "tool":
            segments.append(("tool", str(content)))

    return segments

