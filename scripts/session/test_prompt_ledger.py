"""Tests for session prompt_ledger module."""

from __future__ import annotations

from session.prompt_ledger import (
    PromptSegment,
    SegmentIdentity,
    TokenLedger,
    build_prompt_segments,
)


def test_segment_identity_fingerprint() -> None:
    """SegmentIdentity.fingerprint() produces stable hash."""
    identity = SegmentIdentity(
        tokenizer_hash="abc123",
        template_id="template-1",
        system_instruction_hash="def456",
        tool_registry_hash="ghi789",
    )
    fp1 = identity.fingerprint()
    fp2 = identity.fingerprint()
    assert fp1 == fp2
    assert len(fp1) == 16


def test_prompt_segment_new_id() -> None:
    """PromptSegment.new_id() generates unique IDs."""
    id1 = PromptSegment.new_id()
    id2 = PromptSegment.new_id()
    assert id1 != id2
    assert id1.startswith("seg_")


def test_token_ledger_initialization() -> None:
    """TokenLedger initializes with identity and tokenize function."""
    identity = SegmentIdentity(
        tokenizer_hash="abc123",
        template_id="template-1",
        system_instruction_hash="def456",
        tool_registry_hash="ghi789",
    )

    def tokenize_fn(s):
        return [ord(c) for c in s]

    ledger = TokenLedger(identity, tokenize_fn)
    assert ledger.identity == identity
    assert ledger.identity_fingerprint == identity.fingerprint()
    assert ledger.total_tokens == 0
    assert ledger.kv_boundary == 0
    assert ledger.segments == []


def test_token_ledger_append_segment() -> None:
    """TokenLedger.append_segment() adds segment and updates token count."""
    identity = SegmentIdentity(
        tokenizer_hash="abc123",
        template_id="template-1",
        system_instruction_hash="def456",
        tool_registry_hash="ghi789",
    )

    def tokenize_fn(s):
        return [ord(c) for c in s]

    ledger = TokenLedger(identity, tokenize_fn)
    segment = ledger.append_segment("user", "hello")
    assert segment.kind == "user"
    assert segment.token_count == 5
    assert ledger.total_tokens == 5
    assert len(ledger.segments) == 1


def test_token_ledger_kv_boundary_setter() -> None:
    """TokenLedger.kv_boundary setter updates boundary."""
    identity = SegmentIdentity(
        tokenizer_hash="abc123",
        template_id="template-1",
        system_instruction_hash="def456",
        tool_registry_hash="ghi789",
    )

    def tokenize_fn(s):
        return [ord(c) for c in s]

    ledger = TokenLedger(identity, tokenize_fn)
    ledger.kv_boundary = 10
    assert ledger.kv_boundary == 10


def test_token_ledger_kv_boundary_cannot_decrease() -> None:
    """TokenLedger.kv_boundary setter raises ValueError on decrease."""
    identity = SegmentIdentity(
        tokenizer_hash="abc123",
        template_id="template-1",
        system_instruction_hash="def456",
        tool_registry_hash="ghi789",
    )

    def tokenize_fn(s):
        return [ord(c) for c in s]

    ledger = TokenLedger(identity, tokenize_fn)
    ledger.kv_boundary = 10
    try:
        ledger.kv_boundary = 5
        raise AssertionError("Should have raised ValueError")
    except ValueError:
        pass


def test_token_ledger_get_all_token_ids() -> None:
    """TokenLedger.get_all_token_ids() returns all token IDs."""
    identity = SegmentIdentity(
        tokenizer_hash="abc123",
        template_id="template-1",
        system_instruction_hash="def456",
        tool_registry_hash="ghi789",
    )

    def tokenize_fn(s):
        return [ord(c) for c in s]

    ledger = TokenLedger(identity, tokenize_fn)
    ledger.append_segment("user", "ab")
    ledger.append_segment("assistant", "cd")
    all_ids = ledger.get_all_token_ids()
    assert all_ids == [97, 98, 99, 100]


def test_token_ledger_get_tokens_up_to() -> None:
    """TokenLedger.get_tokens_up_to() returns tokens up to segment index."""
    identity = SegmentIdentity(
        tokenizer_hash="abc123",
        template_id="template-1",
        system_instruction_hash="def456",
        tool_registry_hash="ghi789",
    )

    def tokenize_fn(s):
        return [ord(c) for c in s]

    ledger = TokenLedger(identity, tokenize_fn)
    ledger.append_segment("user", "ab")
    ledger.append_segment("assistant", "cd")
    tokens = ledger.get_tokens_up_to(0)
    assert tokens == [97, 98]


def test_token_ledger_verify_identity() -> None:
    """TokenLedger.verify_identity() checks identity match."""
    identity1 = SegmentIdentity(
        tokenizer_hash="abc123",
        template_id="template-1",
        system_instruction_hash="def456",
        tool_registry_hash="ghi789",
    )
    identity2 = SegmentIdentity(
        tokenizer_hash="xyz789",
        template_id="template-2",
        system_instruction_hash="def456",
        tool_registry_hash="ghi789",
    )

    def tokenize_fn(s):
        return [ord(c) for c in s]

    ledger = TokenLedger(identity1, tokenize_fn)
    assert ledger.verify_identity(identity1)
    assert not ledger.verify_identity(identity2)


def test_token_ledger_invalidate_from() -> None:
    """TokenLedger.invalidate_from() removes segments from index."""
    identity = SegmentIdentity(
        tokenizer_hash="abc123",
        template_id="template-1",
        system_instruction_hash="def456",
        tool_registry_hash="ghi789",
    )

    def tokenize_fn(s):
        return [ord(c) for c in s]

    ledger = TokenLedger(identity, tokenize_fn)
    ledger.append_segment("user", "ab")
    ledger.append_segment("assistant", "cd")
    ledger.append_segment("user", "ef")
    ledger.invalidate_from(1)
    assert len(ledger.segments) == 1
    assert ledger.total_tokens == 2


def test_token_ledger_full_rebuild() -> None:
    """TokenLedger.full_rebuild() rebuilds from segments."""
    identity = SegmentIdentity(
        tokenizer_hash="abc123",
        template_id="template-1",
        system_instruction_hash="def456",
        tool_registry_hash="ghi789",
    )

    def tokenize_fn(s):
        return [ord(c) for c in s]

    ledger = TokenLedger(identity, tokenize_fn)
    ledger.append_segment("user", "ab")
    ledger.full_rebuild([("system", "x"), ("user", "yz")])
    assert len(ledger.segments) == 2
    assert ledger.total_tokens == 3


def test_token_ledger_export_import_state() -> None:
    """TokenLedger export_state/import_state round-trips metadata."""
    identity = SegmentIdentity(
        tokenizer_hash="abc123",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
    )
    ledger = TokenLedger(identity, lambda s: [ord(c) for c in s])
    ledger.append_segment("system", "sys")
    ledger.append_segment("user", "hi")
    ledger.kv_boundary = 4

    state = ledger.export_state()
    assert state["identity_fingerprint"] == identity.fingerprint()
    assert state["total_tokens"] == 5
    assert state["kv_boundary"] == 4
    assert len(state["segments"]) == 2

    # Import into a fresh ledger with the same identity
    ledger2 = TokenLedger(identity, lambda s: [ord(c) for c in s])
    ledger2.import_state(state)
    assert ledger2.total_tokens == 5
    assert ledger2.kv_boundary == 4


def test_token_ledger_import_identity_mismatch() -> None:
    """TokenLedger.import_state rejects a different identity."""
    identity = SegmentIdentity(
        tokenizer_hash="abc123",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
    )
    other = SegmentIdentity(
        tokenizer_hash="zzz999",
        template_id="template-1",
        system_instruction_hash="ghi789",
        tool_registry_hash="jkl012",
    )
    ledger = TokenLedger(identity, lambda s: [ord(c) for c in s])
    ledger.append_segment("user", "hi")
    state = ledger.export_state()

    ledger2 = TokenLedger(other, lambda s: [ord(c) for c in s])
    try:
        ledger2.import_state(state)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_build_prompt_segments_all_roles() -> None:
    """build_prompt_segments handles system, tools, user, assistant, tool roles."""
    messages: list[dict[str, object]] = [
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "content": "calling",
            "tool_calls": [{"name": "get_weather"}],
        },
        {"role": "tool", "content": "sunny"},
    ]
    tools = [{"name": "get_weather", "parameters": {}}]
    segments = build_prompt_segments(messages, tools=tools, system_instruction="be helpful")
    kinds = [k for k, _ in segments]
    assert kinds[0] == "system"  # system instruction
    assert kinds[1] == "system"  # tools
    assert ("user", "weather?") in segments
    assert ("assistant", "calling") in segments
    assert ("assistant", "tool_call:get_weather") in segments
    assert ("tool", "sunny") in segments


def test_build_prompt_segments_defaults() -> None:
    """build_prompt_segments with no tools/system yields only message segments."""
    segments = build_prompt_segments([{"role": "user", "content": "hi"}])
    assert segments == [("user", "hi")]
