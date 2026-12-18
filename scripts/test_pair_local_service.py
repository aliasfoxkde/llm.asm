#!/usr/bin/env python3
"""Tests for pair_local_service pairing prototype."""

from __future__ import annotations

import time

import pytest
from pair_local_service import PairingService


def test_generate_pairing_code_default_length() -> None:
    """generate_pairing_code creates 6-character code by default."""
    service = PairingService()
    code = service.generate_pairing_code()
    assert len(code) == 6
    assert code.isalnum()


def test_generate_pairing_code_custom_length() -> None:
    """generate_pairing_code respects custom length."""
    service = PairingService()
    code = service.generate_pairing_code(length=8)
    assert len(code) == 8


def test_generate_pairing_code_invalid_length() -> None:
    """generate_pairing_code rejects invalid length."""
    service = PairingService()
    with pytest.raises(ValueError, match="code length must be 4-12"):
        service.generate_pairing_code(length=3)


def test_generate_pairing_code_excludes_ambiguous() -> None:
    """generate_pairing_code excludes ambiguous characters (O, I, L)."""
    service = PairingService()
    # Generate multiple codes to increase chance of hitting excluded chars
    for _ in range(10):
        code = service.generate_pairing_code(length=12)
        assert "O" not in code
        assert "I" not in code
        assert "L" not in code


def test_validate_pairing_code_valid() -> None:
    """validate_pairing_code accepts valid code."""
    service = PairingService()
    code = service.generate_pairing_code()
    assert service.validate_pairing_code(code) is True


def test_validate_pairing_code_invalid() -> None:
    """validate_pairing_code rejects invalid code."""
    service = PairingService()
    assert service.validate_pairing_code("INVALID") is False


def test_validate_pairing_code_one_time_use() -> None:
    """validate_pairing_code enforces one-time use."""
    service = PairingService()
    code = service.generate_pairing_code()
    assert service.validate_pairing_code(code) is True
    assert service.validate_pairing_code(code) is False  # Second use fails


def test_validate_pairing_code_expired() -> None:
    """validate_pairing_code rejects expired code."""
    service = PairingService(code_ttl_seconds=0.1)
    code = service.generate_pairing_code()
    time.sleep(0.2)
    assert service.validate_pairing_code(code) is False


def test_issue_token() -> None:
    """issue_token creates a bearer token."""
    service = PairingService()
    token = service.issue_token()
    assert isinstance(token, str)
    assert len(token) > 0


def test_validate_token_valid() -> None:
    """validate_token accepts valid token."""
    service = PairingService()
    token = service.issue_token()
    assert service.validate_token(token) is True


def test_validate_token_invalid() -> None:
    """validate_token rejects invalid token."""
    service = PairingService()
    assert service.validate_token("invalid-token") is False


def test_validate_token_expired() -> None:
    """validate_token rejects expired token."""
    service = PairingService(token_ttl_seconds=0.1)
    token = service.issue_token()
    time.sleep(0.2)
    assert service.validate_token(token) is False


def test_revoke_token() -> None:
    """revoke_token marks token as revoked."""
    service = PairingService()
    token = service.issue_token()
    assert service.revoke_token(token) is True
    assert service.validate_token(token) is False


def test_revoke_token_nonexistent() -> None:
    """revoke_token returns False for nonexistent token."""
    service = PairingService()
    assert service.revoke_token("nonexistent") is False


def test_pair_valid_code() -> None:
    """pair validates code and issues token."""
    service = PairingService()
    code = service.generate_pairing_code()
    token = service.pair(code)
    assert token is not None
    assert service.validate_token(token) is True


def test_pair_invalid_code() -> None:
    """pair returns None for invalid code."""
    service = PairingService()
    token = service.pair("INVALID")
    assert token is None


def test_pair_expired_code() -> None:
    """pair returns None for expired code."""
    service = PairingService(code_ttl_seconds=0.1)
    code = service.generate_pairing_code()
    time.sleep(0.2)
    token = service.pair(code)
    assert token is None


def test_discover_capabilities_valid_token() -> None:
    """discover_capabilities returns capabilities for valid token."""
    service = PairingService()
    token = service.issue_token()
    caps = service.discover_capabilities(token)
    assert caps is not None
    assert "api_version" in caps
    assert "models" in caps
    assert "backends" in caps
    assert "features" in caps


def test_discover_capabilities_invalid_token() -> None:
    """discover_capabilities returns None for invalid token."""
    service = PairingService()
    caps = service.discover_capabilities("invalid-token")
    assert caps is None


def test_discover_capabilities_revoked_token() -> None:
    """discover_capabilities returns None for revoked token."""
    service = PairingService()
    token = service.issue_token()
    service.revoke_token(token)
    caps = service.discover_capabilities(token)
    assert caps is None


def test_full_pairing_flow() -> None:
    """Full pairing flow: generate code, pair, discover capabilities."""
    service = PairingService()
    code = service.generate_pairing_code()
    token = service.pair(code)
    assert token is not None

    caps = service.discover_capabilities(token)
    assert caps is not None
    assert caps["api_version"] == "1.0.0"
    assert "qwen3-0.6b-q8_0" in caps["models"]
    assert "cpu" in caps["backends"]
    assert "inference" in caps["features"]


def test_capabilities_default() -> None:
    """PairingService has default capabilities."""
    service = PairingService()
    assert service.capabilities["api_version"] == "1.0.0"
    assert isinstance(service.capabilities["models"], list)
    assert isinstance(service.capabilities["backends"], list)
    assert isinstance(service.capabilities["features"], list)
