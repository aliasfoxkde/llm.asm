#!/usr/bin/env python3
"""Tests for webos_provider_mock contract validation."""

from __future__ import annotations

import pytest
from webos_provider_mock import API_VERSION, ContractError, MockProvider, check_contract


def test_contract_error_initialization() -> None:
    """ContractError stores status, code, and message."""
    error = ContractError(400, "bad_request", "test message")
    assert error.status == 400
    assert error.code == "bad_request"
    assert error.message == "test message"
    assert str(error) == "test message"


def test_mock_provider_capabilities() -> None:
    """MockProvider returns valid capabilities."""
    provider = MockProvider()
    caps = provider.capabilities()

    assert caps["api_version"] == API_VERSION
    assert isinstance(caps["models"], list)
    assert len(caps["models"]) > 0
    assert isinstance(caps["backends"], list)
    assert isinstance(caps["features"], list)


def test_mock_provider_health() -> None:
    """MockProvider returns healthy status."""
    provider = MockProvider()
    health = provider.health()

    assert health["status"] == "healthy"
    assert health["model_loaded"] is True


def test_mock_provider_inference_valid() -> None:
    """MockProvider processes valid inference request."""
    provider = MockProvider()
    request = {
        "api_version": API_VERSION,
        "prompt": "test prompt",
        "model": "mock-model-1",
        "max_tokens": 10,
    }
    response = provider.inference(request)

    assert response["api_version"] == API_VERSION
    assert "output" in response
    assert "tokens" in response
    assert "latency_ms" in response
    assert response["finish_reason"] == "stop"


def test_mock_provider_inference_missing_api_version() -> None:
    """MockProvider rejects request without api_version."""
    provider = MockProvider()
    request = {"prompt": "test", "model": "mock-model-1"}

    with pytest.raises(ContractError) as exc_info:
        provider.inference(request)

    assert exc_info.value.status == 400
    assert exc_info.value.code == "bad_request"


def test_mock_provider_inference_wrong_api_version() -> None:
    """MockProvider rejects request with wrong api_version."""
    provider = MockProvider()
    request = {
        "api_version": "2.0.0",
        "prompt": "test",
        "model": "mock-model-1",
    }

    with pytest.raises(ContractError) as exc_info:
        provider.inference(request)

    assert exc_info.value.status == 400


def test_mock_provider_inference_missing_prompt() -> None:
    """MockProvider rejects request without prompt."""
    provider = MockProvider()
    request = {"api_version": API_VERSION, "model": "mock-model-1"}

    with pytest.raises(ContractError) as exc_info:
        provider.inference(request)

    assert exc_info.value.status == 400


def test_mock_provider_inference_empty_prompt() -> None:
    """MockProvider rejects request with empty prompt."""
    provider = MockProvider()
    request = {"api_version": API_VERSION, "prompt": "", "model": "mock-model-1"}

    with pytest.raises(ContractError) as exc_info:
        provider.inference(request)

    assert exc_info.value.status == 400


def test_mock_provider_inference_unknown_model() -> None:
    """MockProvider rejects request with unknown model."""
    provider = MockProvider()
    request = {
        "api_version": API_VERSION,
        "prompt": "test",
        "model": "unknown-model",
    }

    with pytest.raises(ContractError) as exc_info:
        provider.inference(request)

    assert exc_info.value.status == 404
    assert exc_info.value.code == "not_found"


def test_mock_provider_inference_invalid_max_tokens() -> None:
    """MockProvider rejects request with invalid max_tokens."""
    provider = MockProvider()
    request = {
        "api_version": API_VERSION,
        "prompt": "test",
        "model": "mock-model-1",
        "max_tokens": 0,
    }

    with pytest.raises(ContractError) as exc_info:
        provider.inference(request)

    assert exc_info.value.status == 400


def test_check_contract_passes() -> None:
    """check_contract passes for valid MockProvider."""
    provider = MockProvider()
    failures = check_contract(provider)

    assert isinstance(failures, list)
    assert len(failures) == 0
