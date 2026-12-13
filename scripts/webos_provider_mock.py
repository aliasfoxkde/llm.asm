#!/usr/bin/env python3
"""P7.17: WebOS provider mock + contract validation.

Implements the mock provider and the contract test suite from
docs/contracts/webos-provider-v1.md. The mock is deterministic: same request
in, same response out. A real provider must pass the same contract tests.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

API_VERSION = "1.0.0"

ERROR_CODES = {
    400: "bad_request",
    401: "unauthorized",
    404: "not_found",
    429: "rate_limited",
    500: "internal",
    503: "unavailable",
}


class ContractError(Exception):
    """Raised when a provider violates the contract."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class MockProvider:
    """Deterministic mock provider for contract testing."""

    def __init__(self) -> None:
        self.models = [
            {"id": "mock-model-1", "name": "Mock Model 1"},
            {"id": "mock-model-2", "name": "Mock Model 2"},
        ]
        self.model_ids = {m["id"] for m in self.models}

    def capabilities(self) -> dict:
        return {
            "api_version": API_VERSION,
            "models": self.models,
            "backends": ["mock"],
            "features": ["inference"],
        }

    def inference(self, request: dict) -> dict:
        if request.get("api_version") != API_VERSION:
            raise ContractError(400, "bad_request", "api_version required and must match")
        prompt = request.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ContractError(400, "bad_request", "prompt required")
        model = request.get("model")
        if model not in self.model_ids:
            raise ContractError(404, "not_found", f"unknown model: {model}")
        max_tokens = request.get("max_tokens", 64)
        if not isinstance(max_tokens, int) or max_tokens < 1:
            raise ContractError(400, "bad_request", "max_tokens must be a positive integer")
        # Deterministic response: echo the prompt, fixed token count.
        output = f"mock response to: {prompt}"
        tokens = min(len(output.split()), max_tokens)
        return {
            "api_version": API_VERSION,
            "output": output,
            "tokens": tokens,
            "latency_ms": 1.0,
            "finish_reason": "stop",
        }

    def health(self) -> dict:
        return {"status": "healthy", "model_loaded": True}


def check_contract(provider: Any) -> list[str]:
    """Run the contract test suite against a provider. Returns failure list."""
    failures: list[str] = []

    def check(name: str, fn) -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - contract suite reports all
            failures.append(f"{name}: {exc}")

    def capabilities_contract() -> None:
        caps = provider.capabilities()
        assert caps["api_version"] == API_VERSION, "api_version mismatch"
        assert (
            isinstance(caps["models"], list) and caps["models"]
        ), "models must be a non-empty list"
        for model in caps["models"]:
            assert "id" in model and "name" in model, "model needs id and name"
        assert isinstance(caps["backends"], list), "backends must be a list"
        assert isinstance(caps["features"], list), "features must be a list"

    def inference_contract() -> None:
        resp = provider.inference(
            {
                "api_version": API_VERSION,
                "model": provider.capabilities()["models"][0]["id"],
                "prompt": "Hello",
                "max_tokens": 16,
            }
        )
        assert resp["api_version"] == API_VERSION, "response must echo api_version"
        assert (
            isinstance(resp["output"], str) and resp["output"]
        ), "output must be a non-empty string"
        assert (
            isinstance(resp["tokens"], int) and resp["tokens"] >= 0
        ), "tokens must be a non-negative int"
        assert isinstance(resp["latency_ms"], (int, float)), "latency_ms must be numeric"
        assert resp["finish_reason"] in ("stop", "length"), "finish_reason must be stop or length"

    def inference_errors() -> None:
        # Missing prompt -> 400.
        try:
            provider.inference({"api_version": API_VERSION, "model": "mock-model-1"})
            raise AssertionError("missing prompt must raise 400")
        except ContractError as exc:
            assert (
                exc.status == 400 and exc.code == "bad_request"
            ), f"expected 400 bad_request, got {exc.status} {exc.code}"
        # Unknown model -> 404.
        try:
            provider.inference(
                {
                    "api_version": API_VERSION,
                    "model": "no-such-model",
                    "prompt": "Hi",
                }
            )
            raise AssertionError("unknown model must raise 404")
        except ContractError as exc:
            assert (
                exc.status == 404 and exc.code == "not_found"
            ), f"expected 404 not_found, got {exc.status} {exc.code}"

    def health_contract() -> None:
        health = provider.health()
        assert health["status"] in (
            "healthy",
            "degraded",
            "unhealthy",
        ), "status must be a known value"
        assert isinstance(health.get("model_loaded"), bool), "model_loaded must be a bool"

    check("capabilities", capabilities_contract)
    check("inference", inference_contract)
    check("inference_errors", inference_errors)
    check("health", health_contract)
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P7.17 WebOS provider contract check.")
    parser.add_argument(
        "--mock", action="store_true", help="Run the contract suite against the mock provider"
    )
    args = parser.parse_args(argv)

    if not args.mock:
        parser.print_help()
        return 0

    provider = MockProvider()
    failures = check_contract(provider)
    if failures:
        print("❌ Contract violations:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("✅ Mock provider passes the WebOS provider contract v1 suite.")
    print(json.dumps(provider.capabilities(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
