# WebOS Provider Contract v1

**Status:** Draft — contract definition for the WebOS provider/service interface.
**Date:** 2026-12-13
**Parent:** [P7.17 design](../planning/2026-12-09-p7-17-webos-contract.md)

## Overview

The WebOS provider contract defines how a WebOS image discovers, pairs with,
and consumes an llm.asm inference service. It is transport-agnostic: the same
contract applies to a local paired service (P7.15) and a future remote
endpoint. All requests and responses carry an explicit API version.

## Endpoints

### `GET /capabilities`

Advertises supported capabilities. No authentication required (pre-pairing
discovery).

```json
{
  "api_version": "1.0.0",
  "models": [{"id": "qwen3-0.6b-q8_0", "name": "Qwen3 0.6B Q8_0"}],
  "backends": ["cpu"],
  "features": ["inference", "tokenize"]
}
```

### `POST /inference`

Runs inference. Requires a bearer token issued through pairing.

Request:

```json
{
  "api_version": "1.0.0",
  "model": "qwen3-0.6b-q8_0",
  "prompt": "Hello",
  "max_tokens": 128,
  "temperature": 0.7
}
```

Response:

```json
{
  "api_version": "1.0.0",
  "output": "Hello! How can I help you?",
  "tokens": 7,
  "latency_ms": 123.4,
  "finish_reason": "stop"
}
```

### `GET /health`

Liveness/readiness. No authentication required.

```json
{"status": "healthy", "model_loaded": true}
```

## Request/Response format

- All bodies are JSON, UTF-8.
- `api_version` is required in every request and echoed in every response.
- Unknown fields are ignored (forward compatibility); missing required fields
  are rejected with `400`.

## Error handling

| HTTP status | `error.code` | Meaning |
|---|---|---|
| 400 | `bad_request` | Malformed or missing required fields |
| 401 | `unauthorized` | Missing/invalid/expired/revoked token |
| 404 | `not_found` | Unknown model or endpoint |
| 429 | `rate_limited` | Too many requests |
| 500 | `internal` | Provider failure |
| 503 | `unavailable` | Model not loaded |

Error body:

```json
{"api_version": "1.0.0", "error": {"code": "unauthorized", "message": "token expired"}}
```

## Versioning

- **Major:** breaking changes (field removal, semantic change). Deprecated with
  at least one minor release of overlap; old majors return `410 Gone` with a
  `Deprecation` header after the overlap window.
- **Minor:** additive changes (new optional fields, new endpoints). Clients
  MUST ignore unknown fields.
- Version negotiation: the client sends its supported `api_version`; the
  provider responds with the highest mutually supported version or `406`
  `unsupported_version`.

## Mock-to-real image tests

A WebOS image is validated against both a mock provider (deterministic
responses, no model) and the real provider. The same contract test suite runs
against both; only the provider implementation differs. See
`scripts/webos_provider_mock.py` and `tests/test_webos_provider_contract.py`.
