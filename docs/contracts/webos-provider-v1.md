# WebOS Provider Contract v1

## Overview

This document defines the contract between llm.asm and WebOS for local inference services.

## Endpoints

### POST /inference

Run inference on a prompt.

**Request:**
```json
{
  "prompt": "Hello, how are you?",
  "model": "qwen3-8b",
  "max_tokens": 128,
  "temperature": 0.7
}
```

**Response:**
```json
{
  "output": "I'm doing well, thank you!",
  "tokens": 6,
  "latency": 0.15
}
```

### GET /models

List available models.

**Response:**
```json
[
  {"id": "qwen3-8b", "name": "Qwen3 8B"},
  {"id": "qwen3-4b", "name": "Qwen3 4B"}
]
```

### GET /health

Check service health.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

## Error Handling

Errors return HTTP status codes and JSON error bodies:

```json
{
  "error": "model_not_found",
  "message": "Model 'qwen3-8b' not found"
}
```

## Versioning

All requests and responses include API version in headers:

```
X-API-Version: 1.0
```

Version negotiation supported via `Accept` header.

## Capability Discovery

Services advertise capabilities via `/capabilities` endpoint:

```json
{
  "api_version": "1.0",
  "models": ["qwen3-8b", "qwen3-4b"],
  "backends": ["cpu_simd", "cuda_ptx"],
  "features": ["streaming", "batching"]
}
```
