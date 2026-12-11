# Architecture Documentation

This document provides architectural overview and diagrams for the llm.asm project.

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         Client Layer                         │
│  (Web Browser, CLI, API Clients)                            │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            │ HTTP/WebSocket
                            │
┌───────────────────────────▼─────────────────────────────────┐
│                      Server Layer                            │
│  - API Endpoints (/v1/chat/completions, /v1/models)        │
│  - Request Validation                                       │
│  - Response Formatting                                      │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            │
┌───────────────────────────▼─────────────────────────────────┐
│                    Session Management                        │
│  - SessionCoordinator                                       │
│  - SessionState_ (state machine)                            │
│  - EventLedger                                              │
│  - CheckpointManager                                        │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            │
┌───────────────────────────▼─────────────────────────────────┐
│                      Inference Engine                        │
│  - Model Loader                                             │
│  - Tokenizer                                                │
│  - Generation Backend (CPU/GPU)                             │
│  - KV Cache Management                                      │
└─────────────────────────────────────────────────────────────┘
```

## Component Interaction

```
User Request
    │
    ▼
API Endpoint
    │
    ▼
SessionCoordinator
    │
    ├─► SessionState_ (validate state)
    │
    ├─► EventLedger (record event)
    │
    ▼
Generation Engine
    │
    ├─► Model Loader (load model)
    │
    ├─► Tokenizer (tokenize input)
    │
    ├─► Backend (CPU/GPU inference)
    │
    ▼
Response Formatter
    │
    ▼
API Response
```

## Data Flow

```
Input Text
    │
    ▼
Tokenizer
    │
    ▼
Token IDs
    │
    ▼
Model Forward Pass
    │
    ├─► KV Cache (update)
    │
    ▼
Logits
    │
    ▼
Sampling Strategy
    │
    ▼
Token Selection
    │
    ▼
Detokenizer
    │
    ▼
Output Text
```

## Session State Machine

```
CREATED
   │
   ▼
READY ◄────────────────────┐
   │                        │
   ▼                        │
QUEUED                      │
   │                        │
   ▼                        │
GENERATING ─────────────────┘
   │
   ├─► AWAITING_TOOLS
   │       │
   │       ▼
   │   QUEUED
   │
   └─► READY

Any State ──► FAILED ──► CLOSED
```

## Key Components

### SessionCoordinator
- Coordinates serialized mutations and generation
- Manages session lifecycle
- Handles tool batches
- Manages transactions

### SessionState_
- Canonical session state with thread-safe transitions
- Enforces state machine rules
- Tracks revisions and events

### EventLedger
- Records all session events
- Provides event history
- Supports checkpointing

### CheckpointManager
- Saves session state
- Restores session state
- Manages checkpoint files

## Deployment Architecture

```
┌─────────────────────────────────────────┐
│         Load Balancer / Reverse Proxy   │
└───────────────────┬─────────────────────┘
                    │
        ┌───────────┴───────────┐
        │                       │
        ▼                       ▼
┌──────────────┐        ┌──────────────┐
│  Server 1    │        │  Server 2    │
│  (llm.asm)   │        │  (llm.asm)   │
└──────────────┘        └──────────────┘
        │                       │
        └───────────┬───────────┘
                    │
                    ▼
        ┌───────────────────────┐
        │   Shared Storage      │
        │   (Models, Checkpoints)│
        └───────────────────────┘
```

## Performance Considerations

- **KV Cache**: Manages memory for key-value pairs
- **Batching**: Batches requests for efficiency
- **Caching**: Caches model weights and embeddings
- **GPU Acceleration**: Optional GPU backend for faster inference

## Security Architecture

- **Authentication**: API key or token-based
- **Authorization**: Role-based access control
- **Input Validation**: Validate all inputs
- **Output Sanitization**: Sanitize outputs
- **Rate Limiting**: Prevent abuse

---

**Status:** Initial architecture documentation  
**Last Updated:** 2026-12-11
