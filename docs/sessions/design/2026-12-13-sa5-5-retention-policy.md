# SA5.5: Secret and Data Retention Policy

**Date:** 2026-12-13
**Branch:** stable
**Status:** Documented

## Overview

This document defines where session data lives, what is stored, file permissions, delete lifecycle, and caller responsibility for encryption.

## Data Classification

### Session Checkpoints

**Location:** Caller-specified `checkpoint_dir` (default: none; caller must provide)

**Contents:**
- `SessionManifest`: session identity, revision, event count, checksums, KV boundary, pending tool batch, token ledger state
- `Event` list: full transcript events (user messages, assistant messages, tool calls, tool results)

**Sensitivity:** HIGH — contains full conversation history including user prompts and assistant responses

**File permissions:** Caller responsibility. Default: 0644 (readable by owner, readable by group/others). Production deployments should use 0600 (owner-only).

**Encryption:** Caller responsibility. The session layer does not encrypt checkpoints. Production deployments must encrypt at rest (e.g., disk encryption, encrypted filesystem, or application-level encryption before write).

### In-Memory Session State

**Location:** Process memory (RAM)

**Contents:**
- Active session state machine
- Event ledger (append-only transcript)
- Token ledger (segmented prompt cache)
- KV boundary tracking
- Pending tool batches

**Sensitivity:** HIGH — same as checkpoints

**Retention:** Until session close or process exit. No automatic persistence to disk unless checkpoint is explicitly saved.

### Logs and Diagnostics

**Location:** stdout/stderr (caller-controlled)

**Contents:**
- Session lifecycle events (create, close, error)
- Operation status (queue position, revision, state)
- Metrics (latency, token counts, cache hits)

**Sensitivity:** MEDIUM — no prompt content, no credentials, no tokens

**Retention:** Caller responsibility. Standard log rotation applies.

## What Is NOT Stored

- **API keys:** Never stored in session state, manifests, or logs. Caller passes via `--api-key` flag or `LLMASM_API_KEY` env var; used for request authentication only, not persisted.
- **Model weights:** Loaded from disk by engine; not copied to session state.
- **KV cache:** Engine-internal; session layer tracks boundary only, not cache contents.
- **Token IDs:** Stored in token ledger (in-memory only); not persisted to checkpoint unless explicitly saved via `token_ledger_state` field.

## Delete Lifecycle

### Explicit Delete

Caller invokes `CheckpointManager.delete(session_id)` to remove checkpoint file. Returns `True` if deleted, `False` if not found.

### Session Close

When session closes (`SessionState.CLOSED`), in-memory state is discarded. Checkpoint file (if saved) remains on disk until explicitly deleted.

### Process Exit

All in-memory state is lost. Checkpoint files (if saved) remain on disk.

## Caller Responsibilities

1. **Encryption:** Encrypt checkpoint files at rest if they contain sensitive data. The session layer does not provide encryption.
2. **File permissions:** Set appropriate permissions (0600 recommended) on checkpoint directory and files.
3. **Retention policy:** Define and enforce retention policy for checkpoint files. Delete old checkpoints when no longer needed.
4. **Access control:** Restrict access to checkpoint directory. Only authorized processes should read/write checkpoints.
5. **Audit logging:** Log checkpoint save/load/delete operations if required by compliance policy.

## Verification

### No Secrets in Manifests

Verified: `SessionManifest` contains only:
- Identity hashes (model, tokenizer, system instruction, tool registry)
- Revision numbers and checksums
- Event count and KV boundary
- Pending tool batch metadata (call IDs, names, argument hashes — not full arguments)
- Token ledger state (segment hashes and token counts — not full token IDs)

No API keys, credentials, or raw prompt content in manifest.

### No Secrets in Logs

Verified: Session logs contain only:
- Session ID (opaque identifier)
- Operation status (pending, generating, completed, failed)
- Metrics (latency, token counts, cache hits)
- Error messages (no prompt content)

No API keys, credentials, or raw prompt content in logs.

## Production Deployment Checklist

- [ ] Checkpoint directory on encrypted filesystem or encrypted volume
- [ ] Checkpoint files with 0600 permissions
- [ ] Retention policy defined and enforced (e.g., delete after 30 days)
- [ ] Access control: checkpoint directory readable only by session process
- [ ] Audit logging enabled for checkpoint operations
- [ ] Backup policy: if checkpoints are backed up, ensure backups are also encrypted
- [ ] Disaster recovery: test restore from encrypted backup

## References

- SA5.1: Session manifest format (`scripts/session/checkpoint.py`)
- SA5.2: Atomic checkpoint save (`CheckpointManager.save()`)
- SA5.3: Restore validation (`CheckpointManager.load()`)
- SA5.4: Exact continuation after restore (`scripts/session_restore_validation.py`)
