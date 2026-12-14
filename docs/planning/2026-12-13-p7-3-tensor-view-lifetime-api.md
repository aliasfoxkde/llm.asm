# P7.3 Bounded Tensor-View and Mapping Lifetime API Design

**Date:** 2026-12-13  
**Task:** P7.3 - Define bounded tensor-view and mapping lifetime APIs  
**Status:** Design document

## Overview

This document defines the bounded tensor-view and mapping lifetime APIs for the Inkling runtime model object. It specifies ownership, range validity, unmap order, concurrent-read rules, and behavior when the backing artifact changes.

## API Design

### TensorView Ownership

Each `TensorView` is owned by the `InklingTensorCatalog` and represents a read-only metadata descriptor. Views are immutable and do not hold file descriptors or memory mappings.

**Ownership rules:**
- `InklingTensorCatalog` owns all `TensorView` instances
- Views are created during catalog initialization and remain valid for the catalog's lifetime
- Views do not hold references to file descriptors or memory mappings
- Views are safe to share across threads (immutable)

### Mapping Lifetime

The `VerifiedTensorPayloads` class owns the file descriptor and manages memory mappings for tensor data.

**Ownership rules:**
- `VerifiedTensorPayloads` owns the file descriptor
- Memory mappings are created on-demand and cached per tensor
- Mappings are released when the `VerifiedTensorPayloads` instance is closed
- The file descriptor is closed when `VerifiedTensorPayloads.close()` is called

**Lifetime guarantees:**
- File descriptor is valid from construction until `close()`
- Memory mappings are valid from creation until `close()` or tensor eviction
- No mappings survive after `close()` returns

### Range Validity

Tensor ranges are validated against the catalog's tensor descriptors before access.

**Validation rules:**
- Range `[offset, offset+length)` must satisfy `0 <= offset` and `offset+length <= tensor.byte_size`
- Ranges must not exceed the tensor's declared byte size
- Ranges must not span across tensor boundaries
- Invalid ranges raise `ValueError` with descriptive message

**Range checks:**
```python
if offset < 0 or offset + length > view.byte_size:
    raise ValueError(
        f"range [{offset}, {offset + length}) outside tensor {name} bounds [0, {view.byte_size})"
    )
```

### Unmap Order

Memory mappings are released in reverse order of creation to ensure deterministic cleanup.

**Unmap sequence:**
1. Close all tensor mappings in reverse creation order
2. Close the file descriptor
3. Release all internal state

**Rationale:** Reverse order ensures that mappings created later (which may depend on earlier mappings) are released first.

### Concurrent-Read Rules

Multiple threads may read from the same tensor concurrently.

**Concurrency guarantees:**
- Read operations are thread-safe
- Multiple concurrent reads of the same tensor are allowed
- Concurrent reads of different tensors are allowed
- Write operations are not supported (read-only API)
- No synchronization is required for read operations

**Thread safety:**
- `VerifiedTensorPayloads.read_range()` is thread-safe
- `InklingRuntimeModel.read_tensor()` is thread-safe
- `InklingRuntimeModel.read_tensor_range()` is thread-safe
- Catalog and view access is thread-safe (immutable)

### Backing Artifact Changes

The runtime model object detects changes to the backing artifact and rejects operations.

**Detection mechanisms:**
- File size is verified at construction
- File identity (device, inode, size, mtime) is verified after hashing
- File SHA256 is verified at construction
- Any mismatch raises `ValueError` and closes the model

**Behavior on change:**
- If the file changes during construction, raise `ValueError` and close
- If the file changes during operation, raise `ValueError` on next access
- The model object becomes invalid after a detected change
- No partial reads are returned after a detected change

**Example:**
```python
# Construction verifies identity
model = InklingRuntimeModel.open(catalog, path, required_roles)

# If file changes, next read fails
try:
    data = model.read_tensor("tensor_name")
except ValueError as e:
    # File changed or model closed
    pass
```

## Implementation Notes

### File Descriptor Management

- File descriptor is opened in `VerifiedTensorPayloads.__init__()`
- File descriptor is closed in `VerifiedTensorPayloads.close()`
- File descriptor is not duplicated or shared
- File descriptor is closed exactly once

### Memory Mapping Strategy

- Memory mappings are created on-demand per tensor
- Mappings are cached to avoid repeated mmap calls
- Mappings are released when the model is closed
- Mapping size is bounded by tensor byte size

### Error Handling

- All validation errors raise `ValueError` with descriptive messages
- Errors are raised before any data is returned
- Errors are atomic (no partial state changes)
- Errors close the model if the backing artifact is invalid

## Acceptance Criteria

1. **Ownership is explicit:** Each fd/mapping/view has a single owner
2. **Range validity is enforced:** Invalid ranges are rejected before access
3. **Unmap order is deterministic:** Mappings are released in reverse creation order
4. **Concurrent reads are safe:** Multiple threads may read concurrently
5. **Artifact changes are detected:** File changes cause immediate rejection
6. **Tests cover all cases:** Range overflow, truncation, invalid type/layout, premature close, repeated map/unmap, integrity change detection

## Unresolved Assumptions

1. **Memory mapping implementation:** The exact mmap strategy (MAP_PRIVATE vs MAP_SHARED) is not specified
2. **Mapping cache size:** The maximum number of cached mappings is not bounded
3. **Eviction policy:** The policy for evicting cached mappings is not specified
4. **File change detection frequency:** The frequency of file change detection during operation is not specified

These assumptions are acceptable for the current scope and can be refined in future iterations.