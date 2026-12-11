# Architecture

**Version:** 0.1.1 | **Last Updated:** 2026-12-10

## Overview

llm.asm is a high-performance LLM inference engine written in x86-64 assembly language. It supports CPU and GPU inference with quantization, achieving near-native performance.

## System Architecture

```
┌─────────────────────────────────────────┐
│         Application Layer               │
│  (CLI, Server, Python API)              │
└─────────────────────────────────────────┘
                  ↓
┌─────────────────────────────────────────┐
│         Inference Engine                │
│  (Model Loader, Sampler, KV Cache)      │
└─────────────────────────────────────────┘
                  ↓
┌─────────────────────────────────────────┐
│         Compute Backend                 │
│  (CPU Assembly, GPU CUDA/PTX)           │
└─────────────────────────────────────────┘
                  ↓
┌─────────────────────────────────────────┐
│         Hardware Layer                  │
│  (CPU, GPU, Memory)                     │
└─────────────────────────────────────────┘
```

## Components

### 1. Model Loader

**Purpose:** Load and initialize models from ASMBIN format

**Responsibilities:**
- Parse ASMBIN binary format
- Load quantized weights
- Initialize model metadata
- Validate model integrity

**Key Files:**
- `01-qwen3-inference/model_loader.asm`
- `01-qwen3-inference/model_loader.h`

### 2. Inference Engine

**Purpose:** Execute model inference

**Responsibilities:**
- Tokenize input
- Run forward pass
- Sample output tokens
- Manage KV cache

**Key Files:**
- `01-qwen3-inference/inference.asm`
- `01-qwen3-inference/sampler.asm`
- `01-qwen3-inference/kv_cache.asm`

### 3. Compute Backend

**Purpose:** Execute compute kernels

**CPU Backend:**
- x86-64 assembly with AVX2
- Quantized matmul (Q8_0)
- SIMD optimizations

**GPU Backend:**
- CUDA/PTX kernels
- Tensor core acceleration
- Multi-GPU support

**Key Files:**
- `01-qwen3-inference/matmul_q8_0.asm`
- `01-qwen3-inference/gpu_kernels.cu`
- `01-qwen3-inference/ptx_kernels.ptx`

### 4. Server

**Purpose:** Provide HTTP API for inference

**Responsibilities:**
- Handle HTTP requests
- Manage request queue
- Stream responses
- Authentication

**Key Files:**
- `01-qwen3-inference/server.py`
- `01-qwen3-inference/server.asm`

### 5. Bare Metal OS

**Purpose:** Run inference on bare metal hardware

**Responsibilities:**
- UEFI boot
- Hardware initialization
- Memory management
- Inference execution

**Key Files:**
- `02-baremetal-os/boot.asm`
- `02-baremetal-os/kernel.asm`
- `02-baremetal-os/drivers.asm`

## Data Flow

### Inference Pipeline

```
Input Text
    ↓
Tokenizer
    ↓
Token IDs
    ↓
Embedding Lookup
    ↓
Transformer Layers (repeated)
    ├─ Attention
    ├─ Feed-Forward
    └─ Layer Norm
    ↓
Output Logits
    ↓
Sampler
    ↓
Token ID
    ↓
Detokenizer
    ↓
Output Text
```

### Memory Layout

```
┌─────────────────────────────────────────┐
│         Model Weights (Q8_0)            │
│  (Quantized, read-only)                 │
└─────────────────────────────────────────┘
┌─────────────────────────────────────────┐
│         KV Cache                        │
│  (Key/Value tensors, read-write)        │
└─────────────────────────────────────────┘
┌─────────────────────────────────────────┐
│         Activation Buffer               │
│  (Intermediate activations)             │
└─────────────────────────────────────────┘
┌─────────────────────────────────────────┐
│         Output Buffer                   │
│  (Generated tokens)                     │
└─────────────────────────────────────────┘
```

## Quantization

### Q8_0 Format

**Structure:**
- 8-bit quantized weights
- Per-block scales (32 elements per block)
- Zero-point offset

**Benefits:**
- 4x memory reduction vs FP32
- Faster matmul with SIMD
- Good quality retention

**Implementation:**
```asm
; Q8_0 matmul kernel
matmul_q8_0:
    ; Load quantized weights
    ; Dequantize on-the-fly
    ; Accumulate in FP32
    ; Quantize output
```

### FP32 Reference

**Purpose:** Ground truth for accuracy testing

**Use Cases:**
- Debugging quantization issues
- Accuracy validation
- Performance comparison

## Performance Optimizations

### CPU Optimizations

1. **AVX2 SIMD:** Vectorized operations
2. **Quantized Matmul:** Q8_0 with SIMD
3. **Memory Alignment:** Aligned loads/stores
4. **Cache Optimization:** Tiling and blocking
5. **Thread Parallelism:** Multi-threaded inference

### GPU Optimizations

1. **Tensor Cores:** FP16/INT8 acceleration
2. **Shared Memory:** Efficient data reuse
3. **Kernel Fusion:** Reduce memory traffic
4. **Async Operations:** Overlap compute and transfer
5. **Multi-GPU:** Tensor parallelism

## Memory Management

### KV Cache

**Purpose:** Cache key/value tensors for autoregressive generation

**Structure:**
- Per-layer, per-head cache
- Circular buffer for long sequences
- Quantization support (FP16, Q8_0, Q4_0)

**Management:**
- Allocate on model load
- Update during generation
- Evict old entries when full

### Expert Caching (MoE Models)

**Purpose:** Cache expert weights for Mixture-of-Experts models

**Structure:**
- LRU cache for expert weights
- Eviction policy (LRU, FIFO)
- Configurable cache size

**Management:**
- Load experts on demand
- Evict least recently used
- Prefetch likely experts

## Concurrency

### Threading Model

**CPU:**
- Multiple worker threads
- Thread pool for parallelism
- Synchronization with barriers

**GPU:**
- Single stream per GPU
- Async operations
- Multi-GPU coordination

### Synchronization

**Barriers:**
- Synchronize threads at layer boundaries
- Ensure data dependencies

**Locks:**
- Protect shared resources
- Minimize contention

## Error Handling

### Error Types

1. **Model Errors:** Invalid format, missing files
2. **Memory Errors:** Out of memory, allocation failures
3. **Compute Errors:** Invalid operations, numerical errors
4. **Hardware Errors:** GPU not available, driver issues

### Error Recovery

- Graceful degradation
- Fallback to CPU if GPU fails
- Clear error messages
- Logging for debugging

## Testing Strategy

### Unit Tests

- Individual component tests
- Mock dependencies
- Fast execution

### Integration Tests

- End-to-end inference
- Model loading and execution
- Server API tests

### Performance Tests

- Benchmark inference speed
- Measure memory usage
- Profile hot paths

### Accuracy Tests

- Compare against FP32 reference
- Measure KL divergence
- Validate quantization quality

## Deployment

### Binary Distribution

- Statically linked binaries
- Minimal dependencies
- Cross-platform support

### Source Distribution

- Build from source
- Platform-specific optimizations
- Custom configurations

### Container Distribution

- Docker images
- Kubernetes deployments
- Cloud-native

## Future Architecture

### Planned Enhancements

1. **Plugin System:** Extensible architecture
2. **Distributed Inference:** Multi-node support
3. **Model Parallelism:** Tensor and pipeline parallelism
4. **Speculative Decoding:** Draft model support
5. **Quantization Levels:** Q4_0, Q2_0 support

### Research Directions

1. **New Quantization:** Better quality/speed tradeoffs
2. **Hardware Acceleration:** NPU, TPU support
3. **Compiler Optimization:** Automatic kernel generation
4. **Distributed Systems:** Cluster inference

## References

- [Development Setup](Development-Setup.md)
- [API Reference](API-Reference.md)
- [Testing](Testing.md)
- [Contributing](Contributing.md)

---

**[← Back to Wiki Home](../Home.md)** | **[← Previous: Development Setup](Development-Setup.md)** | **[Next: API Reference →](API-Reference.md)**
