# Configuration

**Version:** 0.1.1 | **Last Updated:** 2026-12-10

## Configuration Methods

llm.asm supports multiple configuration methods:

1. **Command-line arguments** (highest priority)
2. **Environment variables**
3. **Configuration files** (JSON/YAML)
4. **Default values** (lowest priority)

## Command-Line Arguments

### Model Configuration

```bash
--model PATH              # Path to model file (.asmbin)
--tokenizer PATH          # Path to tokenizer file (.json)
--context-length N        # Maximum context length (default: 2048)
```

### Sampling Configuration

```bash
--temperature F           # Sampling temperature (0.0-2.0, default: 0.7)
--top-p F                 # Top-p nucleus sampling (0.0-1.0, default: 0.9)
--top-k N                 # Top-k sampling (default: 40)
--max-tokens N            # Maximum tokens to generate (default: 512)
--seed N                  # Random seed for reproducibility
```

### Performance Configuration

```bash
--threads N               # Number of CPU threads (default: auto-detect)
--batch-size N            # Batch size for server mode (default: 1)
--no-lock                 # Disable GPU lock (advanced users only)
```

### Server Configuration

```bash
--port N                  # Server port (default: 8080)
--host ADDRESS            # Server host (default: 0.0.0.0)
--api-key KEY             # API key for authentication
```

## Environment Variables

```bash
# Model paths
export LLMASM_MODEL=models/qwen3-0.6b.asmbin
export LLMASM_TOKENIZER=models/tokenizer.json

# Performance
export LLMASM_THREADS=8
export LLMASM_BATCH_SIZE=4

# Server
export LLMASM_PORT=8080
export LLMASM_HOST=0.0.0.0
export LLMASM_API_KEY=your-secret-key
```

## Configuration Files

### JSON Configuration

```json
{
  "model": "models/qwen3-0.6b.asmbin",
  "tokenizer": "models/tokenizer.json",
  "context_length": 2048,
  "temperature": 0.7,
  "top_p": 0.9,
  "top_k": 40,
  "max_tokens": 512,
  "threads": 8,
  "batch_size": 4,
  "port": 8080,
  "host": "0.0.0.0"
}
```

### Using Configuration File

```bash
./build/asm-llm --config config.json
```

## GPU Configuration

### CUDA Settings

```bash
# CUDA device selection
export CUDA_VISIBLE_DEVICES=0

# CUDA library path
export CUDA_LIBDIR=/usr/local/cuda/lib64

# GPU memory fraction (0.0-1.0)
export LLMASM_GPU_MEMORY_FRACTION=0.8
```

### Multi-GPU Setup

```bash
# Use multiple GPUs
export CUDA_VISIBLE_DEVICES=0,1

# GPU device mapping
export LLMASM_GPU_DEVICES=0,1
```

## Memory Management

### KV Cache Configuration

```bash
# KV cache quantization (fp16, q8_0, q4_0)
--kv-cache-type q8_0

# KV cache size (tokens)
--kv-cache-size 4096
```

### Expert Residency (MoE Models)

```bash
# Expert cache size
--expert-cache-size 8

# Expert eviction policy (lru, fifo)
--expert-eviction-policy lru
```

## Advanced Configuration

### Quantization

```bash
# Force specific quantization (overrides model default)
--quantization q8_0

# Disable fast quantization (use reference implementation)
--no-fast-q8
```

### Attention Implementation

```bash
# Attention backend (auto, cpu, gpu, flash)
--attention-backend auto

# Flash attention (requires GPU)
--use-flash-attention
```

### Speculative Decoding

```bash
# Enable speculative decoding
--speculative-decoding

# Draft model for speculation
--draft-model models/draft-model.asmbin

# Speculation length
--speculation-length 4
```

## Configuration Examples

### CPU-Only Setup

```bash
./build/asm-llm \
  --model models/qwen3-0.6b.asmbin \
  --tokenizer models/tokenizer.json \
  --threads 8 \
  --context-length 2048 \
  --temperature 0.7
```

### GPU Setup

```bash
CUDA_VISIBLE_DEVICES=0 ./build/asm-llm \
  --model models/qwen3-0.6b.asmbin \
  --tokenizer models/tokenizer.json \
  --context-length 4096 \
  --use-flash-attention \
  --kv-cache-type q8_0
```

### Server Setup

```bash
./build/asm-llm-server \
  --model models/qwen3-0.6b.asmbin \
  --tokenizer models/tokenizer.json \
  --port 8080 \
  --host 0.0.0.0 \
  --batch-size 4 \
  --api-key your-secret-key
```

## Next Steps

- [Model Management](Model-Management.md) - Working with models
- [Inference Guide](Inference.md) - Advanced inference techniques
- [Troubleshooting](Troubleshooting.md) - Common issues and solutions

---

**[← Back to Wiki Home](../Home.md)** | **[← Previous: Basic Usage](Basic-Usage.md)** | **[Next: Model Management →](Model-Management.md)**
