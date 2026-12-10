# Basic Usage

**Version:** 0.1.1 | **Last Updated:** 2026-12-10

## Running Inference

### Command Line

```bash
# Basic inference
./build/asm-llm --model models/qwen3-0.6b.asmbin --tokenizer models/tokenizer.json

# Interactive mode
./build/asm-llm --model models/qwen3-0.6b.asmbin --tokenizer models/tokenizer.json --interactive

# Single prompt
./build/asm-llm --model models/qwen3-0.6b.asmbin --tokenizer models/tokenizer.json --prompt "Hello, how are you?"
```

### Server Mode

```bash
# Start server
./build/asm-llm-server --model models/qwen3-0.6b.asmbin --tokenizer models/tokenizer.json --port 8080

# Test with curl
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 100
  }'
```

## Model Management

### Loading Models

Models are stored in `.asmbin` format (quantized weights + metadata).

```bash
# List available models
ls models/*.asmbin

# Load specific model
./build/asm-llm --model models/qwen3-0.6b.asmbin
```

### Quantization

llm.asm supports Q8_0 quantization for efficient inference:

- **Q8_0**: 8-bit quantization, good quality/speed tradeoff
- **FP32**: Full precision reference (slower, higher quality)

## Configuration

### Sampling Parameters

```bash
# Temperature (0.0-2.0, lower = more deterministic)
--temperature 0.7

# Top-p (nucleus sampling, 0.0-1.0)
--top-p 0.9

# Top-k (limit to k highest probability tokens)
--top-k 40

# Max tokens to generate
--max-tokens 512
```

### Performance Tuning

```bash
# Number of threads (CPU inference)
--threads 8

# Batch size (for server mode)
--batch-size 4

# Context length
--context-length 2048
```

## Next Steps

- [Configuration Guide](Configuration.md) - Detailed configuration options
- [Model Management](Model-Management.md) - Working with models
- [Inference Guide](Inference.md) - Advanced inference techniques
- [Troubleshooting](Troubleshooting.md) - Common issues and solutions

---

**[← Back to Wiki Home](../Home.md)** | **[Next: Configuration →](Configuration.md)**
