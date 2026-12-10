# Inference Guide

**Version:** 0.1.1 | **Last Updated:** 2026-12-10

## Overview

This guide covers advanced inference techniques in llm.asm, including batched inference, streaming, and performance optimization.

## Basic Inference

### Single Prompt

```bash
./build/asm-llm \
  --model models/qwen3-0.6b.asmbin \
  --tokenizer models/tokenizer.json \
  --prompt "Explain quantum computing in simple terms" \
  --max-tokens 200
```

### Interactive Mode

```bash
./build/asm-llm \
  --model models/qwen3-0.6b.asmbin \
  --tokenizer models/tokenizer.json \
  --interactive
```

## Batched Inference

### Multiple Prompts

```bash
./build/asm-llm \
  --model models/qwen3-0.6b.asmbin \
  --tokenizer models/tokenizer.json \
  --batch-file prompts.txt \
  --output-dir results/
```

### Batch Configuration

```bash
# prompts.txt
What is machine learning?
Explain photosynthesis.
Write a haiku about spring.
```

```bash
./build/asm-llm \
  --model models/qwen3-0.6b.asmbin \
  --batch-file prompts.txt \
  --batch-size 4 \
  --max-tokens 100
```

## Streaming Inference

### Server Streaming

```bash
# Start server with streaming
./build/asm-llm-server \
  --model models/qwen3-0.6b.asmbin \
  --tokenizer models/tokenizer.json \
  --port 8080 \
  --stream
```

### Client Streaming

```python
import requests
import json

response = requests.post(
    'http://localhost:8080/v1/chat/completions',
    json={
        'model': 'qwen3',
        'messages': [{'role': 'user', 'content': 'Hello!'}],
        'stream': True
    },
    stream=True
)

for line in response.iter_lines():
    if line:
        data = json.loads(line.decode('utf-8').replace('data: ', ''))
        if 'choices' in data:
            token = data['choices'][0]['delta'].get('content', '')
            print(token, end='', flush=True)
```

## Performance Optimization

### GPU Acceleration

```bash
# Enable GPU
CUDA_VISIBLE_DEVICES=0 ./build/asm-llm \
  --model models/qwen3-0.6b.asmbin \
  --use-flash-attention \
  --kv-cache-type q8_0
```

### CPU Optimization

```bash
# Thread tuning
./build/asm-llm \
  --model models/qwen3-0.6b.asmbin \
  --threads 8 \
  --batch-size 4
```

### Memory Optimization

```bash
# Reduce memory usage
./build/asm-llm \
  --model models/qwen3-0.6b.asmbin \
  --context-length 1024 \
  --kv-cache-type q8_0 \
  --kv-cache-size 2048
```

## Advanced Techniques

### Speculative Decoding

```bash
# Enable speculative decoding
./build/asm-llm \
  --model models/qwen3-0.6b.asmbin \
  --draft-model models/draft-model.asmbin \
  --speculative-decoding \
  --speculation-length 4
```

### Prompt Caching

```bash
# Enable prompt caching
./build/asm-llm \
  --model models/qwen3-0.6b.asmbin \
  --enable-prompt-cache \
  --cache-size 100
```

### Multi-GPU Inference

```bash
# Use multiple GPUs
CUDA_VISIBLE_DEVICES=0,1 ./build/asm-llm \
  --model models/qwen3-8b.asmbin \
  --gpu-devices 0,1 \
  --tensor-parallel
```

## Sampling Strategies

### Temperature Sampling

```bash
# Lower temperature = more deterministic
--temperature 0.3

# Higher temperature = more creative
--temperature 1.2
```

### Top-p (Nucleus) Sampling

```bash
# Top-p = 0.9 (consider top 90% probability mass)
--top-p 0.9

# Top-p = 0.95 (more diverse)
--top-p 0.95
```

### Top-k Sampling

```bash
# Top-k = 40 (consider top 40 tokens)
--top-k 40

# Top-k = 10 (more focused)
--top-k 10
```

### Combined Sampling

```bash
./build/asm-llm \
  --model models/qwen3-0.6b.asmbin \
  --temperature 0.7 \
  --top-p 0.9 \
  --top-k 40 \
  --max-tokens 512
```

## Benchmarking

### Performance Testing

```bash
# Run benchmark
python3 scripts/benchmark.py \
  --model models/qwen3-0.6b.asmbin \
  --iterations 100 \
  --prompt-length 128 \
  --output-length 256
```

### Profiling

```bash
# Profile inference
python3 scripts/profile_inference.py \
  --model models/qwen3-0.6b.asmbin \
  --prompt "Explain quantum computing"
```

## Troubleshooting

### Slow Inference

**Problem:** Inference is slow
```bash
# Check GPU usage
nvidia-smi

# Enable GPU acceleration
CUDA_VISIBLE_DEVICES=0 ./build/asm-llm ...

# Reduce context length
--context-length 1024

# Use smaller model
--model models/qwen3-0.6b.asmbin
```

### Out of Memory

**Problem:** CUDA out of memory
```bash
# Reduce batch size
--batch-size 1

# Reduce context length
--context-length 1024

# Enable KV cache quantization
--kv-cache-type q8_0

# Use smaller model
--model models/qwen3-0.6b.asmbin
```

### Poor Quality

**Problem:** Generated text is poor quality
```bash
# Increase temperature
--temperature 1.0

# Use top-p sampling
--top-p 0.95

# Check model quantization
python3 scripts/check_quantization.py models/qwen3-0.6b.asmbin

# Use FP32 reference model
--model models/qwen3-0.6b-fp32.asmbin
```

## Next Steps

- [Configuration Guide](Configuration.md) - Detailed configuration options
- [Model Management](Model-Management.md) - Working with models
- [Troubleshooting](Troubleshooting.md) - Common issues and solutions

---

**[← Back to Wiki Home](../Home.md)** | **[← Previous: Model Management](Model-Management.md)** | **[Next: Troubleshooting →](Troubleshooting.md)**
