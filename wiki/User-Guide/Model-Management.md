# Model Management

**Version:** 0.1.1 | **Last Updated:** 2026-12-10

## Model Formats

### ASMBIN Format

llm.asm uses `.asmbin` format for quantized models:

- **Quantized weights** (Q8_0, FP32)
- **Model metadata** (architecture, hyperparameters)
- **Tokenizer data** (optional, can be separate)

### Supported Architectures

- **Qwen3** (0.6B, 1.7B, 4B, 8B)
- **Llama** (7B, 13B, 30B, 70B)
- **Mistral** (7B, 8x7B)
- **Custom architectures** (via model loader)

## Converting Models

### From HuggingFace

```bash
# Download model
huggingface-cli download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b

# Convert to ASMBIN
python3 scripts/convert_model.py \
  --input models/qwen3-0.6b \
  --output models/qwen3-0.6b.asmbin \
  --quantization q8_0
```

### From GGUF

```bash
# Convert GGUF to ASMBIN
python3 scripts/convert_gguf.py \
  --input models/llama-7b-q4_k_m.gguf \
  --output models/llama-7b.asmbin \
  --quantization q8_0
```

## Model Files

### Directory Structure

```
models/
├── qwen3-0.6b.asmbin      # Quantized model
├── qwen3-1.7b.asmbin
├── qwen3-4b.asmbin
├── qwen3-8b.asmbin
├── tokenizer.json          # Tokenizer (shared)
└── config.json             # Model configuration
```

### Model Metadata

```json
{
  "architecture": "qwen3",
  "parameters": "0.6B",
  "quantization": "q8_0",
  "context_length": 2048,
  "vocab_size": 151936,
  "hidden_size": 1024,
  "num_layers": 28,
  "num_heads": 16
}
```

## Loading Models

### Command Line

```bash
# Load model
./build/asm-llm --model models/qwen3-0.6b.asmbin

# Load with tokenizer
./build/asm-llm \
  --model models/qwen3-0.6b.asmbin \
  --tokenizer models/tokenizer.json

# Load with custom config
./build/asm-llm \
  --model models/qwen3-0.6b.asmbin \
  --config models/config.json
```

### Python API

```python
from llm_asm import Model, Config

# Load model
config = Config(
    model_path="models/qwen3-0.6b.asmbin",
    tokenizer_path="models/tokenizer.json",
    context_length=2048
)

model = Model(config)

# Generate text
response = model.generate(
    prompt="Hello, how are you?",
    max_tokens=100,
    temperature=0.7
)

print(response.text)
```

## Model Validation

### Check Model Integrity

```bash
# Validate model file
python3 scripts/validate_model.py models/qwen3-0.6b.asmbin

# Check quantization
python3 scripts/check_quantization.py models/qwen3-0.6b.asmbin
```

### Test Model

```bash
# Run model tests
python3 scripts/test_model.py \
  --model models/qwen3-0.6b.asmbin \
  --tokenizer models/tokenizer.json
```

## Model Optimization

### Quantization Levels

| Level | Size | Quality | Speed | Use Case |
|-------|------|---------|-------|----------|
| FP32 | 4x | Best | Slowest | Reference, debugging |
| Q8_0 | 1x | Good | Fast | Production |
| Q4_0 | 0.5x | Fair | Fastest | Resource-constrained |

### Quantization Conversion

```bash
# Convert FP32 to Q8_0
python3 scripts/quantize_model.py \
  --input models/qwen3-0.6b-fp32.asmbin \
  --output models/qwen3-0.6b-q8_0.asmbin \
  --quantization q8_0

# Convert Q8_0 to Q4_0
python3 scripts/quantize_model.py \
  --input models/qwen3-0.6b-q8_0.asmbin \
  --output models/qwen3-0.6b-q4_0.asmbin \
  --quantization q4_0
```

## Model Caching

### Expert Caching (MoE Models)

```bash
# Enable expert caching
--expert-cache-size 8

# Expert eviction policy
--expert-eviction-policy lru
```

### KV Cache

```bash
# KV cache quantization
--kv-cache-type q8_0

# KV cache size
--kv-cache-size 4096
```

## Troubleshooting

### Model Loading Issues

**Problem:** Model fails to load
```bash
# Check model file
file models/qwen3-0.6b.asmbin

# Validate model
python3 scripts/validate_model.py models/qwen3-0.6b.asmbin

# Check dependencies
ldd build/asm-llm
```

**Problem:** Out of memory
```bash
# Reduce context length
--context-length 1024

# Use smaller model
--model models/qwen3-0.6b.asmbin

# Enable KV cache quantization
--kv-cache-type q8_0
```

### Performance Issues

**Problem:** Slow inference
```bash
# Check CPU threads
--threads 8

# Enable GPU acceleration
CUDA_VISIBLE_DEVICES=0 ./build/asm-llm ...

# Use flash attention
--use-flash-attention
```

## Next Steps

- [Configuration Guide](Configuration.md) - Detailed configuration options
- [Inference Guide](Inference.md) - Advanced inference techniques
- [Troubleshooting](Troubleshooting.md) - Common issues and solutions

---

**[← Back to Wiki Home](../Home.md)** | **[← Previous: Configuration](Configuration.md)** | **[Next: Inference Guide →](Inference.md)**
