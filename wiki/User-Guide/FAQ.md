# FAQ

**Version:** 0.1.1 | **Last Updated:** 2026-12-10

## General Questions

### What is llm.asm?

llm.asm is a high-performance LLM inference engine written in x86-64 assembly language. It supports CPU and GPU inference with quantization, achieving near-native performance.

### What models does it support?

llm.asm supports:
- **Qwen3** (0.6B, 1.7B, 4B, 8B)
- **Llama** (7B, 13B, 30B, 70B)
- **Mistral** (7B, 8x7B)
- Custom architectures via model loader

### What platforms are supported?

- **Linux** (x86-64)
- **Windows** (via WSL2)
- **macOS** (via Docker/VM, limited)
- **Bare metal** (UEFI bootable)

### Is it production-ready?

llm.asm is in active development (v0.1.x). It's suitable for:
- Research and experimentation
- Performance-critical applications
- Educational purposes
- Production use with appropriate testing

## Performance Questions

### How fast is it?

Performance varies by hardware and model:
- **CPU (i5-13600K):** ~50-100 tokens/second (Qwen3-0.6B)
- **GPU (RTX 5060 Ti):** ~200-400 tokens/second (Qwen3-0.6B)
- **Bare metal:** ~30-60 tokens/second (Qwen3-0.6B)

### What quantization levels are supported?

- **FP32:** Full precision (reference, slowest)
- **Q8_0:** 8-bit quantization (good quality/speed tradeoff)
- **Q4_0:** 4-bit quantization (fastest, lower quality)

### Can I use multiple GPUs?

Yes, llm.asm supports multi-GPU inference:
```bash
CUDA_VISIBLE_DEVICES=0,1 ./build/asm-llm --model models/qwen3-8b.asmbin
```

## Usage Questions

### How do I convert models from HuggingFace?

```bash
# Download model
huggingface-cli download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b

# Convert to ASMBIN
python3 scripts/convert_model.py \
  --input models/qwen3-0.6b \
  --output models/qwen3-0.6b.asmbin \
  --quantization q8_0
```

### How do I run the server?

```bash
./build/asm-llm-server \
  --model models/qwen3-0.6b.asmbin \
  --tokenizer models/tokenizer.json \
  --port 8080
```

### How do I use the API?

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 100
  }'
```

## Technical Questions

### What is the ASMBIN format?

ASMBIN is a custom binary format for quantized models:
- Quantized weights (Q8_0, FP32)
- Model metadata (architecture, hyperparameters)
- Optional tokenizer data

### Does it support streaming?

Yes, llm.asm supports streaming inference:
```bash
./build/asm-llm-server --stream
```

### Can I use it with Python?

Yes, there's a Python API:
```python
from llm_asm import Model, Config

config = Config(model_path="models/qwen3-0.6b.asmbin")
model = Model(config)
response = model.generate("Hello, how are you?")
```

### Does it support speculative decoding?

Yes, speculative decoding is supported:
```bash
./build/asm-llm \
  --model models/qwen3-0.6b.asmbin \
  --draft-model models/draft-model.asmbin \
  --speculative-decoding
```

## Development Questions

### How do I build from source?

```bash
# Install dependencies
sudo apt-get install nasm build-essential

# Build
make all

# Run tests
make test-math
```

### How do I contribute?

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

See [CONTRIBUTING.md](https://github.com/aliasfoxkde/llm.asm/blob/stable/CONTRIBUTING.md) for details.

### What's the roadmap?

See [ROADMAP.md](https://github.com/aliasfoxkde/llm.asm/blob/stable/ROADMAP.md) for the development roadmap.

## Troubleshooting Questions

### Where do I get help?

- [GitHub Issues](https://github.com/aliasfoxkde/llm.asm/issues)
- [GitHub Discussions](https://github.com/aliasfoxkde/llm.asm/discussions)
- [Documentation](../Home.md)

### How do I report a bug?

1. Check existing issues
2. Create a new issue with:
   - System information
   - Build information
   - Error messages
   - Steps to reproduce

### Where are the logs?

Logs are printed to stdout/stderr. For debug logging:
```bash
export LLMASM_LOG_LEVEL=debug
./build/asm-llm --model models/qwen3-0.6b.asmbin
```

## License Questions

### What license is llm.asm under?

llm.asm is licensed under the MIT License. See [LICENSE](https://github.com/aliasfoxkde/llm.asm/blob/stable/LICENSE) for details.

### Can I use it commercially?

Yes, the MIT License permits commercial use.

### Can I modify and redistribute?

Yes, the MIT License permits modification and redistribution.

## Still Have Questions?

- Check the [documentation](../Home.md)
- Search [existing issues](https://github.com/aliasfoxkde/llm.asm/issues)
- Start a [discussion](https://github.com/aliasfoxkde/llm.asm/discussions)

---

**[← Back to Wiki Home](../Home.md)** | **[← Previous: Troubleshooting](Troubleshooting.md)**
