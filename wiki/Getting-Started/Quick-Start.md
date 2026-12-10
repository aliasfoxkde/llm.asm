# Quick Start Guide

**Version:** 0.1.1  
**Last Updated:** 2026-12-10

---

## 🚀 Quick Start

Get up and running with llm.asm in 5 minutes.

---

## 1. Installation

### Download and Extract

```bash
# Download latest release
wget https://github.com/aliasfoxkde/llm.asm/releases/download/v0.1.1/llm.asm-v0.1.1-binaries.tar.gz

# Extract
tar -xzf llm.asm-v0.1.1-binaries.tar.gz

# Verify
sha256sum -c CHECKSUMS.txt
```

### Make Executable

```bash
chmod +x asm-llm
chmod +x test_math
```

---

## 2. Verify Installation

### Run Tests

```bash
./test_math
```

Expected output:
```
All tests passed!
```

### Check Version

```bash
./asm-llm --version
```

Expected output:
```
llm.asm version 0.1.1
```

---

## 3. Download a Model

### Option 1: Download from Hugging Face

```bash
# Download a small model for testing
wget https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf
```

### Option 2: Use Existing Model

```bash
# If you already have a model, specify its path
./asm-llm --model /path/to/your/model.gguf --prompt "Hello"
```

---

## 4. Run Your First Inference

### Basic Inference

```bash
./asm-llm --model tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --prompt "Hello, how are you?"
```

### Interactive Mode

```bash
./asm-llm --model tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --interactive
```

### With Configuration

```bash
# Create config file
cat > config.yaml << EOF
model:
  path: tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf
  
inference:
  threads: 4
  context_size: 2048
  temperature: 0.7
  top_p: 0.9
EOF

# Run with config
./asm-llm --config config.yaml --prompt "Hello, how are you?"
```

---

## 5. Advanced Usage

### Batch Processing

```bash
# Create prompts file
cat > prompts.txt << EOF
What is the capital of France?
Explain quantum computing in simple terms.
Write a haiku about spring.
EOF

# Run batch inference
./asm-llm --model model.gguf --batch prompts.txt --output results.txt
```

### Server Mode

```bash
# Start server
./asm-llm --model model.gguf --server --port 8080

# In another terminal, test with curl
curl http://localhost:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Hello, how are you?",
    "max_tokens": 100
  }'
```

---

## 6. Configuration

### Basic Configuration

```yaml
# config.yaml
model:
  path: model.gguf
  quantization: q4_k
  
inference:
  threads: 4
  context_size: 2048
  temperature: 0.7
  top_p: 0.9
  top_k: 40
  
server:
  host: 0.0.0.0
  port: 8080
  
logging:
  level: info
  file: llm-asm.log
```

### GPU Configuration

```yaml
# config-gpu.yaml
model:
  path: model.gguf
  quantization: q4_k
  
inference:
  device: cuda
  threads: 4
  context_size: 2048
  
gpu:
  device_id: 0
  memory_limit: 8GB
  
server:
  host: 0.0.0.0
  port: 8080
```

---

## 7. Troubleshooting

### Common Issues

#### Model Not Found

```bash
# Check model path
ls -lh model.gguf

# Use absolute path
./asm-llm --model /full/path/to/model.gguf --prompt "Hello"
```

#### Out of Memory

```bash
# Reduce context size
./asm-llm --model model.gguf --context-size 1024 --prompt "Hello"

# Use smaller quantization
./asm-llm --model model-q4.gguf --prompt "Hello"
```

#### Slow Performance

```bash
# Increase threads
./asm-llm --model model.gguf --threads 8 --prompt "Hello"

# Use GPU if available
./asm-llm --model model.gguf --device cuda --prompt "Hello"
```

### Getting Help

- [FAQ](../User-Guide/FAQ)
- [Troubleshooting Guide](../User-Guide/Troubleshooting)
- [Search Issues](https://github.com/aliasfoxkde/llm.asm/issues)
- [Start Discussion](https://github.com/aliasfoxkde/llm.asm/discussions)

---

## 8. Next Steps

### Learn More

- [User Guide](../User-Guide/)
- [Configuration Guide](../User-Guide/Configuration)
- [API Reference](../Developer-Guide/API-Reference)
- [Examples](../Developer-Guide/Examples)

### Contribute

- [Contributing Guide](../Developer-Guide/Contributing)
- [Development Setup](../Developer-Guide/Development-Setup)
- [Task Tracking](../Project-Management/Task-Tracking)

---

## Quick Reference

### Common Commands

```bash
# Show help
./asm-llm --help

# Show version
./asm-llm --version

# Run inference
./asm-llm --model model.gguf --prompt "Hello"

# Interactive mode
./asm-llm --model model.gguf --interactive

# Batch processing
./asm-llm --model model.gguf --batch prompts.txt --output results.txt

# Server mode
./asm-llm --model model.gguf --server --port 8080

# With config
./asm-llm --config config.yaml --prompt "Hello"
```

### Common Options

```bash
--model PATH          # Model file path
--prompt TEXT         # Input prompt
--interactive         # Interactive mode
--batch FILE          # Batch processing
--output FILE         # Output file
--server              # Server mode
--port PORT           # Server port
--config FILE         # Configuration file
--threads N           # Number of threads
--context-size N      # Context size
--temperature F       # Sampling temperature
--top-p F             # Top-p sampling
--device DEVICE       # Device (cpu, cuda)
```

---

**[⬆ Back to Top](#quick-start-guide)**
