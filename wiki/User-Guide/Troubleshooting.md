# Troubleshooting

**Version:** 0.1.1 | **Last Updated:** 2026-12-10

## Common Issues

### Installation Issues

#### Problem: Build Fails

**Symptoms:**
```bash
make: nasm: Command not found
```

**Solution:**
```bash
# Install NASM
sudo apt-get install nasm  # Debian/Ubuntu
sudo dnf install nasm      # Fedora/RHEL

# Verify installation
nasm --version
```

#### Problem: Missing Dependencies

**Symptoms:**
```bash
fatal error: cuda.h: No such file or directory
```

**Solution:**
```bash
# Install CUDA toolkit
# See: https://developer.nvidia.com/cuda-downloads

# Or build CPU-only
make inference NO_CUDA=1
```

### Runtime Issues

#### Problem: Model Won't Load

**Symptoms:**
```bash
Error: Failed to load model models/qwen3-0.6b.asmbin
```

**Solution:**
```bash
# Check model file exists
ls -lh models/qwen3-0.6b.asmbin

# Validate model
python3 scripts/validate_model.py models/qwen3-0.6b.asmbin

# Check file permissions
chmod +x models/qwen3-0.6b.asmbin

# Re-convert model
python3 scripts/convert_model.py --input models/qwen3-0.6b --output models/qwen3-0.6b.asmbin
```

#### Problem: Out of Memory

**Symptoms:**
```bash
CUDA out of memory. Tried to allocate 2.00 GiB
```

**Solution:**
```bash
# Reduce context length
--context-length 1024

# Reduce batch size
--batch-size 1

# Enable KV cache quantization
--kv-cache-type q8_0

# Use smaller model
--model models/qwen3-0.6b.asmbin

# Check GPU memory
nvidia-smi
```

#### Problem: Slow Inference

**Symptoms:**
Inference takes too long

**Solution:**
```bash
# Check CPU threads
--threads 8

# Enable GPU acceleration
CUDA_VISIBLE_DEVICES=0 ./build/asm-llm ...

# Use flash attention
--use-flash-attention

# Reduce context length
--context-length 1024

# Profile to find bottleneck
python3 scripts/profile_inference.py --model models/qwen3-0.6b.asmbin
```

### GPU Issues

#### Problem: GPU Not Detected

**Symptoms:**
```bash
Error: No CUDA device found
```

**Solution:**
```bash
# Check GPU
nvidia-smi

# Check CUDA installation
nvcc --version

# Set CUDA library path
export CUDA_LIBDIR=/usr/local/cuda/lib64

# Check device visibility
echo $CUDA_VISIBLE_DEVICES
```

#### Problem: CUDA Errors

**Symptoms:**
```bash
CUDA error: invalid device function
```

**Solution:**
```bash
# Check GPU compute capability
nvidia-smi --query-gpu=compute_cap --format=csv

# Rebuild for your GPU
make clean
make gpu CUDA_ARCH=sm_70  # Adjust for your GPU

# Check driver version
nvidia-smi
```

### Server Issues

#### Problem: Server Won't Start

**Symptoms:**
```bash
Error: Address already in use
```

**Solution:**
```bash
# Check if port is in use
lsof -i :8080

# Kill process
kill -9 <PID>

# Use different port
--port 8081
```

#### Problem: Connection Refused

**Symptoms:**
```bash
curl: (7) Failed to connect to localhost port 8080
```

**Solution:**
```bash
# Check server is running
ps aux | grep asm-llm-server

# Check server logs
# Look for error messages

# Check firewall
sudo ufw status

# Check host binding
--host 0.0.0.0  # Allow external connections
```

### Quality Issues

#### Problem: Poor Generation Quality

**Symptoms:**
Generated text is incoherent or repetitive

**Solution:**
```bash
# Adjust sampling parameters
--temperature 0.7
--top-p 0.9
--top-k 40

# Check model quantization
python3 scripts/check_quantization.py models/qwen3-0.6b.asmbin

# Use FP32 reference model
--model models/qwen3-0.6b-fp32.asmbin

# Check context length
--context-length 2048
```

#### Problem: Repetitive Output

**Symptoms:**
Model repeats the same text

**Solution:**
```bash
# Increase temperature
--temperature 1.0

# Use top-p sampling
--top-p 0.95

# Add repetition penalty
--repetition-penalty 1.2

# Check model quality
python3 scripts/test_model.py --model models/qwen3-0.6b.asmbin
```

## Debugging

### Enable Debug Logging

```bash
# Set log level
export LLMASM_LOG_LEVEL=debug

# Run with debug output
./build/asm-llm --model models/qwen3-0.6b.asmbin --log-level debug
```

### Check Model Integrity

```bash
# Validate model
python3 scripts/validate_model.py models/qwen3-0.6b.asmbin

# Check quantization
python3 scripts/check_quantization.py models/qwen3-0.6b.asmbin

# Test model
python3 scripts/test_model.py --model models/qwen3-0.6b.asmbin
```

### Profile Performance

```bash
# Profile inference
python3 scripts/profile_inference.py \
  --model models/qwen3-0.6b.asmbin \
  --prompt "Explain quantum computing"

# Profile with GPU
python3 scripts/profile_inference.py \
  --model models/qwen3-0.6b.asmbin \
  --use-gpu
```

## Getting Help

### Documentation

- [Installation Guide](../Getting-Started/Installation.md)
- [Quick Start Guide](../Getting-Started/Quick-Start.md)
- [Configuration Guide](Configuration.md)
- [Model Management](Model-Management.md)
- [Inference Guide](Inference.md)

### Community

- [GitHub Issues](https://github.com/aliasfoxkde/llm.asm/issues)
- [GitHub Discussions](https://github.com/aliasfoxkde/llm.asm/discussions)
- [Discord](https://discord.gg/llm-asm) (if available)

### Reporting Bugs

When reporting bugs, include:

1. **System information:**
   ```bash
   uname -a
   nvidia-smi  # if using GPU
   python3 --version
   ```

2. **Build information:**
   ```bash
   make --version
   nasm --version
   ```

3. **Error messages:**
   - Full error output
   - Command used
   - Model and configuration

4. **Steps to reproduce:**
   - Exact commands used
   - Input data
   - Expected vs actual behavior

## Next Steps

- [Basic Usage](Basic-Usage.md) - Getting started
- [Configuration Guide](Configuration.md) - Detailed configuration
- [Model Management](Model-Management.md) - Working with models
- [Inference Guide](Inference.md) - Advanced inference techniques

---

**[← Back to Wiki Home](../Home.md)** | **[← Previous: Inference Guide](Inference.md)**
