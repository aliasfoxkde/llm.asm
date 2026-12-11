# Troubleshooting Guide

This guide helps diagnose and resolve common issues with llm.asm.

## Installation Issues

### Build Fails

**Symptom:** `make` or `make gpu` fails with errors

**Diagnosis:**
```bash
# Check build dependencies
make check-deps

# Check CUDA installation
nvcc --version
nvidia-smi

# Check NASM installation
nasm --version
```

**Solutions:**
1. Install missing dependencies:
   ```bash
   # Fedora/RHEL
   sudo dnf install nasm cuda-toolkit python3-devel
   
   # Ubuntu/Debian
   sudo apt install nasm cuda-toolkit python3-dev
   ```

2. Clean and rebuild:
   ```bash
   make clean
   make
   ```

3. Check build logs for specific errors

### CUDA Not Found

**Symptom:** `make gpu` fails with "CUDA not found"

**Diagnosis:**
```bash
# Check CUDA installation
ls /usr/local/cuda*
nvcc --version

# Check CUDA path
echo $CUDA_HOME
echo $PATH
```

**Solutions:**
1. Set CUDA_HOME:
   ```bash
   export CUDA_HOME=/usr/local/cuda
   export PATH=$CUDA_HOME/bin:$PATH
   ```

2. Install CUDA toolkit:
   ```bash
   # Follow NVIDIA CUDA installation guide
   ```

3. Build CPU-only:
   ```bash
   make  # Instead of make gpu
   ```

## Runtime Issues

### Model Not Found

**Symptom:** "Model not found" or "Failed to load model"

**Diagnosis:**
```bash
# Check model directory
ls -la models/

# Check model files
ls -la models/qwen3-1.7b-q4_k_m/
```

**Solutions:**
1. Download model:
   ```bash
   # Use provided script
   python3 scripts/download_model.py qwen3-1.7b
   
   # Or manually download from Hugging Face
   ```

2. Check model path in configuration:
   ```bash
   # Edit config file
   vim config.yaml
   ```

3. Verify model files are not corrupted:
   ```bash
   # Check file sizes
   ls -lh models/qwen3-1.7b-q4_k_m/
   ```

### Out of Memory

**Symptom:** "CUDA out of memory" or "OOM" error

**Diagnosis:**
```bash
# Check GPU memory
nvidia-smi

# Check system memory
free -h
```

**Solutions:**
1. Use smaller quantization:
   ```bash
   # Use Q2_K instead of Q4_K_M
   ```

2. Reduce context length:
   ```bash
   # Edit config file
   max_context_length: 2048  # Reduce from 4096
   ```

3. Reduce batch size:
   ```bash
   # Edit config file
   batch_size: 1  # Reduce from 4
   ```

4. Use CPU backend:
   ```bash
   # Edit config file
   backend: cpu
   ```

### Slow Inference

**Symptom:** Inference is slower than expected

**Diagnosis:**
```bash
# Check if GPU is being used
nvidia-smi  # Should show llm.asm process

# Check CPU usage
top -p $(pgrep llm-server)

# Run benchmark
make bench-gpu
```

**Solutions:**
1. Enable GPU backend:
   ```bash
   # Edit config file
   backend: gpu
   ```

2. Check GPU drivers:
   ```bash
   nvidia-smi
   # Should show GPU model and driver version
   ```

3. Reduce batch size if latency is priority:
   ```bash
   # Edit config file
   batch_size: 1
   ```

4. Use optimized kernels:
   ```bash
   # Enable T2 kernels
   make gpu-t2
   ```

### Server Won't Start

**Symptom:** Server fails to start or crashes immediately

**Diagnosis:**
```bash
# Check server logs
tail -f logs/server.log

# Check port availability
netstat -tlnp | grep 8080

# Check configuration
python3 scripts/validate_config.py
```

**Solutions:**
1. Check port availability:
   ```bash
   # Kill existing process
   pkill llm-server
   
   # Or use different port
   # Edit config file
   port: 8081
   ```

2. Check configuration:
   ```bash
   # Validate configuration
   python3 scripts/validate_config.py config.yaml
   ```

3. Check logs for errors:
   ```bash
   # View recent logs
   tail -100 logs/server.log
   ```

## API Issues

### Connection Refused

**Symptom:** "Connection refused" when calling API

**Diagnosis:**
```bash
# Check if server is running
ps aux | grep llm-server

# Check if port is open
netstat -tlnp | grep 8080

# Test with curl
curl http://localhost:8080/v1/models
```

**Solutions:**
1. Start server:
   ```bash
   # Start server
   ./build/llm-server --config config.yaml
   ```

2. Check firewall:
   ```bash
   # Check firewall rules
   sudo firewall-cmd --list-all
   
   # Allow port if needed
   sudo firewall-cmd --add-port=8080/tcp --permanent
   sudo firewall-cmd --reload
   ```

3. Check server logs:
   ```bash
   tail -f logs/server.log
   ```

### Invalid Response

**Symptom:** API returns unexpected or malformed response

**Diagnosis:**
```bash
# Test with curl
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen3-1.7b", "messages": [{"role": "user", "content": "Hello"}]}'

# Check server logs
tail -f logs/server.log
```

**Solutions:**
1. Check request format:
   ```bash
   # Validate JSON
   echo '{"model": "qwen3-1.7b", "messages": [...]}' | python3 -m json.tool
   ```

2. Check model name:
   ```bash
   # List available models
   curl http://localhost:8080/v1/models
   ```

3. Check server logs for errors:
   ```bash
   tail -100 logs/server.log
   ```

## Performance Issues

### High Latency

**Symptom:** First token latency is high

**Diagnosis:**
```bash
# Check prefill speed
make bench-gpu

# Check if model is loaded
curl http://localhost:8080/v1/models
```

**Solutions:**
1. Use GPU backend:
   ```bash
   # Edit config file
   backend: gpu
   ```

2. Reduce prompt length:
   ```bash
   # Shorter prompts = faster prefill
   ```

3. Use prefix caching:
   ```bash
   # Enable prefix caching in config
   enable_prefix_caching: true
   ```

### Low Throughput

**Symptom:** Throughput is lower than expected

**Diagnosis:**
```bash
# Check batch size
grep batch_size config.yaml

# Check GPU utilization
nvidia-smi dmon
```

**Solutions:**
1. Increase batch size:
   ```bash
   # Edit config file
   batch_size: 8  # Increase from 1
   ```

2. Enable continuous batching:
   ```bash
   # Enable in config
   enable_continuous_batching: true
   ```

3. Check GPU utilization:
   ```bash
   # Should be high during inference
   nvidia-smi dmon
   ```

## Debug Mode

### Enable Debug Logging

```bash
# Edit config file
log_level: debug

# Or run with debug flag
./build/llm-server --config config.yaml --log-level debug
```

### Enable Profiling

```bash
# Run with profiling
./build/llm-server --config config.yaml --profile

# View profiling results
# Results saved to profiling/ directory
```

## Getting Help

### Check Logs

```bash
# Server logs
tail -f logs/server.log

# Error logs
tail -f logs/error.log

# Access logs
tail -f logs/access.log
```

### Run Diagnostics

```bash
# Run diagnostic script
python3 scripts/diagnose.py

# Check system info
python3 scripts/system_info.py
```

### Report Issues

If you can't resolve an issue:

1. Check existing issues: https://github.com/aliasfoxkde/llm.asm/issues
2. Create new issue with:
   - Description of problem
   - Steps to reproduce
   - Expected behavior
   - Actual behavior
   - System information
   - Relevant logs

## Common Error Messages

### "CUDA error: out of memory"
- **Cause**: GPU memory exhausted
- **Solution**: Use smaller model, reduce batch size, or use CPU

### "Model file not found"
- **Cause**: Model not downloaded or wrong path
- **Solution**: Download model or check path in config

### "Port already in use"
- **Cause**: Another process using the port
- **Solution**: Kill existing process or use different port

### "Invalid model format"
- **Cause**: Model file corrupted or wrong format
- **Solution**: Re-download model or check format

### "Tokenizer not found"
- **Cause**: Tokenizer file missing
- **Solution**: Download tokenizer or check path

---

**Status:** Initial troubleshooting guide  
**Last Updated:** 2026-12-11  
**Next Review:** 2026-12-18
