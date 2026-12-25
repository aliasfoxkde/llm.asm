# Troubleshooting Guide

This guide helps you resolve common issues with llm.asm.

## Installation Issues

### Problem: Build fails with "nasm not found"

**Solution**: Install NASM assembler:

```bash
# Ubuntu/Debian
sudo apt-get install nasm

# Fedora
sudo dnf install nasm

# macOS
brew install nasm
```

### Problem: Python dependencies missing

**Solution**: Install required Python packages:

```bash
pip install -r requirements.txt
```

## Build Issues

### Problem: "make all" fails

**Solution**: Check that all dependencies are installed:

```bash
make check-deps
```

### Problem: Kernel doesn't boot in QEMU

**Solution**: Verify QEMU installation and KVM support:

```bash
# Check QEMU
qemu-system-x86_64 --version

# Check KVM
ls -l /dev/kvm
```

## Runtime Issues

### Problem: Model fails to load

**Solution**: Verify model file exists and is valid:

```bash
# Check model file
ls -lh models/

# Validate model
python3 scripts/validate_model.py models/your-model.asmbin
```

### Problem: Inference is slow

**Solution**: Check system resources and configuration:

```bash
# Check CPU usage
top -p $(pgrep asm-llm)

# Check memory usage
free -h

# Verify configuration
python3 scripts/check_config.py
```

### Problem: Out of memory

**Solution**: Reduce model size or batch size:

```bash
# Use smaller model
export LLM_ASM_MODEL=models/qwen3-0.6b-q8_0.asmbin

# Reduce batch size
export LLM_ASM_BATCH_SIZE=1
```

## Benchmark Issues

### Problem: Benchmark fails to run

**Solution**: Check benchmark configuration:

```bash
# Validate benchmark config
python3 scripts/validate_benchmark.py config.json

# Run with verbose output
python3 scripts/run_benchmark.py --verbose
```

### Problem: Results seem incorrect

**Solution**: Verify benchmark setup:

```bash
# Check system state
python3 scripts/check_system.py

# Validate results
python3 scripts/validate_results.py results.json
```

## Configuration Issues

### Problem: Configuration not loading

**Solution**: Check configuration file:

```bash
# Validate configuration
python3 scripts/validate_config.py config.json

# Check environment variables
env | grep LLM_ASM
```

### Problem: Migration fails

**Solution**: Backup and retry migration:

```bash
# Backup current config
cp config.json config.json.backup

# Run migration
python3 scripts/migrate_config.py

# Restore if needed
cp config.json.backup config.json
```

## Performance Issues

### Problem: High CPU usage

**Solution**: Check for runaway processes:

```bash
# Check processes
ps aux | grep asm-llm

# Kill if needed
pkill asm-llm
```

### Problem: Memory leaks

**Solution**: Monitor memory usage:

```bash
# Monitor memory
watch -n 1 'ps aux | grep asm-llm'

# Check for leaks
python3 scripts/check_memory.py
```

## Getting Help

If you can't resolve your issue:

1. Check the [FAQ](faq.md)
2. Search [existing issues](https://github.com/aliasfoxkde/llm.asm/issues)
3. Create a new issue with:
   - Description of the problem
   - Steps to reproduce
   - Expected behavior
   - Actual behavior
   - System information
   - Relevant logs

## Common Error Messages

### "Stale revision"

This error occurs when the session state has changed. Retry the operation.

### "Invalid state"

This error occurs when the session is in an invalid state. Check the session state and retry.

### "Generation failed"

This error occurs when the engine fails to generate. Check the engine logs and retry.

### "Queue full"

This error occurs when the operation queue is full. Wait for existing operations to complete.

## Prevention

To avoid common issues:

1. Keep dependencies up to date
2. Monitor system resources
3. Validate configurations before use
4. Test changes in isolation
5. Keep backups of configurations
6. Monitor logs regularly
