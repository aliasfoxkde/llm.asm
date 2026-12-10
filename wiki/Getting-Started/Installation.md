# Installation Guide

**Version:** 0.1.1  
**Last Updated:** 2026-12-10

---

## 📋 Table of Contents

- [System Requirements](#system-requirements)
- [Download](#download)
- [Installation Methods](#installation-methods)
- [Verification](#verification)
- [First Run](#first-run)
- [Troubleshooting](#troubleshooting)

---

## System Requirements

### Minimum Requirements
- **OS:** Linux (x86_64), Windows 10+, or macOS 10.15+
- **CPU:** x86_64 processor with AVX2 support
- **RAM:** 4 GB minimum, 8 GB recommended
- **Disk:** 1 GB free space
- **GPU:** Optional (NVIDIA with CUDA support)

### Recommended Requirements
- **OS:** Linux (Ubuntu 20.04+, Fedora 35+, or similar)
- **CPU:** Intel i5-13600K or AMD Ryzen 5 5600X or better
- **RAM:** 16 GB or more
- **Disk:** 10 GB free space (for models)
- **GPU:** NVIDIA RTX 3060 or better (16 GB VRAM recommended)

---

## Download

### From GitHub Releases

Download the latest release from the [releases page](https://github.com/aliasfoxkde/llm.asm/releases).

```bash
# Download binary archive
wget https://github.com/aliasfoxkde/llm.asm/releases/download/v0.1.1/llm.asm-v0.1.1-binaries.tar.gz

# Download metadata
wget https://github.com/aliasfoxkde/llm.asm/releases/download/v0.1.1/RELEASE_METADATA.json

# Download checksums
wget https://github.com/aliasfoxkde/llm.asm/releases/download/v0.1.1/CHECKSUMS.txt
```

### From Source

```bash
# Clone repository
git clone https://github.com/aliasfoxkde/llm.asm.git
cd llm.asm

# Checkout stable branch
git checkout stable
```

---

## Installation Methods

### Method 1: Binary Archive (Recommended)

```bash
# Extract archive
tar -xzf llm.asm-v0.1.1-binaries.tar.gz

# Verify checksums
sha256sum -c CHECKSUMS.txt

# Make executable
chmod +x asm-llm
chmod +x test_math

# Run tests
./test_math

# Run inference
./asm-llm --help
```

### Method 2: From Source

```bash
# Install dependencies
# Debian/Ubuntu
sudo apt-get install build-essential python3-pip

# Fedora/RHEL
sudo dnf install gcc make python3-pip

# Arch Linux
sudo pacman -S base-devel python-pip

# Install Python dependencies
pip install -r requirements.txt

# Build
make

# Run tests
pytest

# Run inference
./asm-llm --help
```

### Method 3: Docker (Planned)

```bash
# Pull image (when available)
docker pull aliasfoxkde/llm-asm:latest

# Run container
docker run -it --rm aliasfoxkde/llm-asm:latest --help
```

---

## Verification

### Verify Checksums

```bash
# Verify all checksums
sha256sum -c CHECKSUMS.txt

# Expected output:
# asm-llm: OK
# asm-llm-os.elf: OK
# test_math: OK
```

### Verify Binaries

```bash
# Check file types
file asm-llm
file asm-llm-os.elf
file test_math

# Expected output:
# asm-llm: ELF 64-bit LSB executable, x86-64, statically linked
# asm-llm-os.elf: ELF 32-bit LSB executable, i386, statically linked
# test_math: ELF 64-bit LSB executable, x86-64, statically linked
```

### Run Tests

```bash
# Run math tests
./test_math

# Expected output:
# All tests passed!
```

---

## First Run

### Basic Usage

```bash
# Show help
./asm-llm --help

# Show version
./asm-llm --version

# Run inference (requires model)
./asm-llm --model model.gguf --prompt "Hello, world!"
```

### Interactive Mode

```bash
# Start interactive session
./asm-llm --model model.gguf --interactive
```

### Configuration

```bash
# Create config file
cat > config.yaml << EOF
model:
  path: model.gguf
  quantization: q4_k
  
inference:
  threads: 4
  context_size: 2048
  
server:
  host: 0.0.0.0
  port: 8080
EOF

# Run with config
./asm-llm --config config.yaml
```

---

## Troubleshooting

### Common Issues

#### Issue: "Permission denied"

**Solution:**
```bash
chmod +x asm-llm
chmod +x test_math
```

#### Issue: "Command not found"

**Solution:**
```bash
# Add to PATH
export PATH=$PATH:/path/to/llm.asm

# Or use full path
./asm-llm --help
```

#### Issue: "Model not found"

**Solution:**
```bash
# Download a model
wget https://huggingface.co/models/.../model.gguf

# Or specify path
./asm-llm --model /path/to/model.gguf --prompt "Hello"
```

#### Issue: "CUDA not available"

**Solution:**
```bash
# Check CUDA installation
nvidia-smi

# Install CUDA (if needed)
# Follow NVIDIA CUDA installation guide

# Or run CPU-only
./asm-llm --device cpu --model model.gguf --prompt "Hello"
```

### Getting Help

1. Check the [FAQ](../User-Guide/FAQ)
2. Search [existing issues](https://github.com/aliasfoxkde/llm.asm/issues)
3. Start a [discussion](https://github.com/aliasfoxkde/llm.asm/discussions)
4. Create a new [issue](https://github.com/aliasfoxkde/llm.asm/issues/new)

---

## Next Steps

- [Quick Start Guide](Quick-Start)
- [User Guide](../User-Guide/)
- [FAQ](../User-Guide/FAQ)
- [Troubleshooting](../User-Guide/Troubleshooting)

---

**[⬆ Back to Top](#installation-guide)**
