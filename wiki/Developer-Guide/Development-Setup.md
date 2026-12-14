# Development Setup

**Version:** 0.1.1 | **Last Updated:** 2026-12-10

## Prerequisites

### System Requirements

- **OS:** Linux (x86-64) or WSL2
- **CPU:** x86-64 processor with AVX2 support (recommended)
- **RAM:** 8GB minimum, 16GB recommended
- **Disk:** 2GB for build artifacts
- **Python:** 3.8 or higher

### Required Software

```bash
# Debian/Ubuntu
sudo apt-get update
sudo apt-get install -y nasm build-essential python3-pip git

# Fedora/RHEL
sudo dnf install -y nasm gcc make python3-pip git

# Arch Linux
sudo pacman -S nasm base-devel python-pip git
```

### Optional: CUDA Toolkit

For GPU support:

```bash
# Install CUDA toolkit
# See: https://developer.nvidia.com/cuda-downloads

# Verify installation
nvcc --version
nvidia-smi
```

## Repository Setup

### Clone Repository

```bash
git clone https://github.com/aliasfoxkde/llm.asm.git
cd llm.asm
```

### Install Python Dependencies

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Or install manually
pip install pytest pytest-cov ruff mypy pre-commit
```

### Install Pre-commit Hooks

```bash
pre-commit install
pre-commit run --all-files
```

## Building

### Build All Components

```bash
# Build everything
make all

# Build specific components
make inference    # CPU inference engine
make gpu          # GPU inference engine
make os           # Bare metal OS
make test-math    # Math test binary
```

### Build Options

```bash
# Build with specific options
make inference NO_CUDA=1          # CPU-only build
make gpu CUDA_ARCH=sm_70          # Specific GPU architecture
make FAST_Q8=0                    # Disable fast quantization
```

### Verify Build

```bash
# Check binaries exist
ls -lh build/asm-llm build/asm-llm-os.elf build/test_math

# Run basic tests
make test-math
pytest tests/
```

## Development Workflow

### Create Feature Branch

```bash
git checkout -b feature/my-feature stable
```

### Make Changes

1. Edit source files
2. Add tests for new functionality
3. Update documentation

### Test Changes

```bash
# Run all tests
make test-math
pytest tests/

# Run specific test
pytest tests/test_basic.py::test_build_exists

# Run with coverage
pytest tests/ --cov=scripts --cov-report=html
```

### Code Quality

```bash
# Format code
ruff format scripts/ tests/

# Lint code
ruff check scripts/ tests/

# Type check
mypy scripts/ tests/

# Run pre-commit hooks
pre-commit run --all-files
```

### Commit Changes

```bash
git add .
git commit -m "feat: add new feature"
git push origin feature/my-feature
```

## Debugging

### Enable Debug Logging

```bash
export LLMASM_LOG_LEVEL=debug
./build/asm-llm --model models/qwen3-0.6b.asmbin
```

### Use GDB

```bash
# Compile with debug symbols
make CFLAGS="-g -O0"

# Run in GDB
gdb ./build/asm-llm
(gdb) run --model models/qwen3-0.6b.asmbin
```

### Profile Performance

```bash
# Use perf
perf record ./build/asm-llm --model models/qwen3-0.6b.asmbin
perf report

# Use Python profiler
python3 -m cProfile scripts/profile_inference.py
```

## IDE Setup

### VS Code

Install extensions:
- Python
- Pylance
- Ruff
- MyPy type checker

### Vim/Neovim

Install plugins:
- coc.nvim or LSP
- ruff.vim
- vim-python

### PyCharm

Configure:
- Python interpreter
- Ruff as external tool
- MyPy as external tool

## Testing

### Run Tests

```bash
# All tests
pytest tests/

# Specific test file
pytest tests/test_basic.py

# Specific test
pytest tests/test_basic.py::test_build_exists

# With coverage
pytest tests/ --cov=scripts --cov-report=html
```

### Write Tests

```python
# tests/test_example.py
import pytest


def test_example():
    """Test example."""
    assert True


@pytest.mark.gpu
def test_gpu_example():
    """Test GPU functionality."""
    pass
```

## Common Tasks

### Adding a New Model

1. Convert model to ASMBIN format
2. Add model to models/ directory
3. Update documentation
4. Test inference

### Adding a New Feature

1. Create feature branch
2. Implement feature
3. Add tests
4. Update documentation
5. Submit pull request

### Fixing a Bug

1. Create bugfix branch
2. Reproduce bug
3. Fix bug
4. Add regression test
5. Submit pull request

## Resources

- [DEVELOPMENT.md](../../DEVELOPMENT.md) - Full development guide
- [CONTRIBUTING.md](../../CONTRIBUTING.md) - Contribution guidelines
- [Architecture](Architecture.md) - System architecture
- [API Reference](API-Reference.md) - API documentation

---

**[← Back to Wiki Home](../Home.md)** | **[Next: Architecture →](Architecture.md)**
