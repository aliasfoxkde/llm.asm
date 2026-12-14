# Development Guide

This guide covers development setup, building, and testing for llm.asm.

## Development Environment Setup

### System Requirements

- **OS**: Linux (x86-64) or WSL2
- **CPU**: x86-64 processor with AVX2 support (recommended)
- **RAM**: 8GB minimum, 16GB recommended
- **Disk**: 2GB for build artifacts
- **Python**: 3.8 or higher

### Installing Dependencies

#### System Dependencies

```bash
# Debian/Ubuntu
sudo apt-get update
sudo apt-get install -y nasm build-essential python3-pip git

# Fedora/RHEL
sudo dnf install -y nasm gcc make python3-pip git

# Arch Linux
sudo pacman -S nasm base-devel python-pip git
```

#### Python Dependencies

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Or install manually
pip install pytest pytest-cov ruff mypy pre-commit
```

#### CUDA Toolkit (Optional)

For GPU support:

```bash
# Install CUDA toolkit
# See: https://developer.nvidia.com/cuda-downloads

# Verify installation
nvcc --version
nvidia-smi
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

### Clean Build

```bash
# Clean all build artifacts
make clean

# Clean specific component
make clean-inference
```

## Testing

### Running Tests

```bash
# Run all tests
make test-math

# Run pytest tests
pytest tests/

# Run specific test
pytest tests/test_basic.py::test_build_exists

# Run with coverage
pytest tests/ --cov=scripts --cov-report=html
```

### Test Categories

- **Unit tests**: Test individual components
- **Integration tests**: Test component interaction
- **Performance tests**: Benchmark performance
- **Accuracy tests**: Verify numerical accuracy

### Writing Tests

```python
# tests/test_example.py
import pytest


def test_example():
    """Test example."""
    assert True


@pytest.mark.gpu
def test_gpu_example():
    """Test GPU functionality."""
    # GPU test code
    pass
```

## Code Style

### Python

- Follow PEP 8
- Use ruff for formatting: `ruff format scripts/`
- Use ruff for linting: `ruff check scripts/`
- Add type hints where possible
- Write docstrings for functions and classes

### Assembly

- Follow existing style in the codebase
- Use meaningful labels and comments
- Document register usage
- Follow NASM syntax conventions

### Documentation

- Use Markdown for documentation
- Follow existing structure and style
- Include examples where helpful
- Update documentation with code changes

## Git Workflow

### Branch Naming

- `feature/description` - New features
- `fix/description` - Bug fixes
- `docs/description` - Documentation updates
- `refactor/description` - Code refactoring

### Commit Messages

```
type(scope): subject

body

footer
```

Types:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation
- `style`: Code style
- `refactor`: Code refactoring
- `test`: Tests
- `chore`: Maintenance

Example:
```
feat(inference): add batched inference support

Add support for batched inference to improve throughput.
Includes new command-line flags and documentation.

Closes #123
```

### Pull Request Process

1. Create a feature branch from `stable`
2. Make your changes
3. Test thoroughly
4. Update documentation
5. Commit with clear messages
6. Push to your fork
7. Create a Pull Request
8. Address review feedback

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

## Performance Tuning

### CPU Optimization

- Use AVX2 instructions when available
- Optimize memory access patterns
- Minimize cache misses
- Use multiple threads effectively

### GPU Optimization

- Use shared memory efficiently
- Minimize global memory accesses
- Optimize thread block sizes
- Use tensor cores when available

### Memory Optimization

- Use quantization (Q8_0, Q4_0)
- Optimize KV cache usage
- Minimize memory allocations
- Use memory pooling

## Resources

### Documentation

- [Wiki](https://github.com/aliasfoxkde/llm.asm/wiki)
- [API Reference](https://github.com/aliasfoxkde/llm.asm/wiki/Developer-Guide/API-Reference)
- [Architecture](https://github.com/aliasfoxkde/llm.asm/wiki/Developer-Guide/Architecture)

### Community

- [Issues](https://github.com/aliasfoxkde/llm.asm/issues)
- [Discussions](https://github.com/aliasfoxkde/llm.asm/discussions)

### References

- [NASM Documentation](https://www.nasm.us/doc/)
- [CUDA Documentation](https://docs.nvidia.com/cuda/)
- [x86 Assembly Guide](https://www.felixcloutier.com/x86/)

## Getting Help

- Check the [documentation](https://github.com/aliasfoxkde/llm.asm/wiki)
- Search [existing issues](https://github.com/aliasfoxkde/llm.asm/issues)
- Start a [discussion](https://github.com/aliasfoxkde/llm.asm/discussions)

Happy coding! 🚀
