# Contributing to llm.asm

Thank you for your interest in contributing to llm.asm!

## How to Contribute

### Reporting Bugs

1. Check if the bug has already been reported in [Issues](https://github.com/aliasfoxkde/llm.asm/issues)
2. If not, create a new issue with:
   - Clear title and description
   - Steps to reproduce
   - Expected vs actual behavior
   - System information (OS, CPU, GPU, Python version)
   - Build information (make, nasm versions)

### Suggesting Enhancements

1. Check if the enhancement has already been suggested in [Issues](https://github.com/aliasfoxkde/llm.asm/issues)
2. If not, create a new issue with:
   - Clear title and description
   - Use case and motivation
   - Proposed implementation (if applicable)

### Pull Requests

1. **Fork the repository** and create a new branch from `stable`
2. **Make your changes**:
   - Follow the existing code style
   - Add tests for new functionality
   - Update documentation as needed
3. **Test your changes**:
   ```bash
   make all
   make test-math
   pytest tests/
   ```
4. **Commit your changes**:
   - Use clear, descriptive commit messages
   - Reference related issues (e.g., "Fixes #123")
5. **Push to your fork** and create a Pull Request

## Development Setup

### Prerequisites

- Linux (x86-64) or WSL2
- NASM assembler
- GCC/Clang
- Python 3.8+
- CUDA toolkit (optional, for GPU support)

### Building

```bash
# Clone the repository
git clone https://github.com/aliasfoxkde/llm.asm.git
cd llm.asm

# Install dependencies
sudo apt-get install nasm build-essential python3-pip

# Install Python dependencies
pip install -r requirements-dev.txt

# Build
make all

# Run tests
make test-math
pytest tests/
```

### Code Style

- **Python**: Follow PEP 8, use ruff for formatting
- **Assembly**: Follow existing style in the codebase
- **Documentation**: Use Markdown, follow existing structure

### Testing

```bash
# Run all tests
pytest tests/

# Run specific test
pytest tests/test_basic.py::test_build_exists

# Run with coverage
pytest tests/ --cov=scripts --cov-report=html
```

## Code Review Process

1. All submissions require review
2. A maintainer will review your PR
3. Address any feedback or requested changes
4. Once approved, a maintainer will merge your PR

## Community Guidelines

- Be respectful and constructive
- Focus on the code, not the person
- Accept constructive criticism gracefully
- Help others learn and grow

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Questions?

- Check the [documentation](https://github.com/aliasfoxkde/llm.asm/wiki)
- Search [existing issues](https://github.com/aliasfoxkde/llm.asm/issues)
- Start a [discussion](https://github.com/aliasfoxkde/llm.asm/discussions)

Thank you for contributing! 🎉
