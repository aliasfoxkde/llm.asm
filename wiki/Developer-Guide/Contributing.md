# Contributing

**Version:** 0.1.1 | **Last Updated:** 2026-12-10

Thank you for your interest in contributing to llm.asm!

## How to Contribute

### Reporting Bugs

1. **Check if the bug has already been reported** in [Issues](https://github.com/aliasfoxkde/llm.asm/issues)
2. **If not, create a new issue** with:
   - Clear title and description
   - Steps to reproduce
   - Expected vs actual behavior
   - System information (OS, CPU, GPU, Python version)
   - Build information (make, nasm versions)
   - Error messages and logs

### Suggesting Enhancements

1. **Check if the enhancement has already been suggested** in [Issues](https://github.com/aliasfoxkde/llm.asm/issues)
2. **If not, create a new issue** with:
   - Clear title and description
   - Use case and motivation
   - Proposed implementation (if applicable)
   - Alternatives considered

### Pull Requests

1. **Fork the repository** and create a new branch from `stable`
2. **Make your changes**:
   - Follow the existing code style
   - Add tests for new functionality
   - Update documentation as needed
   - Keep changes focused and atomic
3. **Test your changes**:
   ```bash
   make all
   make test-math
   pytest tests/
   ```
4. **Commit your changes**:
   - Use clear, descriptive commit messages
   - Reference related issues (e.g., "Fixes #123")
   - Follow conventional commit format
5. **Push to your fork** and create a Pull Request
6. **Address review feedback** promptly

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

See [Development Setup](Development-Setup.md) for detailed instructions.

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

## Testing

### Running Tests

```bash
# Run all tests
pytest tests/

# Run specific test
pytest tests/test_basic.py::test_build_exists

# Run with coverage
pytest tests/ --cov=scripts --cov-report=html
```

### Writing Tests

- Add tests for new functionality
- Ensure tests are fast and reliable
- Use appropriate test markers
- Test edge cases and error conditions

See [Testing](Testing.md) for detailed testing guidelines.

## Commit Messages

### Format

```
type(scope): subject

body

footer
```

### Types

- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation
- `style`: Code style
- `refactor`: Code refactoring
- `test`: Tests
- `chore`: Maintenance

### Examples

```
feat(inference): add batched inference support

Add support for batched inference to improve throughput.
Includes new command-line flags and documentation.

Closes #123
```

```
fix(sampler): fix temperature sampling edge case

Fix temperature sampling when temperature is 0.0.
Previously caused division by zero error.

Fixes #456
```

## Code Review Process

1. **All submissions require review**
2. **A maintainer will review your PR**
3. **Address any feedback or requested changes**
4. **Once approved, a maintainer will merge your PR**

### Review Criteria

- **Correctness:** Does the code work as intended?
- **Tests:** Are there adequate tests?
- **Documentation:** Is the code documented?
- **Style:** Does the code follow style guidelines?
- **Performance:** Are there performance implications?
- **Security:** Are there security concerns?

## Community Guidelines

### Be Respectful

- Be respectful and constructive
- Focus on the code, not the person
- Accept constructive criticism gracefully
- Help others learn and grow

### Be Collaborative

- Work together to find the best solution
- Be open to different approaches
- Share knowledge and experience
- Support other contributors

### Be Inclusive

- Welcome contributors of all experience levels
- Provide clear guidance and documentation
- Be patient with questions
- Foster a welcoming community

## Getting Help

### Resources

- [Documentation](https://github.com/aliasfoxkde/llm.asm/wiki)
- [Development Guide](DEVELOPMENT.md)
- [Architecture](Architecture.md)
- [API Reference](API-Reference.md)

### Community

- [GitHub Issues](https://github.com/aliasfoxkde/llm.asm/issues)
- [GitHub Discussions](https://github.com/aliasfoxkde/llm.asm/discussions)

### Asking Questions

When asking questions:
1. Check existing documentation and issues
2. Provide clear context and details
3. Include relevant code and error messages
4. Be specific about what you need help with

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Recognition

Contributors will be recognized in:
- Release notes
- CHANGELOG.md
- Contributors file
- Project documentation

Thank you for contributing to llm.asm! 🎉

---

**[← Back to Wiki Home](../Home.md)** | **[← Previous: Testing](Testing.md)** | **[Next: Code Style →](Code-Style.md)**
