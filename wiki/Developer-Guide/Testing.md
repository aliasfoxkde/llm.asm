# Testing

**Version:** 0.1.1 | **Last Updated:** 2026-12-10

## Overview

llm.asm uses a comprehensive testing strategy to ensure correctness, performance, and reliability.

## Test Categories

### Unit Tests

Test individual components in isolation.

**Location:** `tests/`

**Examples:**
- Model loading
- Tokenization
- Sampling
- KV cache operations

### Integration Tests

Test component interaction and end-to-end workflows.

**Location:** `tests/integration/`

**Examples:**
- Full inference pipeline
- Server API
- Model conversion

### Performance Tests

Benchmark inference speed and resource usage.

**Location:** `tests/performance/`

**Examples:**
- Throughput benchmarks
- Latency measurements
- Memory usage

### Accuracy Tests

Verify numerical accuracy against reference implementations.

**Location:** `tests/accuracy/`

**Examples:**
- Quantization accuracy
- KL divergence
- Output quality

## Running Tests

### All Tests

```bash
# Run all tests
pytest tests/

# Run with verbose output
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=scripts --cov-report=html
```

### Specific Test Categories

```bash
# Unit tests only
pytest tests/ -m "not integration and not performance"

# Integration tests only
pytest tests/ -m integration

# Performance tests only
pytest tests/ -m performance

# Accuracy tests only
pytest tests/ -m accuracy
```

### Specific Test Files

```bash
# Single test file
pytest tests/test_basic.py

# Single test function
pytest tests/test_basic.py::test_build_exists

# Multiple test functions
pytest tests/test_basic.py::test_build_exists tests/test_basic.py::test_test_math_binary
```

### Markers

Tests can be marked with categories:

```python
import pytest


@pytest.mark.unit
def test_unit_example():
    """Unit test."""
    pass


@pytest.mark.integration
def test_integration_example():
    """Integration test."""
    pass


@pytest.mark.performance
def test_performance_example():
    """Performance test."""
    pass


@pytest.mark.gpu
def test_gpu_example():
    """GPU test (skipped if no GPU)."""
    pass
```

## Test Structure

### Basic Test

```python
import pytest


def test_example():
    """Test example."""
    result = function_under_test()
    assert result == expected_value
```

### Test with Fixtures

```python
import pytest


@pytest.fixture
def model():
    """Fixture providing a test model."""
    return load_model("models/test-model.asmbin")


def test_inference(model):
    """Test inference with fixture."""
    response = model.generate("Hello")
    assert len(response.text) > 0
```

### Parameterized Tests

```python
import pytest


@pytest.mark.parametrize("temperature", [0.0, 0.5, 1.0, 1.5])
def test_sampling(temperature):
    """Test sampling with different temperatures."""
    response = model.generate("Hello", temperature=temperature)
    assert response is not None
```

### GPU Tests

```python
import pytest


@pytest.mark.gpu
def test_gpu_inference():
    """Test GPU inference (skipped if no GPU)."""
    try:
        import torch

        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
    except ImportError:
        pytest.skip("PyTorch not installed")

    # GPU test code
    pass
```

## Test Data

### Test Models

Small test models for fast testing:

```bash
# Download test models
python3 scripts/download_test_models.py

# Models stored in:
# models/test/qwen3-0.6b-test.asmbin
# models/test/tokenizer-test.json
```

### Test Prompts

Standard test prompts:

```python
TEST_PROMPTS = [
    "Hello, how are you?",
    "Explain quantum computing.",
    "Write a haiku about spring.",
    "What is 2+2?",
]
```

## Continuous Integration

### GitHub Actions

Tests run automatically on:
- Push to `stable` or `main`
- Pull requests

**Workflow:** `.github/workflows/quality.yml`

**Jobs:**
- Lint (ruff, mypy)
- Test (pytest)
- Build (make all)

### Local CI

Run CI checks locally:

```bash
# Install pre-commit
pre-commit install

# Run all checks
pre-commit run --all-files

# Or run manually
ruff check scripts/ tests/
mypy scripts/ tests/
pytest tests/
```

## Test Coverage

### Measure Coverage

```bash
# Run with coverage
pytest tests/ --cov=scripts --cov-report=term

# Generate HTML report
pytest tests/ --cov=scripts --cov-report=html

# View report
open htmlcov/index.html
```

### Coverage Goals

- **Unit tests:** >80% coverage
- **Integration tests:** >70% coverage
- **Overall:** >75% coverage

### Excluding Code from Coverage

```python
# Exclude from coverage
def function_under_test():  # pragma: no cover
    pass
```

## Performance Testing

### Benchmarking

```bash
# Run benchmarks
python3 scripts/benchmark.py \
  --model models/qwen3-0.6b.asmbin \
  --iterations 100 \
  --prompt-length 128 \
  --output-length 256
```

### Profiling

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

## Accuracy Testing

### Quantization Accuracy

```bash
# Compare Q8_0 vs FP32
python3 scripts/test_accuracy.py \
  --model models/qwen3-0.6b-q8_0.asmbin \
  --reference models/qwen3-0.6b-fp32.asmbin \
  --prompts test_prompts.txt
```

### KL Divergence

```bash
# Measure KL divergence
python3 scripts/measure_kl.py \
  --model models/qwen3-0.6b-q8_0.asmbin \
  --reference models/qwen3-0.6b-fp32.asmbin
```

## Debugging Tests

### Run Single Test

```bash
# Run with debug output
pytest tests/test_basic.py::test_example -v -s

# Run with pdb
pytest tests/test_basic.py::test_example --pdb
```

### Print Debug Information

```python
def test_example():
    result = function_under_test()
    print(f"Result: {result}")  # Will show with -s flag
    assert result == expected
```

### Interactive Debugging

```python
import pdb


def test_example():
    result = function_under_test()
    pdb.set_trace()  # Breakpoint
    assert result == expected
```

## Best Practices

### Writing Tests

1. **Test one thing:** Each test should test one behavior
2. **Descriptive names:** Use clear, descriptive test names
3. **Arrange-Act-Assert:** Structure tests clearly
4. **Independent tests:** Tests should not depend on each other
5. **Fast tests:** Keep tests fast (<1s each)

### Test Organization

```
tests/
├── unit/
│   ├── test_model_loader.py
│   ├── test_sampler.py
│   └── test_tokenizer.py
├── integration/
│   ├── test_inference.py
│   └── test_server.py
├── performance/
│   ├── test_throughput.py
│   └── test_latency.py
└── accuracy/
    ├── test_quantization.py
    └── test_kl_divergence.py
```

### Mocking

```python
from unittest.mock import Mock, patch


def test_with_mock():
    mock_model = Mock()
    mock_model.generate.return_value = "mocked response"

    result = function_using_model(mock_model)
    assert result == "mocked response"
```

## Troubleshooting

### Tests Failing

1. Check test dependencies are installed
2. Verify test models are downloaded
3. Check GPU availability for GPU tests
4. Review error messages and stack traces

### Tests Slow

1. Use smaller test models
2. Reduce number of iterations
3. Run specific tests instead of all tests
4. Use parallel execution: `pytest -n auto`

### Flaky Tests

1. Check for race conditions
2. Verify random seeds are set
3. Check for external dependencies
4. Increase timeouts if needed

## Resources

- [pytest documentation](https://docs.pytest.org/)
- [Development Setup](Development-Setup.md)
- [Architecture](Architecture.md)
- [Contributing](Contributing.md)

---

**[← Back to Wiki Home](../Home.md)** | **[← Previous: API Reference](API-Reference.md)** | **[Next: Contributing →](Contributing.md)**
