# API Documentation

This directory contains API documentation for llm.asm components.

## Overview

The llm.asm project provides several key APIs:

- **Session API**: For managing conversation sessions
- **Benchmark API**: For running and managing benchmarks
- **Runtime API**: For configuring and running inference
- **Configuration API**: For managing runtime configuration

## Session API

The Session API provides serialized mutation and generation coordination for conversations.

### Core Classes

- `SessionCoordinator`: Main coordinator for session operations
- `SessionEngineAdapter`: Adapter for engine implementations
- `EventLedger`: Event storage and retrieval
- `TransactionManager`: Transaction management
- `ToolBatchManager`: Tool batch coordination

### Usage Example

```python
from scripts.session import SessionCoordinator, SessionEngineAdapter

# Create adapter and coordinator
adapter = SessionEngineAdapter(engine)
coordinator = SessionCoordinator(adapter)

# Submit a user message
operation = coordinator.submit_user_message("Hello, how are you?")

# Wait for completion
result = coordinator.wait_for_operation(operation.operation_id)
print(result.text)
```

## Benchmark API

The Benchmark API provides tools for running performance benchmarks.

### Core Components

- Benchmark runners
- Result collectors
- Report generators
- Performance analyzers

## Runtime API

The Runtime API provides configuration and execution of inference.

### Core Components

- Runtime configuration
- Model loading
- Inference execution
- Performance monitoring

## Configuration API

The Configuration API provides centralized configuration management.

### Core Components

- Environment variable management
- Configuration validation
- Profile management
- Migration tools

## Documentation Standards

All API documentation should include:

1. **Overview**: What the API does
2. **Installation**: How to install dependencies
3. **Quick Start**: Basic usage example
4. **API Reference**: Complete API documentation
5. **Examples**: Real-world usage examples
6. **Best Practices**: Recommended patterns
7. **Troubleshooting**: Common issues and solutions

## Contributing

When adding new APIs:

1. Add comprehensive docstrings
2. Include type hints
3. Provide usage examples
4. Update this documentation
5. Add tests
6. Update the main README
