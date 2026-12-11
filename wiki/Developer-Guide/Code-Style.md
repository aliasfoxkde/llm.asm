# Code Style

**Version:** 0.1.1 | **Last Updated:** 2026-12-10

## Overview

This document describes the code style guidelines for llm.asm. Following these guidelines ensures consistency and maintainability across the codebase.

## Python Code Style

### Formatting

- **Line length:** 100 characters maximum
- **Indentation:** 4 spaces (no tabs)
- **Quotes:** Double quotes for strings
- **Imports:** One per line, grouped by type

### Tools

We use the following tools for Python code quality:

```bash
# Format code
ruff format scripts/ tests/

# Lint code
ruff check scripts/ tests/

# Type check
mypy scripts/ tests/
```

### Configuration

See `pyproject.toml` for tool configuration:

```toml
[tool.ruff]
line-length = 100
target-version = "py38"

[tool.ruff.lint]
select = [
    "E",  # pycodestyle errors
    "W",  # pycodestyle warnings
    "F",  # pyflakes
    "I",  # isort
    "B",  # flake8-bugbear
    "C4", # flake8-comprehensions
    "UP", # pyupgrade
]

[tool.mypy]
python_version = "3.8"
warn_return_any = true
warn_unused_configs = true
```

### Style Guidelines

#### Imports

```python
# Good
import os
import sys
from typing import List, Optional

import numpy as np
import pytest

from llm_asm import Model, Config

# Bad
import os, sys
from typing import *
```

#### Functions

```python
# Good
def generate_text(
    prompt: str,
    max_tokens: int = 512,
    temperature: float = 0.7
) -> str:
    """Generate text from prompt.

    Args:
        prompt: Input prompt text
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature

    Returns:
        Generated text
    """
    pass

# Bad
def generate_text(prompt, max_tokens=512, temperature=0.7):
    pass
```

#### Classes

```python
# Good
class Model:
    """Model class for inference."""

    def __init__(self, config: Config):
        """Initialize model.

        Args:
            config: Model configuration
        """
        self.config = config

    def generate(self, prompt: str) -> str:
        """Generate text.

        Args:
            prompt: Input prompt

        Returns:
            Generated text
        """
        pass

# Bad
class Model:
    def __init__(self, config):
        self.config = config

    def generate(self, prompt):
        pass
```

#### Docstrings

```python
# Good
def function_name(param1: str, param2: int) -> bool:
    """Short description.

    Longer description if needed.

    Args:
        param1: Description of param1
        param2: Description of param2

    Returns:
        Description of return value

    Raises:
        ValueError: When value is invalid
    """
    pass

# Bad
def function_name(param1, param2):
    # Does something
    pass
```

## Assembly Code Style

### General Guidelines

- Use meaningful labels and comments
- Document register usage
- Follow NASM syntax conventions
- Indent with 4 spaces
- Use uppercase for constants and macros

### Labels

```asm
; Good
model_loader_load:
    ; Load model from file
    mov rdi, [model_path]
    call load_file

; Bad
lbl1:
    mov rdi, [path]
    call f1
```

### Comments

```asm
; Good
; Load quantized weights into register
; rax = weights pointer
; rbx = weights size
mov rax, [weights_ptr]
mov rbx, [weights_size]

; Bad
; do stuff
mov rax, [weights_ptr]
```

### Register Usage

```asm
; Document register usage
; Input:
;   rdi = model handle
;   rsi = input tokens
;   rdx = number of tokens
; Output:
;   rax = output tokens
; Clobbers:
;   rcx, rdx, r8, r9, r10, r11

inference_run:
    ; Implementation
    ret
```

### Macros

```asm
; Good
%macro MATMUL_Q8_0 3
    ; %1 = output pointer
    ; %2 = input pointer
    ; %3 = weight pointer
    ; Implementation
%endmacro

; Bad
%macro M 3
    ; Implementation
%endmacro
```

## Documentation Style

### Markdown

- Use ATX-style headings (`#`, `##`, `###`)
- Use fenced code blocks with language hints
- Use tables for structured data
- Use lists for bullet points
- Keep lines under 100 characters

### Examples

#### Headings

```markdown
# Main Heading
## Section Heading
### Subsection Heading
```

#### Code Blocks

````markdown
```python
def example():
    pass
```

```bash
make all
```
````

#### Tables

```markdown
| Column 1 | Column 2 | Column 3 |
|----------|----------|----------|
| Value 1  | Value 2  | Value 3  |
```

#### Lists

```markdown
- Bullet point 1
- Bullet point 2
  - Nested bullet point

1. Numbered item 1
2. Numbered item 2
```

## File Organization

### Directory Structure

```
llm.asm/
├── 01-qwen3-inference/     # Main inference engine
├── 02-baremetal-os/        # Bare metal OS
├── 03-minigpt-train/       # Training infrastructure
├── scripts/                # Python scripts
├── tests/                  # Test files
├── docs/                   # Documentation
├── wiki/                   # Wiki pages
└── tools/                  # Development tools
```

### File Naming

- **Python:** `snake_case.py`
- **Assembly:** `snake_case.asm`
- **Documentation:** `Pascal-Case.md` (wiki), `snake_case.md` (docs)
- **Configuration:** `kebab-case.yaml` or `snake_case.toml`

## Git Commit Style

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

## Pre-commit Hooks

### Installation

```bash
pre-commit install
```

### Usage

```bash
# Run on all files
pre-commit run --all-files

# Run on staged files
pre-commit run
```

### Hooks

- Trailing whitespace fixer
- End-of-file fixer
- YAML/JSON/TOML validation
- Ruff linting and formatting
- Mypy type checking

## Best Practices

### General

1. **Readability:** Code should be easy to read and understand
2. **Consistency:** Follow existing patterns in the codebase
3. **Simplicity:** Prefer simple solutions over complex ones
4. **Documentation:** Document complex logic and edge cases
5. **Testing:** Write tests for new functionality

### Python

1. **Type hints:** Use type hints where possible
2. **Docstrings:** Write docstrings for public functions
3. **Error handling:** Handle errors appropriately
4. **Performance:** Consider performance implications
5. **Security:** Be mindful of security concerns

### Assembly

1. **Comments:** Comment complex logic
2. **Register usage:** Document register usage
3. **Stack management:** Properly manage stack
4. **Error handling:** Handle errors appropriately
5. **Performance:** Optimize for performance

## Resources

- [PEP 8](https://pep8.org/) - Python style guide
- [NASM Documentation](https://www.nasm.us/doc/)
- [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html)
- [Development Setup](Development-Setup.md)
- [Testing](Testing.md)

---

**[← Back to Wiki Home](../Home.md)** | **[← Previous: Contributing](Contributing.md)**
