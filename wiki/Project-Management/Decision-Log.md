# Decision Log

**Version:** 0.1.1 | **Last Updated:** 2026-12-10

## Overview

This document records important architectural and design decisions for the llm.asm project.

## Decision Template

```markdown
### DECISION-XXX: Title

**Date:** YYYY-MM-DD
**Status:** Proposed | Accepted | Rejected | Superseded
**Deciders:** @user1, @user2

#### Context
What is the issue that we're seeing that is motivating this decision or change?

#### Decision
What is the change that we're proposing and/or doing?

#### Consequences
What becomes easier or more difficult to do because of this change?
```

## Decisions

### DECISION-001: Use x86-64 Assembly for Core Inference

**Date:** 2026-12-08
**Status:** Accepted
**Deciders:** @aliasfoxkde

#### Context
We need to implement high-performance LLM inference. Options include:
- C/C++ with intrinsics
- x86-64 assembly
- Rust
- Go

#### Decision
Use x86-64 assembly for core inference kernels.

#### Consequences
**Positive:**
- Maximum performance control
- Direct hardware access
- No runtime overhead
- Fine-grained optimization

**Negative:**
- Steeper learning curve
- Less portable
- Harder to maintain
- More development time

---

### DECISION-002: Support Qwen3 Models First

**Date:** 2026-12-08
**Status:** Accepted
**Deciders:** @aliasfoxkde

#### Context
We need to choose which model architectures to support initially. Options:
- Llama 2/3
- Qwen3
- Mistral
- Multiple models

#### Decision
Focus on Qwen3 models initially (0.6B, 1.7B, 4B).

#### Consequences
**Positive:**
- Modern architecture with good performance
- Active development and community
- Good balance of size and capability
- Clear target for optimization

**Negative:**
- Limited model choice initially
- Need to add other models later
- Potential lock-in to Qwen3 format

---

### DECISION-003: Use GGUF-like Binary Format

**Date:** 2026-12-08
**Status:** Accepted
**Deciders:** @aliasfoxkde

#### Context
We need a model file format. Options:
- Custom format
- GGUF
- SafeTensors
- Multiple formats

#### Decision
Use a custom binary format (.asmbin) inspired by GGUF.

#### Consequences
**Positive:**
- Full control over format
- Optimized for our use case
- Simple implementation
- Efficient loading

**Negative:**
- Not compatible with existing tools
- Need conversion tools
- Limited ecosystem initially

---

### DECISION-004: OpenAI-Compatible API

**Date:** 2026-12-09
**Status:** Accepted
**Deciders:** @aliasfoxkde

#### Context
We need to decide on the API interface. Options:
- Custom API
- OpenAI-compatible
- Multiple APIs
- gRPC

#### Decision
Implement OpenAI-compatible API.

#### Consequences
**Positive:**
- Drop-in replacement for OpenAI API
- Easy integration with existing tools
- Familiar interface for developers
- Good ecosystem support

**Negative:**
- Limited by OpenAI API design
- Need to map features to OpenAI concepts
- Potential compatibility issues

---

### DECISION-005: Quantization Support

**Date:** 2026-12-09
**Status:** Accepted
**Deciders:** @aliasfoxkde

#### Context
We need to decide on quantization support. Options:
- No quantization
- Q4_K_M only
- Q8_0 only
- Multiple quantization levels

#### Decision
Support Q4_K_M and Q8_0 quantization.

#### Consequences
**Positive:**
- Reduced memory usage
- Faster inference
- Good quality/performance tradeoff
- Flexible for different use cases

**Negative:**
- Increased complexity
- Potential quality loss
- Need to test quantization accuracy

---

### DECISION-006: GPU Support via PTX

**Date:** 2026-12-09
**Status:** Accepted
**Deciders:** @aliasfoxkde

#### Context
We need to decide on GPU implementation approach. Options:
- CUDA
- PTX
- Vulkan
- Multiple backends

#### Decision
Use PTX for GPU implementation.

#### Consequences
**Positive:**
- Direct GPU control
- Good performance
- NVIDIA-specific optimization
- No CUDA dependency

**Negative:**
- NVIDIA-only
- Less portable
- Need PTX expertise
- Limited to NVIDIA GPUs

---

### DECISION-007: Semantic Versioning

**Date:** 2026-12-10
**Status:** Accepted
**Deciders:** @aliasfoxkde

#### Context
We need to decide on versioning scheme. Options:
- Semantic versioning (SemVer)
- Calendar versioning
- Custom versioning
- Date-based

#### Decision
Use semantic versioning (MAJOR.MINOR.PATCH).

#### Consequences
**Positive:**
- Clear version meaning
- Industry standard
- Easy to understand
- Good for dependency management

**Negative:**
- Need to be careful about breaking changes
- Version numbers can get large
- Need to maintain compatibility

---

### DECISION-008: Documentation Structure

**Date:** 2026-12-10
**Status:** Accepted
**Deciders:** @aliasfoxkde

#### Context
We need to decide on documentation structure. Options:
- Single README
- Wiki
- Separate docs site
- Multiple formats

#### Decision
Use wiki structure with multiple guides.

#### Consequences
**Positive:**
- Organized and navigable
- Easy to maintain
- Good for different audiences
- Can be exported to docs site

**Negative:**
- More files to maintain
- Need consistent structure
- Potential duplication

---

## Decision Process

### Proposing a Decision

1. Create a new decision entry using the template
2. Set status to "Proposed"
3. Submit a pull request
4. Discuss in the PR or issue
5. Gather feedback from maintainers

### Reviewing a Decision

1. Review the context and decision
2. Consider alternatives
3. Evaluate consequences
4. Provide feedback
5. Approve or request changes

### Accepting a Decision

1. Get approval from maintainers
2. Update status to "Accepted"
3. Merge the PR
4. Update related documentation
5. Implement the decision

## Resources

- [Roadmap](Roadmap.md)
- [Task Tracking](Task-Tracking.md)
- [Contributing](../Developer-Guide/Contributing.md)

---

**[← Back to Wiki Home](../Home.md)** | **[← Previous: Task Tracking](Task-Tracking.md)** | **[Next: Research Notes →](Research-Notes.md)**
