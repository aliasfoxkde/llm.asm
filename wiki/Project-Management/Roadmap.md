# Roadmap

**Version:** 0.1.1 | **Last Updated:** 2026-12-10

## Overview

This document outlines the development roadmap for llm.asm.

## Current Status

### Version 0.1.1 (Current)

- ✅ CPU inference with Qwen3 models
- ✅ GPU inference with NVIDIA GPUs
- ✅ Quantization support (Q4_K_M, Q8_0)
- ✅ OpenAI-compatible API server
- ✅ Basic testing infrastructure
- ✅ Documentation and wiki

## Short-Term Goals (Next 3 Months)

### Q1 2027

#### Performance Optimization
- [ ] Improve CPU inference performance by 20%
- [ ] Reduce GPU memory usage by 15%
- [ ] Optimize KV cache management
- [ ] Add batch inference support

#### Model Support
- [ ] Add support for Qwen3-8B
- [ ] Add support for Llama 3.1 models
- [ ] Add support for Mistral 7B
- [ ] Implement model hot-swapping

#### Developer Experience
- [ ] Improve error messages
- [ ] Add more examples and tutorials
- [ ] Create interactive documentation
- [ ] Add performance profiling tools

#### Testing
- [ ] Increase test coverage to 80%
- [ ] Add integration tests
- [ ] Add performance regression tests
- [ ] Add automated testing in CI

## Medium-Term Goals (3-6 Months)

### Q2 2027

#### Advanced Features
- [ ] Implement speculative decoding
- [ ] Add multi-GPU support
- [ ] Implement expert residency management
- [ ] Add streaming responses

#### Model Formats
- [ ] Support GGUF format
- [ ] Support SafeTensors format
- [ ] Add model conversion tools
- [ ] Implement model quantization on-the-fly

#### Infrastructure
- [ ] Add Kubernetes support
- [ ] Implement auto-scaling
- [ ] Add distributed inference
- [ ] Implement model caching

#### Documentation
- [ ] Complete API documentation
- [ ] Add architecture diagrams
- [ ] Create video tutorials
- [ ] Add troubleshooting guide

## Long-Term Goals (6-12 Months)

### Q3-Q4 2027

#### Enterprise Features
- [ ] Add multi-tenancy support
- [ ] Implement usage billing
- [ ] Add SSO integration
- [ ] Implement audit logging

#### Advanced Optimization
- [ ] Implement automatic kernel tuning
- [ ] Add memory-mapped model loading
- [ ] Implement expert parallelism
- [ ] Add inference caching

#### Ecosystem
- [ ] Create plugin system
- [ ] Add community model repository
- [ ] Implement model fine-tuning tools
- [ ] Add integration with popular frameworks

#### Research
- [ ] Explore new quantization methods
- [ ] Implement speculative decoding variants
- [ ] Add support for new architectures
- [ ] Optimize for specific hardware

## Feature Requests

### High Priority
- [ ] Better error handling
- [ ] More model formats
- [ ] Performance improvements
- [ ] Better documentation

### Medium Priority
- [ ] Multi-GPU support
- [ ] Speculative decoding
- [ ] Expert residency management
- [ ] Streaming responses

### Low Priority
- [ ] Plugin system
- [ ] Fine-tuning tools
- [ ] Community repository
- [ ] Advanced optimization

## Known Issues

### Performance
- CPU inference slower than optimized implementations
- GPU memory usage can be high for large models
- KV cache management needs optimization

### Features
- Limited model format support
- No speculative decoding yet
- No multi-GPU support yet

### Documentation
- API documentation incomplete
- Need more examples
- Need troubleshooting guide

## Contributing

We welcome contributions! See [Contributing Guide](../Developer-Guide/Contributing.md) for details.

### How to Contribute

1. Check [Issues](https://github.com/aliasfoxkde/llm.asm/issues) for open tasks
2. Fork the repository
3. Create a feature branch
4. Submit a pull request

## Release Schedule

### Version 0.2.0 (Target: Q1 2027)
- Performance improvements
- New model support
- Better documentation

### Version 0.3.0 (Target: Q2 2027)
- Advanced features
- Multi-GPU support
- Speculative decoding

### Version 1.0.0 (Target: Q4 2027)
- Production-ready
- Enterprise features
- Full documentation

## Resources

- [GitHub Repository](https://github.com/aliasfoxkde/llm.asm)
- [Issue Tracker](https://github.com/aliasfoxkde/llm.asm/issues)
- [Discussions](https://github.com/aliasfoxkde/llm.asm/discussions)
- [Releases](https://github.com/aliasfoxkde/llm.asm/releases)

---

**[← Back to Wiki Home](../Home.md)** | **[Next: Release Notes →](Release-Notes.md)**
