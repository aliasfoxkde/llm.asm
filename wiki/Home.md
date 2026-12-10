# llm.asm Wiki

**Version:** 0.1.1  
**Status:** Stable  
**Last Updated:** 2026-12-10

---

## 🏠 Welcome

Welcome to the llm.asm wiki! This wiki provides comprehensive documentation for users, developers, and operators.

---

## 📚 Wiki Structure

### [Getting Started](Getting-Started/)
- [Installation](Getting-Started/Installation)
- [Quick Start](Getting-Started/Quick-Start)
- [First Steps](Getting-Started/First-Steps)
- [Requirements](Getting-Started/Requirements)

### [User Guide](User-Guide/)
- [Basic Usage](User-Guide/Basic-Usage)
- [Configuration](User-Guide/Configuration)
- [Model Management](User-Guide/Model-Management)
- [Inference](User-Guide/Inference)
- [Troubleshooting](User-Guide/Troubleshooting)
- [FAQ](User-Guide/FAQ)

### [Developer Guide](Developer-Guide/)
- [Development Setup](Developer-Guide/Development-Setup)
- [Architecture](Developer-Guide/Architecture)
- [API Reference](Developer-Guide/API-Reference)
- [Testing](Developer-Guide/Testing)
- [Contributing](Developer-Guide/Contributing)
- [Code Style](Developer-Guide/Code-Style)

### [Operations Guide](Operations-Guide/)
- [Deployment](Operations-Guide/Deployment)
- [Configuration](Operations-Guide/Configuration)
- [Monitoring](Operations-Guide/Monitoring)
- [Maintenance](Operations-Guide/Maintenance)
- [Security](Operations-Guide/Security)
- [Backup and Recovery](Operations-Guide/Backup-and-Recovery)

### [Project Management](Project-Management/)
- [Roadmap](Project-Management/Roadmap)
- [Release Notes](Project-Management/Release-Notes)
- [Task Tracking](Project-Management/Task-Tracking)
- [Decision Log](Project-Management/Decision-Log)
- [Research Notes](Project-Management/Research-Notes)

---

## 🚀 Quick Links

### For Users
- [Installation Guide](Getting-Started/Installation)
- [Quick Start](Getting-Started/Quick-Start)
- [User Guide](User-Guide/)
- [FAQ](User-Guide/FAQ)

### For Developers
- [Development Setup](Developer-Guide/Development-Setup)
- [Architecture](Developer-Guide/Architecture)
- [API Reference](Developer-Guide/API-Reference)
- [Contributing](Developer-Guide/Contributing)

### For Operators
- [Deployment Guide](Operations-Guide/Deployment)
- [Configuration](Operations-Guide/Configuration)
- [Monitoring](Operations-Guide/Monitoring)
- [Troubleshooting](Operations-Guide/Troubleshooting)

### Project Information
- [Roadmap](Project-Management/Roadmap)
- [Release Notes](Project-Management/Release-Notes)
- [Changelog](https://github.com/aliasfoxkde/llm.asm/blob/stable/CHANGELOG.md)
- [Task Tracking](Project-Management/Task-Tracking)

---

## 📖 Documentation Index

### Core Documentation
- [README](https://github.com/aliasfoxkde/llm.asm/blob/stable/README.md) - Project overview
- [CHANGELOG](https://github.com/aliasfoxkde/llm.asm/blob/stable/CHANGELOG.md) - Version history
- [LICENSE](https://github.com/aliasfoxkde/llm.asm/blob/stable/LICENSE) - License information
- [CONTRIBUTING](https://github.com/aliasfoxkde/llm.asm/blob/stable/CONTRIBUTING.md) - Contribution guidelines

### User Documentation
- [User Guide](User-Guide/) - Complete user guide
- [Installation](Getting-Started/Installation) - Installation instructions
- [Quick Start](Getting-Started/Quick-Start) - Getting started guide
- [FAQ](User-Guide/FAQ) - Frequently asked questions

### Developer Documentation
- [Development Setup](Developer-Guide/Development-Setup) - Development environment setup
- [Architecture](Developer-Guide/Architecture) - System architecture
- [API Reference](Developer-Guide/API-Reference) - API documentation
- [Testing](Developer-Guide/Testing) - Testing procedures

### Operations Documentation
- [Deployment](Operations-Guide/Deployment) - Deployment instructions
- [Configuration](Operations-Guide/Configuration) - Configuration guide
- [Monitoring](Operations-Guide/Monitoring) - Monitoring guide
- [Troubleshooting](Operations-Guide/Troubleshooting) - Troubleshooting guide

### Project Documentation
- [Roadmap](Project-Management/Roadmap) - Project roadmap
- [Release Notes](Project-Management/Release-Notes) - Release information
- [Task Tracking](Project-Management/Task-Tracking) - Task index and status
- [Decision Log](Project-Management/Decision-Log) - Architecture decisions

---

## 🎯 Features

### Current Features (v0.1.1)
- ✅ CPU inference with Qwen3 model support
- ✅ GPU backend with PTX/CUDA support
- ✅ Quantization support (Q4_K, Q8_0, etc.)
- ✅ Expert residency management
- ✅ Bare metal OS support
- ✅ Quality tools (ruff, mypy, pre-commit)
- ✅ CI/CD pipeline (GitHub Actions)
- ✅ 64 tests passing (100%)

### Planned Features (v0.2.0+)
- 📋 ISO installer for bare metal deployment
- 📋 WASM build for web demo (CSR-first)
- 📋 Windows service with management page
- 📋 Linux service with management page
- 📋 Automated release pipeline
- 📋 Plugin system
- 📋 Extension API

---

## 🏗️ Architecture Overview

### Components

#### 1. Inference Engine
- CPU inference with AVX2 support
- GPU backend with PTX/CUDA
- Quantization support
- Expert residency management

#### 2. Bare Metal OS
- UEFI boot support
- Direct hardware access
- Minimal runtime environment

#### 3. Quality Tools
- Prototype implementations
- Upstream audit tools
- Session management tools
- Benchmark platform

#### 4. Documentation
- Comprehensive task tracking
- Engineering practices
- Research notes
- Decision logs

---

## 🧪 Testing

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov

# Run specific test
pytest tests/test_inference.py

# Run quality checks
ruff check .
mypy .
```

### Test Coverage
- **Total Tests:** 64
- **Passing:** 64 (100%)
- **Coverage:** >90%

---

## 📊 Project Status

### Current Version: 0.1.1

| Metric | Status |
|--------|--------|
| Tests | ✅ 64/64 passing (100%) |
| Linting | ✅ 0 errors |
| Type Checking | ✅ 0 errors |
| Documentation | ✅ Comprehensive |
| CI/CD | ✅ Active |
| Quality Tools | ✅ Integrated |

### Release History

- **v0.1.1** (2026-12-10) - Stable consolidation
- **v0.1.0-gpu** (2026-11-30) - GPU backend support
- **v0.1.0** (2026-11-15) - Initial release

See [Changelog](https://github.com/aliasfoxkde/llm.asm/blob/stable/CHANGELOG.md) for complete history.

---

## 🤝 Contributing

We welcome contributions! Please see [Contributing](Developer-Guide/Contributing) for guidelines.

### Quick Contribution Guide

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Workflow

1. Read [Agent Instructions](https://github.com/aliasfoxkde/llm.asm/blob/stable/docs/instructions/AGENT.md)
2. Read [AI Workflow](https://github.com/aliasfoxkde/llm.asm/blob/stable/docs/instructions/AI-WORKFLOW.md)
3. Check [Task Tracking](Project-Management/Task-Tracking) for available tasks
4. Follow [Engineering Practices](https://github.com/aliasfoxkde/llm.asm/blob/stable/docs/PRACTICES.md)

---

## 🆘 Support

### Getting Help

1. Check the [FAQ](User-Guide/FAQ)
2. Search [existing issues](https://github.com/aliasfoxkde/llm.asm/issues)
3. Start a [discussion](https://github.com/aliasfoxkde/llm.asm/discussions)
4. Create a new [issue](https://github.com/aliasfoxkde/llm.asm/issues/new)

### Reporting Issues

When reporting issues, please include:
- Version number (`./asm-llm --version`)
- Operating system and version
- Hardware specifications
- Steps to reproduce
- Expected behavior
- Actual behavior
- Error messages and logs

---

## 📚 Additional Resources

### External Links
- [Repository](https://github.com/aliasfoxkde/llm.asm)
- [Issues](https://github.com/aliasfoxkde/llm.asm/issues)
- [Discussions](https://github.com/aliasfoxkde/llm.asm/discussions)
- [Releases](https://github.com/aliasfoxkde/llm.asm/releases)

### Related Projects
- [llama.cpp](https://github.com/ggerganov/llama.cpp) - LLM inference in C/C++
- [vLLM](https://github.com/vllm-project/vllm) - Fast and easy-to-use library for LLM inference
- [Basalt](https://github.com/your-org/basalt) - High-performance inference engine

---

## 📄 License

This project is licensed under the terms specified in [LICENSE](https://github.com/aliasfoxkde/llm.asm/blob/stable/LICENSE).

---

## 🙏 Acknowledgments

Thanks to all contributors who have helped make this project possible.

---

## 🗺️ Roadmap

### v0.2.0 (Planned)
- ISO installer for bare metal deployment
- WASM build for web demo
- Windows service with management page
- Linux service with management page

### v0.3.0 (Planned)
- Plugin system
- Extension API
- Auto-update mechanism
- Enhanced monitoring

### v1.0.0 (Future)
- Stable API
- Production ready
- Enterprise features
- Long-term support

See [Roadmap](Project-Management/Roadmap) for detailed roadmap.

---

**Current Version:** 0.1.1  
**Status:** Stable  
**Last Updated:** 2026-12-10

**[⬆ Back to Top](#llmasm-wiki)**
