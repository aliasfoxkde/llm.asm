# llm.asm Documentation

**Version:** 0.1.1  
**Status:** Stable  
**Last Updated:** 2026-12-10

---

## 🚀 Quick Start

### Installation

```bash
# Download latest release
wget https://github.com/aliasfoxkde/llm.asm/releases/download/v0.1.1/llm.asm-v0.1.1-binaries.tar.gz

# Extract
tar -xzf llm.asm-v0.1.1-binaries.tar.gz

# Verify
sha256sum -c CHECKSUMS.txt

# Run tests
./test_math

# Run inference
./asm-llm --help
```

### From Source

```bash
# Clone repository
git clone https://github.com/aliasfoxkde/llm.asm.git
cd llm.asm

# Checkout stable branch
git checkout stable

# Build
make

# Run tests
pytest
```

---

## 📚 Documentation Structure

### Core Documentation
- [README.md](README.md) - Project overview and quick start
- [CHANGELOG.md](CHANGELOG.md) - Version history and changes
- [LICENSE](LICENSE) - License information
- [CONTRIBUTING.md](CONTRIBUTING.md) - Contribution guidelines

### User Documentation
- [User Guide](docs/README.md) - Complete user guide
- [Installation Guide](docs/INSTALL.md) - Installation instructions
- [Quick Start](docs/QUICKSTART.md) - Getting started guide
- [FAQ](docs/FAQ.md) - Frequently asked questions

### Developer Documentation
- [Development Guide](docs/DEVELOPMENT.md) - Development setup
- [Architecture](docs/ARCHITECTURE.md) - System architecture
- [API Reference](docs/API.md) - API documentation
- [Testing Guide](docs/TESTING.md) - Testing procedures

### Operations Documentation
- [Deployment Guide](docs/DEPLOYMENT.md) - Deployment instructions
- [Configuration](docs/CONFIGURATION.md) - Configuration guide
- [Monitoring](docs/MONITORING.md) - Monitoring guide
- [Troubleshooting](docs/TROUBLESHOOTING.md) - Troubleshooting guide

### Project Documentation
- [Task Tracking](docs/TASKS.md) - Task index and status
- [Engineering Practices](docs/PRACTICES.md) - Engineering practices
- [Decision Log](docs/planning/decision-log.md) - Architecture decisions
- [Research Notes](docs/research/) - Research and analysis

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

## 🏗️ Architecture

### Components

#### 1. Inference Engine (`01-qwen3-inference/`)
- CPU inference with AVX2 support
- GPU backend with PTX/CUDA
- Quantization support
- Expert residency management

#### 2. Bare Metal OS (`os/`)
- UEFI boot support
- Direct hardware access
- Minimal runtime environment

#### 3. Quality Tools (`tools/`)
- Prototype implementations
- Upstream audit tools
- Session management tools
- Benchmark platform

#### 4. Documentation (`docs/`)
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

## 📖 User Guide

### Basic Usage

```bash
# Run inference
./asm-llm --model model.gguf --prompt "Hello, world!"

# Interactive mode
./asm-llm --model model.gguf --interactive

# Batch processing
./asm-llm --model model.gguf --batch prompts.txt --output results.txt
```

### Configuration

```bash
# Create config file
cat > config.yaml << EOF
model:
  path: model.gguf
  quantization: q4_k
  
inference:
  threads: 4
  context_size: 2048
  
server:
  host: 0.0.0.0
  port: 8080
EOF

# Run with config
./asm-llm --config config.yaml
```

---

## 🔧 Development

### Setting Up Development Environment

```bash
# Clone repository
git clone https://github.com/aliasfoxkde/llm.asm.git
cd llm.asm

# Install dependencies
pip install -r requirements.txt

# Install development dependencies
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install

# Run tests
pytest

# Run quality checks
ruff check .
mypy .
```

### Project Structure

```
llm.asm/
├── 01-qwen3-inference/    # Inference engine
├── os/                     # Bare metal OS
├── tools/                  # Quality tools
├── docs/                   # Documentation
├── tests/                  # Tests
├── Makefile               # Build system
├── pyproject.toml         # Python configuration
└── README.md              # This file
```

---

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

### Quick Contribution Guide

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Workflow

1. Read [docs/instructions/AGENT.md](docs/instructions/AGENT.md)
2. Read [docs/instructions/AI-WORKFLOW.md](docs/instructions/AI-WORKFLOW.md)
3. Check [docs/TASKS.md](docs/TASKS.md) for available tasks
4. Follow [docs/PRACTICES.md](docs/PRACTICES.md) for engineering practices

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

See [CHANGELOG.md](CHANGELOG.md) for complete history.

---

## 📚 Additional Resources

### Documentation
- [User Guide](docs/README.md)
- [Developer Guide](docs/DEVELOPMENT.md)
- [API Reference](docs/API.md)
- [Architecture](docs/ARCHITECTURE.md)

### Project
- [Task Tracking](docs/TASKS.md)
- [Engineering Practices](docs/PRACTICES.md)
- [Decision Log](docs/planning/decision-log.md)
- [Research Notes](docs/research/)

### Community
- [Issues](https://github.com/aliasfoxkde/llm.asm/issues)
- [Discussions](https://github.com/aliasfoxkde/llm.asm/discussions)
- [Releases](https://github.com/aliasfoxkde/llm.asm/releases)

---

## 🆘 Support

### Getting Help

1. Check the [FAQ](docs/FAQ.md)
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

## 📄 License

This project is licensed under the terms specified in [LICENSE](LICENSE).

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

See [RELEASE_PLANNING.md](RELEASE_PLANNING.md) for detailed roadmap.

---

**Current Version:** 0.1.1  
**Status:** Stable  
**Last Updated:** 2026-12-10

**[⬆ Back to Top](#llmasm-documentation)**
