# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Planned
- ISO installer build for bare metal deployment
- WASM build for web demo (CSR-first architecture)
- Windows service build with management page
- Linux service build with management page
- Automated release pipeline

## [0.1.1] - 2026-12-10

### Added
- Quality tools integration (ruff, mypy, pre-commit)
- CI/CD pipeline (GitHub Actions)
- Comprehensive documentation (20+ documents)
- Release binaries:
  - `asm-llm` (25K) - Main inference engine (ELF 64-bit, statically linked)
  - `asm-llm-os.elf` (29K) - Bare metal OS image (ELF 32-bit, statically linked)
  - `test_math` (8.5K) - Math test binary (ELF 64-bit, statically linked)
- Binary archive: `llm.asm-v0.1.1-binaries.tar.gz` (31K)
- Release metadata: `RELEASE_METADATA.json` (2.3K)
- SHA256 checksums: `CHECKSUMS.txt` (276B)

### Improved
- Fixed 238 linting issues across codebase
- Fixed test infrastructure (duplicate test file naming)
- All 64 tests passing (100%)
- Comprehensive audit completed
- Engineering practices documented
- Decision logs added
- Research notes added
- Task tracking improved

### Documentation
- Updated engineering practices (`docs/PRACTICES.md`)
- Added decision logs (`docs/planning/decision-log.md`)
- Added research notes (`docs/research/`)
- Added task tracking (`docs/tasks/`)
- Added user guides (`docs/README.md`)

### Quality
- 64/64 tests passing (100%)
- 0 linting errors (ruff)
- 0 type errors (mypy)
- Pre-commit hooks configured
- GitHub Actions CI/CD pipeline active

## [0.1.0-gpu] - 2026-11-30

### Added
- NVIDIA GPU backend support
- PTX/CUDA integration
- GPU inference acceleration
- Multi-GPU support
- Expert residency management
- Quantization support (Q4_K, Q8_0, etc.)

### Improved
- CPU inference optimization
- Memory management improvements
- Performance benchmarks
- Documentation updates

### Documentation
- GPU backend guide
- Performance benchmarks
- Hardware compatibility matrix
- Troubleshooting guide

## [0.1.0] - 2026-11-15

### Added
- Initial release
- CPU inference engine
- Qwen3 model support
- Basic quantization support
- Documentation

### Features
- CPU inference with AVX2 support
- Model loading and inference
- Basic API
- Documentation

---

## Release Types

### Major (X.0.0)
- Breaking changes
- Major new features
- Significant architecture changes

### Minor (0.X.0)
- New features (backward compatible)
- Significant improvements
- New documentation

### Patch (0.0.X)
- Bug fixes
- Minor improvements
- Documentation updates

---

## Links

- [Repository](https://github.com/aliasfoxkde/llm.asm)
- [Issues](https://github.com/aliasfoxkde/llm.asm/issues)
- [Releases](https://github.com/aliasfoxkde/llm.asm/releases)
- [Documentation](https://github.com/aliasfoxkde/llm.asm/tree/stable/docs)

---

**Current Version:** 0.1.1  
**Release Date:** 2026-12-10  
**Status:** Stable
