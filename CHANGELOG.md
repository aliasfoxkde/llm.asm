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

## [0.2.0] - 2026-12-22

### Added
- **Single-agent session coordinator** (`scripts/session/`, 25 modules): deterministic
  single-session coordination foundation (SA0-SA2) — append-only event ledger, monotonic
  revision control, idempotent operation deduplication, queue bounds, transaction manager,
  checkpoint/restore with manifest checksum verification, and incremental prompt/token ledger.
  147 dedicated tests.
- **Phase 7 Inkling runtime integration** (59 commits): end-to-end CPU runtime — consolidated
  IQ3_S model execution contract, bounded tensor-view/mapping lifetime APIs, recurrent/loop
  execution with cache-state mutation, autoregressive decode, exact prompt/template contract,
  end-to-end logits and greedy-token parity, and CPU performance baselines.
- **Model manifest v1**: JSON schema, validation fixtures (valid + 4 invalid classes), and
  checksum/identity verification.
- **Qwen4 model analysis** (Q-01..Q-08): frozen model manifest, tensor inventory, MoE
  router/top-k/shared-expert mapping, Gated DeltaNet state path, Engram/PLE lookup semantics,
  and text-only logits reference baseline.
- **Phase 0 baseline inventory**: source/hardware/model baseline, CLI→server→engine→loader→
  forward→KV→sampler→output protocol map, tensor quant types and kernel dispatch inventory.
- **Benchmark explorer, marketing site, CSR shell, pairing, WebOS contract and WASM harness**
  prototypes (P7).
- **Upstream lineage analysis**: read-only Git lineage analyzer, vLLM and llama.cpp algorithmic
  deep-dives, backend compatibility matrix.
- **Recorded-telemetry runtime dashboard** (P5.9).

### Improved
- Test suite expanded from 64 to 2,809 passing tests (plus 28 skipped, GPU-gated) across
  532 test files; session suite 147 tests; prototype suite 76 tests.
- Strict linting, type checking, and pre-commit hooks extended across the new modules.
- Phase-based task checklists, evidence links, and decision logs maintained throughout.

### Documentation
- Session design/contract/roadmap/audit documents (`docs/sessions/`).
- Upstream research deep-dives and progress reports (`docs/upstream/`).
- Phase task checklists with acceptance evidence (`docs/tasks/`).

### Quality
- 2,809/2,809 non-GPU tests passing; 0 failures.
- Full build (`make all`) verified.
- CI/CD pipeline (GitHub Actions) active across 14 workflows.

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

**Current Version:** 0.2.0
**Release Date:** 2026-12-22
**Status:** Stable
