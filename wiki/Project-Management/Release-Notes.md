# Release Notes

**Version:** 0.1.1 | **Last Updated:** 2026-12-10

## Version 0.1.1 (2026-12-10)

### Overview

This release fixes the version mismatch in release assets and adds comprehensive documentation.

### Bug Fixes

- ✅ Fixed release asset version mismatch (v1.0.0 → v0.1.1)
- ✅ Rebuilt release archive with correct naming
- ✅ Updated metadata to version 0.1.1
- ✅ Regenerated checksums

### Documentation

- ✅ Added comprehensive wiki structure
- ✅ Created User-Guide pages (Basic-Usage, Configuration, Model-Management, Inference, Troubleshooting, FAQ)
- ✅ Created Developer-Guide pages (Development-Setup, Architecture, API-Reference, Testing, Contributing, Code-Style)
- ✅ Created Operations-Guide pages (Deployment, Configuration, Monitoring, Maintenance, Security)
- ✅ Added CONTRIBUTING.md
- ✅ Added DEVELOPMENT.md
- ✅ Added GAP_ANALYSIS.md
- ✅ Added VERSION_CHECK.md

### Infrastructure

- ✅ Added pytest test structure
- ✅ Added quality workflow (.github/workflows/quality.yml)
- ✅ Added pre-commit configuration
- ✅ Added pyproject.toml with project metadata
- ✅ Added requirements.txt and requirements-dev.txt

### Assets

- `CHECKSUMS.txt` - SHA256 checksums for all binaries
- `llm.asm-v0.1.1-binaries.tar.gz` - Compiled binaries
- `RELEASE_METADATA.json` - Release metadata

### Upgrade Instructions

```bash
# Download new release
wget https://github.com/aliasfoxkde/llm.asm/releases/download/v0.1.1/llm.asm-v0.1.1-binaries.tar.gz

# Extract
tar -xzf llm.asm-v0.1.1-binaries.tar.gz

# Verify checksums
sha256sum -c CHECKSUMS.txt

# Replace old binaries
sudo cp asm-llm /usr/local/bin/
sudo cp asm-llm-server /usr/local/bin/
```

## Version 0.1.0 (2026-12-09)

### Overview

Initial release of llm.asm with CPU and GPU inference support.

### Features

- ✅ CPU inference with Qwen3 models
- ✅ GPU inference with NVIDIA GPUs
- ✅ Quantization support (Q4_K_M, Q8_0)
- ✅ OpenAI-compatible API server
- ✅ Basic testing infrastructure

### Known Issues

- Release assets were named with v1.0.0 instead of v0.1.0 (fixed in 0.1.1)
- Documentation incomplete
- Test coverage low

## Version 0.0.1 (2026-12-08)

### Overview

Initial development release.

### Features

- ✅ Basic CPU inference
- ✅ Model loading
- ✅ Tokenizer support

### Limitations

- No GPU support
- No quantization
- No API server
- Minimal documentation

## Release Process

### Version Numbering

We follow [Semantic Versioning](https://semver.org/):

- **MAJOR** version for incompatible API changes
- **MINOR** version for added functionality in a backward-compatible manner
- **PATCH** version for backward-compatible bug fixes

### Release Checklist

1. [ ] Update version in `pyproject.toml`
2. [ ] Update `CHANGELOG.md`
3. [ ] Create release branch
4. [ ] Run tests
5. [ ] Build binaries
6. [ ] Create release archive
7. [ ] Generate checksums
8. [ ] Create GitHub release
9. [ ] Upload assets
10. [ ] Announce release

### Release Artifacts

Each release includes:

- `CHECKSUMS.txt` - SHA256 checksums
- `llm.asm-v{VERSION}-binaries.tar.gz` - Compiled binaries
- `RELEASE_METADATA.json` - Release metadata

### Asset Naming

Assets must be named with the correct version:

```
llm.asm-v0.1.1-binaries.tar.gz
```

Not:

```
llm.asm-v1.0.0-binaries.tar.gz  # Wrong!
```

## Support

### Getting Help

- [GitHub Issues](https://github.com/aliasfoxkde/llm.asm/issues)
- [GitHub Discussions](https://github.com/aliasfoxkde/llm.asm/discussions)
- [Documentation](../Home.md)

### Reporting Bugs

1. Check if the bug has already been reported
2. Create a new issue with:
   - Clear description
   - Steps to reproduce
   - Expected behavior
   - Actual behavior
   - Environment details

### Requesting Features

1. Check if the feature has already been requested
2. Create a new issue with:
   - Clear description
   - Use case
   - Proposed implementation

## Resources

- [Roadmap](Roadmap.md)
- [Changelog](https://github.com/aliasfoxkde/llm.asm/blob/main/CHANGELOG.md)
- [Contributing](../Developer-Guide/Contributing.md)

---

**[← Back to Wiki Home](../Home.md)** | **[← Previous: Roadmap](Roadmap.md)** | **[Next: Task Tracking →](Task-Tracking.md)**
