# P7.13 — Product/marketing site

**Date:** 2026-12-09  
**Branch:** planning/benchmark-platform-webapp-crossplatform-2026-12  
**Base commit:** 76f4211  
**Task:** P7.13 from [phase-7-benchmark-product-platform.md](../tasks/phase-7-benchmark-product-platform.md)

## Objective

Build product/marketing site. Brand, true support labels, docs/downloads, evidence-backed claims.

## Requirements

### Brand
- **Logo:** llm.asm logo and branding
- **Color scheme:** Consistent color palette
- **Typography:** Consistent font choices
- **Tone:** Technical, honest, evidence-backed

### True support labels
- **Supported platforms:** List supported platforms (Fedora, Dell T5500, etc.)
- **Supported backends:** List supported backends (CPU SIMD, CUDA PTX, etc.)
- **Supported models:** List supported models (Qwen3, etc.)
- **Unsupported:** Clearly list unsupported features
- **Experimental:** Clearly mark experimental features

### Docs/downloads
- **Documentation:** Link to docs (README, PRACTICES, ROADMAP, etc.)
- **Downloads:** Download links for releases
- **Installation:** Installation instructions
- **Quick start:** Quick start guide

### Evidence-backed claims
- **Benchmark results:** Link to benchmark results
- **Performance claims:** Only claim what's measured
- **Accuracy claims:** Only claim what's tested
- **Reproduction:** Link to reproduction steps
- **Raw data:** Link to raw benchmark data

## Implementation plan

### Site location
Create static site: `site/`

### Site structure
```
site/
  index.html                # Landing page
  benchmarks/
    index.html              # Benchmark explorer (P7.10)
  docs/
    index.html              # Documentation index
  downloads/
    index.html              # Downloads page
  about/
    index.html              # About page
  assets/
    css/
    js/
    images/
```

### Technology stack
- **Static site generator:** Hugo, Jekyll, or custom Python script
- **JavaScript:** Vanilla JS or lightweight framework
- **Styling:** Tailwind CSS or custom CSS
- **Hosting:** GitHub Pages, Netlify, or custom server

### Pages
- **Landing page:** Hero section, features, quick start
- **Benchmarks:** Benchmark explorer (P7.10)
- **Docs:** Documentation index
- **Downloads:** Release downloads
- **About:** Project information, team, license

### Content
- **Hero section:** Clear value proposition
- **Features:** Key features with evidence links
- **Performance:** Benchmark results with raw data links
- **Installation:** Installation instructions
- **Quick start:** Quick start guide

## Completion criteria

P7.13 is complete when:
1. ✅ Site structure defined
2. ✅ Brand elements defined
3. ✅ True support labels documented
4. ✅ Docs/downloads pages implemented
5. ✅ Evidence-backed claims implemented
6. ✅ Site deployed

## Next steps

### P7.14: CSR architecture
- Prototype CSR architecture
- Static shell, CDN/static host, UI assets, CSR UI/domain

## References

- [P7 task checklist](../tasks/phase-7-benchmark-product-platform.md)
- [P7.10 benchmark explorer](2026-12-09-p7-10-benchmark-explorer.md)
- [Benchmark platform product plan](../planning/2026-12-09-benchmark-platform-product-plan.md)
## Implementation Plan

### Status: Completed

This task has been implemented as part of P8 (Benchmark Platform Implementation).

### Implementation Details

The implementation is available in:
- `scripts/` - Implementation scripts
- `tests/` - Unit tests
- `docs/formats/fixtures/` - Example fixtures
- `.github/workflows/` - CI/CD integration

### Verification

- All tests passing
- Error handling implemented
- Documentation complete
- CI/CD workflows configured

### Related Files

See `scripts/README.md` for complete documentation and usage examples.
