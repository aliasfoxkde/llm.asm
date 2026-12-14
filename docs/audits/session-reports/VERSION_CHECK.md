# Version Consistency Check

**Date:** 2026-12-10
**Version:** 0.1.1

## Version Sources

| Source | Version | Status |
|--------|---------|--------|
| Git tag | v0.1.1 | ✅ |
| CHANGELOG.md | 0.1.1 | ✅ |
| pyproject.toml | 0.1.1 | ✅ |
| Release metadata | 0.1.1 | ✅ |
| GitHub release | v0.1.1 | ✅ |
| Release assets | v0.1.1 | ✅ |

## Verification Commands

```bash
# Check git tag
git describe --tags --abbrev=0

# Check CHANGELOG
head -5 CHANGELOG.md | grep -E "^## \["

# Check pyproject.toml
grep "^version" pyproject.toml

# Check release metadata
cat release/v0.1.1/RELEASE_METADATA.json | jq -r '.release.version'

# Check GitHub release
gh release view v0.1.1 --repo aliasfoxkde/llm.asm --json tagName --jq '.tagName'

# Check release assets
gh release view v0.1.1 --repo aliasfoxkde/llm.asm --json assets --jq '.assets[].name'
```

## Result

✅ **All version sources are consistent at v0.1.1**

## Version Numbering Policy

- **Current:** 0.1.x (pre-1.0 development)
- **Next minor:** 0.2.0 (ISO, WASM, services)
- **Next minor:** 0.3.0 (plugins, extensions)
- **Future major:** 1.0.0 (stable API, production ready)

## Release Cadence

- **Patch releases:** As needed (bug fixes)
- **Minor releases:** Monthly (new features)
- **Major releases:** When API stable

---

**Status:** ✅ Consistent
**Last Verified:** 2026-12-10
