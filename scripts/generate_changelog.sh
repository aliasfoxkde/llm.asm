#!/bin/bash
set -e

# Generate changelog script
# Usage: ./scripts/generate_changelog.sh [from_tag] [to_tag]

FROM_TAG=${1:-}
TO_TAG=${2:-HEAD}

if [ -z "$FROM_TAG" ]; then
    # Get the last tag
    FROM_TAG=$(git describe --tags --abbrev=0 HEAD^ 2>/dev/null || echo "")
fi

if [ -z "$FROM_TAG" ]; then
    echo "No previous tag found. Generating changelog from beginning."
    COMMIT_RANGE="$TO_TAG"
else
    COMMIT_RANGE="$FROM_TAG..$TO_TAG"
fi

echo "Generating changelog for $COMMIT_RANGE"
echo ""

# Generate changelog
cat > CHANGELOG_NEW.md << 'EOF'
# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
EOF

# Get commits since last tag
git log $COMMIT_RANGE --pretty=format:"%s" --no-merges | while read -r line; do
    # Categorize commits
    if [[ $line == feat* ]]; then
        echo "- $line" >> CHANGELOG_NEW.md
    elif [[ $line == fix* ]]; then
        echo "- $line" >> CHANGELOG_NEW.md
    elif [[ $line == docs* ]]; then
        echo "- $line" >> CHANGELOG_NEW.md
    elif [[ $line == test* ]]; then
        echo "- $line" >> CHANGELOG_NEW.md
    elif [[ $line == ci* ]]; then
        echo "- $line" >> CHANGELOG_NEW.md
    elif [[ $line == chore* ]]; then
        echo "- $line" >> CHANGELOG_NEW.md
    else
        echo "- $line" >> CHANGELOG_NEW.md
    fi
done

echo "" >> CHANGELOG_NEW.md
echo "---" >> CHANGELOG_NEW.md
echo "" >> CHANGELOG_NEW.md
echo "Generated on $(date +%Y-%m-%d)" >> CHANGELOG_NEW.md

echo "Changelog generated: CHANGELOG_NEW.md"
echo "Review and merge with CHANGELOG.md if needed."
