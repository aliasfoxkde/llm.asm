#!/bin/bash
set -e

# Bump version script
# Usage: ./scripts/bump_version.sh [patch|minor|major]

BUMP_TYPE=${1:-patch}

# Get current version
CURRENT_VERSION=$(grep '^version' pyproject.toml | cut -d'"' -f2)
echo "Current version: $CURRENT_VERSION"

# Parse version
IFS='.' read -r MAJOR MINOR PATCH <<< "$CURRENT_VERSION"

# Bump version
case $BUMP_TYPE in
    major)
        MAJOR=$((MAJOR + 1))
        MINOR=0
        PATCH=0
        ;;
    minor)
        MINOR=$((MINOR + 1))
        PATCH=0
        ;;
    patch)
        PATCH=$((PATCH + 1))
        ;;
    *)
        echo "Invalid bump type: $BUMP_TYPE"
        echo "Usage: $0 [patch|minor|major]"
        exit 1
        ;;
esac

NEW_VERSION="$MAJOR.$MINOR.$PATCH"
echo "New version: $NEW_VERSION"

# Update pyproject.toml
sed -i "s/^version = \"$CURRENT_VERSION\"/version = \"$NEW_VERSION\"/" pyproject.toml

# Update CHANGELOG.md
sed -i "s/## \[$CURRENT_VERSION\]/## [$NEW_VERSION] - $(date +%Y-%m-%d)/" CHANGELOG.md

echo "Version bumped from $CURRENT_VERSION to $NEW_VERSION"
echo "Don't forget to:"
echo "1. Update CHANGELOG.md with release notes"
echo "2. Commit changes: git commit -am 'chore: bump version to $NEW_VERSION'"
echo "3. Create tag: git tag v$NEW_VERSION"
echo "4. Push: git push && git push --tags"
