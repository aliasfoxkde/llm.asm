#!/bin/bash
set -e

# Code quality report script
# Usage: ./scripts/code_quality_report.sh

echo "=== Code Quality Report ==="
echo ""

echo "=== Complexity Analysis ==="
radon cc . -a -s || echo "radon not installed"
echo ""

echo "=== Maintainability Index ==="
radon mi . -s || echo "radon not installed"
echo ""

echo "=== Linting ==="
pylint --output-format=text . || echo "pylint not installed"
echo ""

echo "=== Dead Code Detection ==="
vulture . --min-confidence 80% || echo "vulture not installed"
echo ""

echo "=== Report Complete ==="
