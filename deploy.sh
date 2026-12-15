#!/bin/bash
# Deployment script for benchmark platform
# Builds and optionally pushes Docker images

set -e

IMAGE_NAME="llm-asm-benchmark-platform"
IMAGE_TAG="${1:-latest}"

echo "=== Benchmark Platform Deployment ==="
echo "Image: ${IMAGE_NAME}:${IMAGE_TAG}"
echo ""

# Build image
echo "Building Docker image..."
docker build -t "${IMAGE_NAME}:${IMAGE_TAG}" .

echo ""
echo "✅ Image built successfully"
echo ""

# Test image
echo "Testing image..."
docker run --rm "${IMAGE_NAME}:${IMAGE_TAG}" python3 --version

echo ""
echo "✅ Image test passed"
echo ""

# Optional: push to registry
if [ "$2" == "--push" ]; then
    echo "Pushing to registry..."
    docker push "${IMAGE_NAME}:${IMAGE_TAG}"
    echo "✅ Image pushed"
else
    echo "To push to registry, run: $0 ${IMAGE_TAG} --push"
fi

echo ""
echo "=== Deployment Complete ==="
