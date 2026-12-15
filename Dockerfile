# Benchmark Platform Dockerfile
# For running benchmark tools and generating datasets

FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Copy scripts and tests
COPY scripts/ /app/scripts/
COPY tests/ /app/tests/
COPY docs/formats/ /app/docs/formats/

# Install dependencies (none needed - stdlib only)
# Just ensure pytest is available for testing
RUN pip install --no-cache-dir pytest

# Make scripts executable
RUN chmod +x /app/scripts/*.py

# Set Python path
ENV PYTHONPATH=/app/scripts:$PYTHONPATH

# Default command: show help
CMD ["python3", "/app/scripts/run_benchmark_workflow.py"]
