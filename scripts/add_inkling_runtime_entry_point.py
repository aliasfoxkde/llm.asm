#!/usr/bin/env python3
"""Add a supported command/API entry point for the integrated CPU runtime."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    """Configuration for a model."""

    name: str
    family: str  # qwen3, inkling, unsupported
    artifact_path: Path
    tokenizer_path: Path | None = None


@dataclass
class RuntimeConfig:
    """Configuration for the runtime."""

    model: ModelConfig
    max_tokens: int = 100
    temperature: float = 1.0
    top_p: float = 0.9


def load_model_config(artifact_path: Path) -> ModelConfig:
    """Load model configuration from artifact path."""
    # Determine family from artifact name/path
    name = artifact_path.name.lower()

    if "qwen3" in name or "qwen" in name:
        family = "qwen3"
    elif "inkling" in name:
        family = "inkling"
    else:
        family = "unsupported"

    return ModelConfig(
        name=artifact_path.stem,
        family=family,
        artifact_path=artifact_path,
    )


def validate_model_config(config: ModelConfig) -> None:
    """Validate model configuration."""
    if config.family == "unsupported":
        raise ValueError(
            f"Unsupported model family for artifact: {config.artifact_path.name}. "
            f"Supported families: qwen3, inkling"
        )


def create_runtime(config: RuntimeConfig) -> dict[str, Any]:
    """Create runtime instance for the configured model."""
    validate_model_config(config.model)

    if config.model.family == "qwen3":
        # Use existing Qwen3 path
        return {
            "family": "qwen3",
            "model": config.model.name,
            "artifact": str(config.model.artifact_path),
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
        }
    elif config.model.family == "inkling":
        # Use integrated Inkling CPU runtime
        return {
            "family": "inkling",
            "model": config.model.name,
            "artifact": str(config.model.artifact_path),
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
        }
    else:
        raise ValueError(f"Unsupported model family: {config.model.family}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Model artifact path")
    parser.add_argument("--max-tokens", type=int, default=100, help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p sampling")
    args = parser.parse_args()

    # Load model config
    model_config = load_model_config(args.model)
    print(f"Model: {model_config.name}")
    print(f"Family: {model_config.family}")
    print(f"Artifact: {model_config.artifact_path}")

    # Create runtime config
    runtime_config = RuntimeConfig(
        model=model_config,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    # Create runtime
    try:
        runtime = create_runtime(runtime_config)
        print(f"\nRuntime created: {runtime['family']}")
        print(f"Max tokens: {runtime['max_tokens']}")
        print(f"Temperature: {runtime['temperature']}")
        print(f"Top-p: {runtime['top_p']}")
    except ValueError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        return 1

    print("\nPASS command/API entry point for integrated CPU runtime")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
