"""Centralized logging configuration for llm.asm.

This module provides a consistent logging setup across all scripts and modules.
"""

import logging
import sys
from pathlib import Path


def setup_logging(
    name: str = "llm_asm",
    level: int = logging.INFO,
    log_file: Path | None = None,
    format_string: str | None = None,
) -> logging.Logger:
    """Set up logging for a module or script.

    Args:
        name: Logger name (typically __name__ of the module)
        level: Logging level (default: INFO)
        log_file: Optional file path to log to (default: stderr only)
        format_string: Optional custom format string

    Returns:
        Configured logger instance

    Example:
        >>> logger = setup_logging(__name__)
        >>> logger.info("Application started")
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()

    if format_string is None:
        format_string = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    formatter = logging.Formatter(format_string)

    # Console handler (stderr)
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler (optional)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance.

    Args:
        name: Logger name (typically __name__ of the module)

    Returns:
        Logger instance
    """
    return logging.getLogger(name)


# Configure root logger with sensible defaults
_root_logger = logging.getLogger()
_root_logger.setLevel(logging.WARNING)

# Add null handler to prevent "no handlers could be found" warnings
if not _root_logger.handlers:
    _root_logger.addHandler(logging.NullHandler())
