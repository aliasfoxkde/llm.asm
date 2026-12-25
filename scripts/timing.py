"""Standardized timing utilities for llm.asm.

This module provides consistent timing functions across the codebase.
"""

import time
from collections.abc import Generator
from contextlib import contextmanager


@contextmanager
def timer() -> Generator[dict[str, float], None, None]:
    """Context manager for timing code blocks.

    Yields:
        Dictionary that will contain 'elapsed' key with elapsed time in seconds

    Example:
        >>> with timer() as t:
        ...     time.sleep(1)
        >>> print(f"Elapsed: {t['elapsed']:.2f}s")
    """
    result = {"elapsed": 0.0}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["elapsed"] = time.perf_counter() - start


def now() -> float:
    """Get current time as float seconds since epoch.

    Returns:
        Current time in seconds since epoch
    """
    return time.time()


def monotonic() -> float:
    """Get monotonic time for measuring intervals.

    Returns:
        Monotonic time in seconds
    """
    return time.perf_counter()


def sleep(seconds: float) -> None:
    """Sleep for specified seconds.

    Args:
        seconds: Number of seconds to sleep
    """
    time.sleep(seconds)


class Stopwatch:
    """Simple stopwatch for measuring elapsed time."""

    def __init__(self) -> None:
        """Initialize stopwatch."""
        self._start_time: float | None = None
        self._elapsed: float = 0.0

    def start(self) -> None:
        """Start the stopwatch."""
        self._start_time = time.perf_counter()

    def stop(self) -> float:
        """Stop the stopwatch and return elapsed time.

        Returns:
            Elapsed time in seconds
        """
        if self._start_time is None:
            raise RuntimeError("Stopwatch not started")
        self._elapsed = time.perf_counter() - self._start_time
        self._start_time = None
        return self._elapsed

    def reset(self) -> None:
        """Reset the stopwatch."""
        self._start_time = None
        self._elapsed = 0.0

    @property
    def elapsed(self) -> float:
        """Get elapsed time without stopping.

        Returns:
            Elapsed time in seconds
        """
        if self._start_time is None:
            return self._elapsed
        return time.perf_counter() - self._start_time

    @property
    def is_running(self) -> bool:
        """Check if stopwatch is running.

        Returns:
            True if running, False otherwise
        """
        return self._start_time is not None
