#!/usr/bin/env python3
"""Capture and validate the llm.asm binary's startup CPU dispatch report."""

from __future__ import annotations

import pathlib
import subprocess


REQUIRED_FEATURES = {
    "SSE4.2",
    "AVX",
    "AVX2",
    "FMA",
    "F16C",
    "OSXSAVE",
    "AVX_STATE",
    "AVX2_USABLE",
}
SUPPORTED_KERNEL_FAMILIES = {"AVX2_Q8", "SCALAR_Q8_SAFE"}


class CpuDispatchReportError(RuntimeError):
    """Raised when a binary cannot provide a recognized CPU dispatch report."""


def parse_cpu_dispatch_report(raw: str) -> dict:
    """Parse the text emitted by `llm.asm --cpu-info`; reject incomplete reports."""
    fields: dict[str, str] = {}
    feature_text = None
    for line in raw.splitlines():
        if line.startswith("features:"):
            if feature_text is not None:
                raise CpuDispatchReportError("duplicate features line")
            feature_text = line[len("features:") :].strip()
            continue
        if "=" not in line:
            raise CpuDispatchReportError(f"unrecognized CPU info line: {line!r}")
        key, value = line.split("=", 1)
        if key in fields or not value:
            raise CpuDispatchReportError(f"duplicate or empty CPU info field: {key!r}")
        fields[key] = value

    if not {"vendor", "family", "model", "selected_kernel_family"} <= fields.keys():
        raise CpuDispatchReportError("CPU info report is missing required fields")
    if not fields["vendor"].strip():
        raise CpuDispatchReportError("CPU vendor is empty")
    try:
        family, model = int(fields["family"]), int(fields["model"])
    except ValueError as exc:
        raise CpuDispatchReportError("CPU family and model must be integers") from exc
    if family < 0 or model < 0:
        raise CpuDispatchReportError("CPU family and model must be non-negative")
    if feature_text is None:
        raise CpuDispatchReportError("CPU info report has no features line")

    features = {}
    for item in feature_text.split():
        if "=" not in item:
            raise CpuDispatchReportError(f"malformed CPU feature: {item!r}")
        key, value = item.split("=", 1)
        if key in features or value not in {"0", "1"}:
            raise CpuDispatchReportError(f"duplicate or invalid CPU feature: {item!r}")
        features[key] = value == "1"
    if not REQUIRED_FEATURES <= features.keys():
        missing = sorted(REQUIRED_FEATURES - features.keys())
        raise CpuDispatchReportError(f"CPU info report is missing features: {', '.join(missing)}")

    kernel_family = fields["selected_kernel_family"]
    if kernel_family not in SUPPORTED_KERNEL_FAMILIES:
        raise CpuDispatchReportError(f"unsupported startup kernel family: {kernel_family}")
    if kernel_family == "SCALAR_Q8_SAFE" and fields.get("execution_backend") not in {
        None,
        "SCALAR_SAFE (baseline CPU fallback)",
    }:
        raise CpuDispatchReportError("SAFE_CPU report has an unexpected execution backend")
    return {
        "vendor": fields["vendor"],
        "family": family,
        "model": model,
        "features": features,
        "selected_kernel_family": kernel_family,
        "execution_backend": fields.get("execution_backend"),
        "raw_output": raw,
    }


def collect_cpu_dispatch_report(binary: str | pathlib.Path) -> dict:
    """Run the binary's lightweight CPU-only info route and return parsed output."""
    try:
        result = subprocess.run(
            [str(binary), "--cpu-info"], capture_output=True, text=True, check=False, timeout=15
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CpuDispatchReportError(f"unable to run --cpu-info: {exc}") from exc
    if result.returncode:
        raise CpuDispatchReportError(
            f"--cpu-info exited {result.returncode}: {result.stderr[-1000:]}"
        )
    report = parse_cpu_dispatch_report(result.stdout)
    if result.stderr.strip():
        report["stderr"] = result.stderr
    return report
