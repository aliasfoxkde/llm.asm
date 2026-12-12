#!/usr/bin/env python3
"""Test mocked CPUID/XCR0 decoding and the live --cpu-info CLI."""

import argparse
import re
import subprocess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True, help="CPU inference executable")
    ap.add_argument("--mock-bin", required=True, help="mocked CPUID decoder unit executable")
    a = ap.parse_args()

    mock = subprocess.run([a.mock_bin], capture_output=True, text=True)
    if mock.returncode:
        raise SystemExit(f"mock CPUID/XCR0 cases failed: exit {mock.returncode}\n{mock.stderr}")
    print("PASS mocked CPUID/XCR0 decoding (9 cases)")

    live = subprocess.run([a.bin, "--cpu-info"], capture_output=True, text=True)
    if live.returncode:
        raise SystemExit(f"--cpu-info failed: exit {live.returncode}\n{live.stderr}")
    out = live.stdout
    for field in (
        "vendor=",
        "family=",
        "model=",
        "SSE4.2=",
        "AVX2=",
        "FMA=",
        "F16C=",
        "OSXSAVE=",
        "AVX_STATE=",
        "AVX2_USABLE=",
        "selected_kernel_family=",
    ):
        if field not in out:
            raise SystemExit(f"--cpu-info omitted {field!r}:\n{out}")
    if not re.search(r"family=\d+", out) or not re.search(r"model=\d+", out):
        raise SystemExit(f"--cpu-info returned invalid family/model:\n{out}")
    if not re.search(r"vendor=\w+", out) or not re.search(
        r"selected_kernel_family=(AVX2_Q8|unsupported)", out
    ):
        raise SystemExit(f"--cpu-info returned invalid vendor/kernel family:\n{out}")
    print("PASS live CPU inventory CLI")
    print(out, end="")


if __name__ == "__main__":
    main()
