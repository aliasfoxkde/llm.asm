#!/usr/bin/env python3
"""Exercise the startup ISA gate with mocked kernel selections and public CLI routes."""

import argparse
import subprocess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--mock-bin", required=True)
    ap.add_argument("--reject-bin", required=True)
    a = ap.parse_args()

    mock = subprocess.run([a.mock_bin], capture_output=True, text=True)
    if mock.returncode:
        raise SystemExit(f"mock startup-gate cases failed: exit {mock.returncode}\n{mock.stderr}")
    print("PASS mocked startup gate (9 cases)")

    rejected = subprocess.run([a.reject_bin], capture_output=True, text=True)
    expected = "error: CPU lacks AVX2/FMA/F16C with OS-enabled AVX state; inference is unavailable"
    if rejected.returncode != 2 or expected not in rejected.stderr:
        raise SystemExit(
            f"unsupported startup failure contract failed: exit {rejected.returncode}\n{rejected.stderr}"
        )
    print("PASS unsupported startup failure message and exit status")

    info = subprocess.run([a.bin, "--cpu-info"], capture_output=True, text=True)
    if info.returncode or "selected_kernel_family=" not in info.stdout:
        raise SystemExit(
            f"supported --cpu-info route failed: exit {info.returncode}\n{info.stdout}\n{info.stderr}"
        )
    help_result = subprocess.run([a.bin, "--help"], capture_output=True, text=True)
    help_text = help_result.stdout + help_result.stderr
    if "--cpu-info" not in help_text:
        raise SystemExit(f"--help does not document --cpu-info:\n{help_text}")
    print("PASS supported public info/help routes")


if __name__ == "__main__":
    main()
