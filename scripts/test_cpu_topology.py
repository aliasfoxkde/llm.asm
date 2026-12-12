#!/usr/bin/env python3
"""Check that Fedora hybrid P/E cores expose the same selected CPU kernel."""

import argparse
import re
import subprocess


def report(binary, cpu):
    result = subprocess.run(
        ["taskset", "-c", str(cpu), binary, "--cpu-info"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode:
        raise SystemExit(f"CPU {cpu} --cpu-info failed: {result.returncode}\n{result.stderr}")
    fields = dict(re.findall(r"([A-Za-z0-9_.]+)=([A-Za-z0-9_]+)", result.stdout))
    needed = ("SSE4.2", "AVX", "AVX2", "FMA", "F16C", "OSXSAVE", "AVX_STATE", "AVX2_USABLE")
    missing = [x for x in needed if x not in fields]
    if missing:
        raise SystemExit(f"CPU {cpu} inventory missing fields {missing}:\n{result.stdout}")
    return fields


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--p-cpu", type=int, required=True)
    ap.add_argument("--e-cpu", type=int, required=True)
    a = ap.parse_args()
    p = report(a.bin, a.p_cpu)
    e = report(a.bin, a.e_cpu)
    fields = ("SSE4.2", "AVX", "AVX2", "FMA", "F16C", "OSXSAVE", "AVX_STATE", "AVX2_USABLE")
    mismatches = {k: (p[k], e[k]) for k in fields if p[k] != e[k]}
    if mismatches:
        raise SystemExit(f"hybrid P/E feature mismatch: {mismatches}")
    if p.get("selected_kernel_family") != "AVX2_Q8" or e.get("selected_kernel_family") != "AVX2_Q8":
        raise SystemExit(
            f"expected AVX2_Q8 on both core types; P={p.get('selected_kernel_family')} E={e.get('selected_kernel_family')}"
        )
    print(
        f"PASS hybrid core dispatch: P CPU {a.p_cpu} and E CPU {a.e_cpu} both select AVX2_Q8 with matching ISA flags"
    )


if __name__ == "__main__":
    main()
