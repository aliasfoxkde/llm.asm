#!/usr/bin/env python3
"""End-to-end parity check for the compile-time SAFE_CPU inference binary."""

import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import test_arch  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", default=os.path.join(ROOT, "build", "asm-llm-safe"))
    args = parser.parse_args()
    binary = os.path.abspath(args.bin)
    build_dir = os.path.join(ROOT, "build")
    os.makedirs(build_dir, exist_ok=True)

    info = subprocess.run([binary, "--cpu-info"], capture_output=True, text=True)
    if info.returncode != 0:
        raise RuntimeError(f"safe binary CPU discovery failed: {info.stderr[-400:]}")
    if "selected_kernel_family=SCALAR_Q8_SAFE" not in info.stdout:
        print("SKIP safe forward test: scalar CPU dispatch is unavailable")
        return 0

    # A compact one-layer Qwen3-shaped model exercises the full CPU forward path while
    # retaining the real Qwen3 vocabulary/EOS IDs expected by the loader.
    test_arch.DIM, test_arch.HIDDEN, test_arch.LAYERS = 64, 128, 1
    test_arch.HEADS, test_arch.KV, test_arch.HD = 2, 1, 32
    with tempfile.TemporaryDirectory(prefix="safe-inference-", dir=build_dir) as temp_dir:
        tokenizer = os.path.join(temp_dir, "tokenizer.json")
        with open(tokenizer, "w", encoding="utf-8") as stream:
            json.dump(
                {
                    "model": {"vocab": {"<unk>": 0}, "merges": [], "unk_token": "<unk>"},
                    "added_tokens": [],
                },
                stream,
            )

        model = test_arch.make(
            temp_dir,
            "tiny-qwen3",
            tokenizer,
            151669,
            tied=True,
            qk=True,
            ternary=False,
            yarn=True,
            seed=11,
        )
        token_ids = [1, 2, 3]
        expected, _ = test_arch.ref_logits(model, token_ids)
        actual, _ = test_arch.run_bin(
            binary, model, token_ids, os.path.join(temp_dir, "safe-logits.bin")
        )
        cosine = float(expected @ actual / (np.linalg.norm(expected) * np.linalg.norm(actual)))
        max_abs = float(np.max(np.abs(expected - actual)))
        top1 = int(expected.argmax()) == int(actual.argmax())
        print(
            f"SAFE_CPU synthetic Qwen3: cosine={cosine:.9f}, "
            f"max_abs={max_abs:.8g}, top1={'PASS' if top1 else 'FAIL'}, "
            "threads=4, one layer, Q8_0, FP16 scales, YaRN"
        )
        if not np.isfinite(cosine) or cosine < 0.99999 or max_abs > 1e-3 or not top1:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
