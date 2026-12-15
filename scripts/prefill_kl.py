#!/usr/bin/env python3
"""Accuracy of the batched GPU prefill: KL(reference || binary) and top-1 agreement of the
last-position logits for wikitext prompts of several lengths, against a reference binary
(default build/asm-llm-ref, the FP32-activation CPU build).

  python scripts/prefill_kl.py --bins asm-llm-gpu,asm-llm-gpu-p32 --n 16
"""

import argparse
import os
import subprocess
import tempfile

import numpy as np
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def lsm(x):
    x = x.astype(np.float64)
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bins", default="asm-llm-gpu")
    ap.add_argument("--ref", default="asm-llm-ref")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "tb17-q8_0-yarn.asmbin"))
    ap.add_argument(
        "--tokenizer", default=os.path.join(ROOT, "models", "tb17-q2", "tokenizer.json")
    )
    ap.add_argument(
        "--text",
        default=os.path.join(ROOT, "..", "eval", "data", "wikitext-2-raw", "wiki.test.raw"),
    )
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--lens", default="96,200,333,512")
    a = ap.parse_args()
    ids = Tokenizer.from_file(a.tokenizer).encode(open(a.text).read()).ids
    lens = [int(x) for x in a.lens.split(",")]
    bins = a.bins.split(",")
    kl = {b: [] for b in bins}  # type: ignore[var-annotated]
    top = {b: [] for b in bins}  # type: ignore[var-annotated]
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as td:
        for i in range(a.n):
            L = lens[i % len(lens)]
            s = int(rng.integers(0, len(ids) - L))
            csv = ",".join(map(str, ids[s : s + L]))
            out = {}
            for b in [a.ref, *bins]:
                f = os.path.join(td, b + ".bin")
                subprocess.run(
                    [
                        os.path.join(ROOT, "build", b),
                        "-m",
                        a.model,
                        "--raw",
                        "--tokens",
                        csv,
                        "-n",
                        "1",
                        "-c",
                        "4096",
                        "--dump-logits",
                        f,
                    ],
                    capture_output=True,
                    check=True,
                )
                out[b] = lsm(np.fromfile(f, np.float32))
            R = out[a.ref]
            for b in bins:
                kl[b].append(float((np.exp(R) * (R - out[b])).sum()))
                top[b].append(int(R.argmax() == out[b].argmax()))
                if not top[b][-1]:
                    r2 = np.sort(R)[-2:]
                    print(
                        f"  {b}: top-1 {out[b].argmax()} vs ref {R.argmax()} (ref logprobs of the two: "
                        f"{R[R.argmax()]:.3f} / {R[out[b].argmax()]:.3f}, ref top-2 gap {r2[1] - r2[0]:.3f})"
                    )
            print(
                f"[{i + 1}/{a.n}] L={L} " + " ".join(f"{b}: KL={kl[b][-1]:.2e}" for b in bins),
                flush=True,
            )
    for b in bins:
        print(
            f"{b:20s} mean KL {np.mean(kl[b]):.3e}  median {np.median(kl[b]):.3e}  top1 {np.mean(top[b]):.3f}"
        )


if __name__ == "__main__":
    main()
