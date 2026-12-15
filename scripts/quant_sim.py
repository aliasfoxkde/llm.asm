#!/usr/bin/env python3
"""Offline study of prefill activation quantization schemes (NumPy, batched FP32 forward).

The four matmul inputs of every layer (QKV, O, gate/up, down) are fake-quantized to int8
with a given scheme; the last positions' logits are compared with the unquantized forward
(KL). Schemes:
  q32       one scale per 32 elements (the decode path, the original prefill)
  q128      one scale per 128
  q128b     one scale per 128 after static power-of-two block balancing: block b of an input
            is divided by 2^e[b] before quantization (and its weights multiplied by 2^e[b],
            which keeps the product exact); e is calibrated on other text
  --stats   per-input outlier statistics instead

  python scripts/quant_sim.py --n 512 --schemes q32,q128,q128b
"""

import argparse
import math
import os
import sys

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_ref import AsmBinModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUTS = ("qkv", "o", "gu", "down")


def deq(wq, ws):
    M, K = wq.shape
    return (wq.reshape(M, K // 32, 32).astype(np.float32) * ws[:, :, None]).reshape(M, K)


def fake_quant(x, g, e=None):
    """int8 per-g-block fake quantization of rows of x (CPU FAST_Q8 rounding); e: per-32-block shifts"""
    n, K = x.shape
    if e is not None:
        f = np.exp2(-np.repeat(e.astype(np.float32), 32))[None]
        x = x * f
    b = x.reshape(n, K // g, g)
    amax = np.abs(b).max(axis=2, keepdims=True)
    sc = amax * np.float32(1 / 127)
    inv = np.where(amax > 0, np.float32(127) / np.where(amax > 0, amax, 1), 0)
    q = np.clip(np.rint(b * inv), -127, 127)
    y = (q * sc).reshape(n, K)
    if e is not None:
        y = y / f
    return y.astype(np.float32)


class Sim:
    def __init__(self, path):
        self.m = AsmBinModel(path)

    def forward(self, ids, quant=None, collect=None, last=32):
        """quant(name, layer, x) -> x'; collect(name, layer, x) observes inputs. Returns logits of the last positions."""
        m = self.m
        N, hd, nh, nkv = len(ids), m.head_dim, m.n_heads, m.n_kv_heads
        x = np.stack(
            [
                (m.emb_q[t].reshape(-1, 32).astype(np.float32) * m.emb_s[t][:, None]).reshape(-1)
                for t in ids
            ]
        )
        freqs, mscale = m.rope_freqs()
        ang = np.arange(N)[:, None] * freqs[None]
        cos, sin = (
            (np.cos(ang) * mscale).astype(np.float32),
            (np.sin(ang) * mscale).astype(np.float32),
        )
        half, gqa = hd // 2, nh // nkv
        mask = np.triu(np.full((N, N), -np.inf, np.float32), 1)

        def mm(name, ln, inp, mats):
            if collect:
                collect(name, ln, inp)
            if quant:
                inp = quant(name, ln, inp)
            return [inp @ deq(*w).T for w in mats]

        def rms(v, w):
            return (
                v / np.sqrt(np.mean(v * v, axis=-1, keepdims=True) + m.rms_norm_eps) * w
            ).astype(np.float32)

        def rope(t):  # [N, heads, hd]
            a, b = t[..., :half], t[..., half:]
            c, s = cos[:, None], sin[:, None]
            return np.concatenate([a * c - b * s, b * c + a * s], axis=-1)

        for ln in range(m.n_layers):
            L = m.layers[ln]
            h = rms(x, L["in_norm"])
            q, k, v = mm("qkv", ln, h, (L["q_proj"], L["k_proj"], L["v_proj"]))
            q, k, v = q.reshape(N, nh, hd), k.reshape(N, nkv, hd), v.reshape(N, nkv, hd)
            if m.qk_norm:
                q, k = rms(q, L["q_norm"]), rms(k, L["k_norm"])
            q, k = rope(q), rope(k)
            att = np.empty((N, nh, hd), np.float32)
            for hh in range(nh):
                s = q[:, hh] @ k[:, hh // gqa].T / np.float32(math.sqrt(hd)) + mask
                s = np.exp(s - s.max(axis=1, keepdims=True))
                att[:, hh] = (s / s.sum(axis=1, keepdims=True)) @ v[:, hh // gqa]
            x = x + mm("o", ln, att.reshape(N, -1), (L["o_proj"],))[0]
            h = rms(x, L["post_norm"])
            g_, u_ = mm("gu", ln, h, (L["gate_proj"], L["up_proj"]))
            act = (g_ / (1 + np.exp(-g_)) * u_).astype(np.float32)
            x = x + mm("down", ln, act, (L["down_proj"],))[0]
        x = rms(x[-last:], m.final_norm)
        return x @ deq(m.head_q, m.head_s).T


def lsm(z):
    z = z.astype(np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def calibrate(sim, prompts, emax, stat):
    """e[name][layer] = per-32-block shifts that equalize the blocks of each 128-group"""
    acc = {}  # type: ignore[var-annotated]

    def col(name, ln, x):
        n, K = x.shape
        a = np.abs(x).reshape(n, K // 32, 32).max(axis=2)  # [tok][block]
        acc.setdefault((name, ln), []).append(a)

    for ids in prompts:
        sim.forward(ids, collect=col, last=1)
    e = {}
    for key, lst in acc.items():
        a = np.concatenate(lst)
        typ = np.percentile(a, stat, axis=0) if stat < 100 else a.max(axis=0)  # typical block amax
        g = typ.reshape(-1, 4)
        ratio = g / g.min(axis=1, keepdims=True).clip(1e-12)
        e[key] = np.clip(np.floor(np.log2(ratio.clip(1))), 0, emax).astype(np.int32).reshape(-1)
    return e, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "tb17-q8_0-yarn.asmbin"))
    ap.add_argument(
        "--tokenizer", default=os.path.join(ROOT, "models", "tb17-q2", "tokenizer.json")
    )
    ap.add_argument(
        "--text",
        default=os.path.join(ROOT, "..", "eval", "data", "wikitext-2-raw", "wiki.test.raw"),
    )
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--prompts", type=int, default=3)
    ap.add_argument("--calib", type=int, default=2)
    ap.add_argument("--schemes", default="q32,q128,q128b")
    ap.add_argument("--emax", type=int, default=6)
    ap.add_argument(
        "--stat", type=float, default=50, help="percentile of block amax used to balance"
    )
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()
    ids = Tokenizer.from_file(a.tokenizer).encode(open(a.text).read()).ids
    rng = np.random.default_rng(1)
    starts = rng.integers(0, len(ids) - a.n, a.prompts + a.calib)
    test = [ids[s : s + a.n] for s in starts[: a.prompts]]
    calib = [ids[s : s + a.n] for s in starts[a.prompts :]]
    sim = Sim(a.model)
    schemes = a.schemes.split(",")
    e = None
    if a.stats or "q128b" in schemes:
        e, acc = calibrate(sim, calib, a.emax, a.stat)
        if a.stats:
            for key in sorted(acc, key=lambda k: (k[1], INPUTS.index(k[0]))):
                x = np.concatenate(acc[key])
                g = x.reshape(x.shape[0], -1, 4)
                spread = g.max(axis=2) / g.min(axis=2).clip(
                    1e-12
                )  # per token, group: max/min block amax
                cmax = x.max(axis=0)
                print(
                    f"L{key[1]:2d} {key[0]:4s} amax {x.max():8.2f} median-block {np.median(x):.3f} "
                    f"group spread median {np.median(spread):5.2f} p99 {np.percentile(spread, 99):6.1f} | "
                    f"top channels-blocks {np.argsort(-cmax)[:4]} | e>0 blocks {int((e[key] > 0).sum())}/{e[key].size}"
                    f" | consistency {np.mean(np.argmax(x, axis=1) == np.argmax(cmax)):.2f}"
                )
            return
    quants = {
        "q32": lambda name, ln, x: fake_quant(x, 32),
        "q128": lambda name, ln, x: fake_quant(x, 128),
        "q128b": lambda name, ln, x: fake_quant(x, 128, e[(name, ln)]),  # type: ignore[index]
    }
    for nm in list(quants):
        for inp in INPUTS:  # e.g. q128b_down: only that input
            quants[f"{nm}_{inp}"] = (
                lambda nm_, inp_: (
                    lambda name, ln, x: quants[nm_](name, ln, x) if name == inp_ else x
                )
            )(nm, inp)
    kl = {s: [] for s in schemes}  # type: ignore[var-annotated]
    for i, p in enumerate(test):
        R = lsm(sim.forward(p))
        for s in schemes:
            Z = lsm(sim.forward(p, quant=quants[s]))
            kl[s].append(float((np.exp(R) * (R - Z)).sum(axis=-1).mean()))
        print(
            f"[{i + 1}/{len(test)}] " + "  ".join(f"{s}: {kl[s][-1]:.2e}" for s in schemes),
            flush=True,
        )
    for s in schemes:
        print(f"{s:14s} mean KL {np.mean(kl[s]):.3e}")


if __name__ == "__main__":
    main()
