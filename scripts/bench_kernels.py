#!/usr/bin/env python3
"""Time prefill kernels in isolation with CUDA events (Qwen3-1.7B shapes by default).

python scripts/bench_kernels.py [--n 512] [--kernel matmul_t2q_mma]
"""

import argparse
import ctypes as C
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ptx import GPU, P, chk, cu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Timer:
    def __init__(self):
        self.a, self.b = C.c_void_p(), C.c_void_p()
        chk(cu.cuEventCreate(C.byref(self.a), 0), "ev")
        chk(cu.cuEventCreate(C.byref(self.b), 0), "ev")

    def time(self, fn, reps):
        fn()
        chk(cu.cuCtxSynchronize(), "sync")
        cu.cuEventRecord(self.a, None)
        for _ in range(reps):
            fn()
        cu.cuEventRecord(self.b, None)
        chk(cu.cuEventSynchronize(self.b), "evsync")
        ms = C.c_float()
        cu.cuEventElapsedTime(C.byref(ms), self.a, self.b)
        return ms.value / reps


def launcher(g, name, grid, block, *args, smem=0):
    objs = []
    for a in args:
        if isinstance(a, float):
            objs.append(C.c_float(a))
        elif isinstance(a, tuple):
            objs.append(C.c_uint64(a[1]))  # type: ignore[arg-type]
        else:
            objs.append(C.c_uint32(a))  # type: ignore[arg-type]
    params = (C.c_void_p * len(objs))(*[C.cast(C.pointer(o), C.c_void_p) for o in objs])
    f = g.f(name)
    gx, gy = grid

    def run():
        chk(cu.cuLaunchKernel(f, gx, gy, 1, block, 1, 1, smem, None, params, None), name)

    run.keep = (objs, params)  # type: ignore[attr-defined]
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--kernel", default="matmul_t2q_mma")
    ap.add_argument("--grid", default="64x64", help="tokens x rows per block (for grid sizing)")
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument(
        "--ptx", default=None, help="replacement for kernels_t2.ptx.inc (or a full .ptx)"
    )
    ap.add_argument(
        "--attn", default="", help="time attention kernels instead: comma list of start positions"
    )
    a = ap.parse_args()
    ptx = [
        os.path.join(ROOT, "shared", "kernels.ptx"),
        os.path.join(ROOT, "shared", "kernels_t2.ptx.inc"),
    ]
    if a.ptx:
        ptx = [a.ptx] if a.ptx.endswith(".ptx") else [*ptx[:1], a.ptx]
    g = GPU(ptx)
    tm = Timer()
    if a.attn:
        return bench_attn(g, tm, a)
    tn, tr = (int(x) for x in a.grid.split("x"))
    n = a.n
    shapes = [
        ("qkv", 4096, 2048),
        ("o", 2048, 2048),
        ("gate", 6144, 2048),
        ("up", 6144, 2048),
        ("down", 2048, 6144),
    ]
    rng = np.random.default_rng(0)
    total = 0.0
    for nm, M, K in shapes:
        ts = K // 4 + K // 16
        dT = g.up(rng.integers(0, 256, M * ts, dtype=np.uint8))
        # scales area: keep f16 scales sane (0x3c00 = 1.0)
        dxq = g.up(rng.integers(-127, 128, n * K, dtype=np.int8))
        dxs = g.up(np.ones(n * K // 32, np.float32))
        dy = g.alloc(n * M * 4)
        run = launcher(
            g,
            a.kernel,
            ((n + tn - 1) // tn, (M + tr - 1) // tr),
            a.block,
            P(dT),
            P(dxq),
            P(dxs),
            P(dy),
            M,
            K,
            ts,
            0,
            n,
            M,
        )
        ms = tm.time(run, a.reps)
        total += ms
        print(f"{nm:5s} M={M:5d} K={K:5d}: {ms * 1000:8.1f} us  {M * K * n / ms / 1e9:6.2f} Tmac/s")
    print(
        f"per layer {total * 1000:.1f} us -> 28 layers {total * 28:.2f} ms for {n} tokens "
        f"(matmul-only ceiling {n / (total * 28) * 1000:.0f} tok/s)"
    )


def bench_attn(g, tm, a):
    """attn_prefill (f32) vs attn_prefill_tc for a batch of a.n tokens starting at each position"""
    nh, nkv, hd, n = 16, 8, 128, a.n
    rng = np.random.default_rng(0)
    for p0 in (int(x) for x in a.attn.split(",")):
        maxseq = p0 + n
        mq = (nh + 2 * nkv) * hd
        dqkv = g.up(rng.standard_normal((n, mq)).astype(np.float32))
        dkc = g.up(rng.standard_normal((nkv, maxseq, hd)).astype(np.float32))
        dvc = g.up(rng.standard_normal((nkv, maxseq, hd)).astype(np.float32))
        st = np.stack([np.zeros(n, np.uint32), np.arange(n, dtype=np.uint32) + p0], axis=1).astype(
            np.uint32
        )
        dst, dout = g.up(st), g.alloc(n * nh * hd * 4)
        line = f"n={n} @{p0}:"
        for k, rows in (("attn_prefill", 32), ("attn_prefill_tc", 64)):
            tq = rows // (nh // nkv)
            run = launcher(
                g,
                k,
                ((n + tq - 1) // tq, nkv),
                128,
                P(dqkv),
                P(dkc),
                P(dvc),
                P(dout),
                P(dst),
                maxseq,
                nh // nkv,
                float(1 / np.sqrt(hd)),
                n,
                nh,
            )
            ms = tm.time(run, a.reps)
            keys = n * p0 + n * (n + 1) / 2
            line += f"  {k} {ms * 1000:8.1f} us ({4 * nh * keys * hd / ms / 1e9:5.2f} TFLOPS)"
        print(line)
        for p in (dqkv, dkc, dvc, dst, dout):
            cu.cuMemFree_v2(C.c_uint64(p))


if __name__ == "__main__":
    main()
