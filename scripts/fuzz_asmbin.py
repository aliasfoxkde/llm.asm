#!/usr/bin/env python3
"""
Robustness test for the .asmbin loader (validate_asmbin in shared/transformer.asm).

Builds a tiny random Qwen3-shaped model (real tokenizer, dim 64, 2 layers, ~6 MB) with
export_weights.py, checks that it loads, then runs the binary on hundreds of corrupted
copies: truncations, mutated header fields, shifted section offsets and random byte flips
in the header and tokenizer section. A run may reject the file (exit code 2 with an
"invalid .asmbin" message, or 3 when the prompt no longer fits the vocab) or run normally, but must never die from a signal or hang.

  python3 scripts/fuzz_asmbin.py --bin build/asm-llm --tokenizer models/tb17-q2/tokenizer.json
"""

import argparse
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_weights as ew

# header fields: (name, offset, struct format)
FIELDS = [
    ("dim", 8, "I"),
    ("hidden", 12, "I"),
    ("n_layers", 16, "I"),
    ("n_heads", 20, "I"),
    ("n_kv_heads", 24, "I"),
    ("head_dim", 28, "I"),
    ("vocab", 32, "I"),
    ("max_seq", 36, "I"),
    ("eos1", 48, "I"),
    ("eos2", 52, "I"),
    ("ht_mask", 56, "I"),
    ("flags", 60, "I"),
    ("off_tok", 64, "Q"),
    ("off_embed", 72, "Q"),
    ("off_layers", 80, "Q"),
    ("layer_stride", 88, "Q"),
    ("off_final_norm", 96, "Q"),
    ("file_size", 104, "Q"),
]


def write_safetensors(path, tensors):
    hdr, blobs, off = {}, [], 0
    for name, arr in tensors.items():
        b = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        hdr[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def make_model(td, tokenizer, vocab):
    dim, hidden, nl, nh, nkv, hd = 64, 128, 2, 2, 1, 32
    rng = np.random.default_rng(1)
    t = {
        "model.embed_tokens.weight": rng.standard_normal((vocab, dim)) * 0.1,
        "model.norm.weight": np.ones(dim),
    }
    for ln in range(nl):
        p = f"model.layers.{ln}"
        t[f"{p}.input_layernorm.weight"] = np.ones(dim)
        t[f"{p}.post_attention_layernorm.weight"] = np.ones(dim)
        t[f"{p}.self_attn.q_norm.weight"] = np.ones(hd)
        t[f"{p}.self_attn.k_norm.weight"] = np.ones(hd)
        for n, shp in (
            ("self_attn.q_proj", (nh * hd, dim)),
            ("self_attn.k_proj", (nkv * hd, dim)),
            ("self_attn.v_proj", (nkv * hd, dim)),
            ("self_attn.o_proj", (dim, nh * hd)),
            ("mlp.gate_proj", (hidden, dim)),
            ("mlp.up_proj", (hidden, dim)),
            ("mlp.down_proj", (dim, hidden)),
        ):
            t[f"{p}.{n}.weight"] = rng.standard_normal(shp) * 0.1
    md = os.path.join(td, "src")
    os.makedirs(md)
    write_safetensors(os.path.join(md, "model.safetensors"), t)
    cfg = {
        "hidden_size": dim,
        "intermediate_size": hidden,
        "num_hidden_layers": nl,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e6,
        "tie_word_embeddings": True,
    }
    json.dump(cfg, open(os.path.join(md, "config.json"), "w"))
    shutil.copy(tokenizer, os.path.join(md, "tokenizer.json"))
    out = os.path.join(td, "tiny.asmbin")
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        ew.export_model(md, out, 256, scale_dtype="fp16")
    return out


def run(binary, model, timeout=60):
    try:
        r = subprocess.run(
            [binary, "-m", model, "-p", "Hi", "-n", "4", "-t", "2"],
            capture_output=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return "hang", b""
    if r.returncode < 0:
        return f"signal {-r.returncode}", r.stderr
    # exit 2: model rejected, 3: prompt rejected (e.g. a template token id >= the mutated vocab)
    return (
        "rejected"
        if r.returncode in (2, 3)
        else "ran"
        if r.returncode == 0
        else f"exit {r.returncode}"
    ), r.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--vocab", type=int, default=151669)
    ap.add_argument("--random", type=int, default=300, help="random mutations")
    a = ap.parse_args()

    td = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(a.bin)))
    try:
        good = make_model(td, a.tokenizer, a.vocab)
        data = bytearray(open(good, "rb").read())
        res, err = run(a.bin, good)
        print(f"valid tiny model ({len(data)} B): {res}")
        if res != "ran":
            print(err.decode(errors="replace"))
            sys.exit(1)
        tok = struct.unpack_from("<Q", data, 64)[0]
        cases = []
        for cut in (
            0,
            1,
            64,
            127,
            128,
            tok + 32,
            tok + 2000,
            len(data) // 2,
            len(data) - 4096,
            len(data) - 1,
        ):
            cases.append((f"truncate to {cut}", bytes(data[:cut])))
        for name, off, fmt in FIELDS:
            size = struct.calcsize(fmt)
            cur = struct.unpack_from("<" + fmt, data, off)[0]
            for v in (
                0,
                1,
                cur + 1,
                cur - 1,
                cur * 2,
                cur + 4096,
                (1 << (8 * size)) - 1,
                1 << (8 * size - 1),
            ):
                v &= (1 << (8 * size)) - 1
                m = bytearray(data)
                struct.pack_into("<" + fmt, m, off, v)
                cases.append((f"{name}={v}", bytes(m)))
        for k in range(4):  # tokenizer sub-section offsets
            for v in (0, 1 << 40, len(data), (1 << 64) - 64):
                m = bytearray(data)
                struct.pack_into("<Q", m, tok + 8 * k, v)
                cases.append((f"tok_sub{k}={v}", bytes(m)))
        rnd = random.Random(0)
        for i in range(a.random):
            m = bytearray(data)
            region = rnd.choice(["header", "tokhdr", "tokbody"])
            for _ in range(rnd.randint(1, 8)):
                if region == "header":
                    p = rnd.randrange(8, 112)
                elif region == "tokhdr":
                    p = tok + rnd.randrange(0, 32)
                else:
                    p = tok + rnd.randrange(64, 1_600_000)
                m[p] = rnd.randrange(256)
            cases.append((f"random#{i} ({region})", bytes(m)))

        bad, stats = [], {}  # type: ignore[var-annotated]
        path = os.path.join(td, "case.asmbin")
        for name, blob in cases:
            open(path, "wb").write(blob)
            res, err = run(a.bin, path)
            stats[res] = stats.get(res, 0) + 1
            if res.startswith("signal") or res == "hang" or (res not in ("ran", "rejected")):
                bad.append((name, res, err[-300:]))
        print(
            f"{len(cases)} corrupted files: "
            + ", ".join(f"{k}={v}" for k, v in sorted(stats.items()))
        )
        for name, res, err in bad[:20]:
            print(f"  FAIL {name}: {res} {err.decode(errors='replace').strip()[-200:]}")
        print("PASS" if not bad else f"FAIL ({len(bad)} crashes/hangs)")
        sys.exit(1 if bad else 0)
    finally:
        shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    main()
