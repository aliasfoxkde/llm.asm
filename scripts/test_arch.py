#!/usr/bin/env python3
"""
Architecture-variant test: tiny random models exported with export_weights.py, run by every
built binary, compared with the NumPy reference (verify_ref.AsmBinModel).

Variants: tied / untied LM head x with / without QK-norm (Qwen3 / Llama-style), ternary weights
(GPU 2-bit path, incl. an untied ternary head), ternary layers with a non-ternary head (GPU falls
back to Q8), YaRN RoPE scaling. Shapes satisfy the GPU constraints (head_dim 128, dims % 512).

  python3 scripts/test_arch.py --tokenizer models/tb17-q2/tokenizer.json
"""

import argparse
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_weights as ew
from fuzz_asmbin import write_safetensors
from verify_ref import AsmBinModel

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DIM, HIDDEN, LAYERS, HEADS, KV, HD = 512, 1024, 2, 4, 2, 128


def make(td, name, tokenizer, vocab, tied, qk, ternary, ternary_head=True, yarn=False, seed=0):
    rng = np.random.default_rng(seed)

    def mat(shape, scale, tern):
        if not tern:
            return rng.standard_normal(shape) * scale
        t = rng.integers(-1, 2, size=shape).astype(np.float32)
        g = np.abs(rng.standard_normal((shape[0], shape[1] // 128))) * scale + scale * 0.1
        return t * np.repeat(g, 128, axis=1)

    t = {
        "model.embed_tokens.weight": mat((vocab, DIM), 1.0, ternary),
        "model.norm.weight": 1 + 0.1 * rng.standard_normal(DIM),
    }
    if not tied:
        t["lm_head.weight"] = mat((vocab, DIM), 1.0, ternary and ternary_head)
    for ln in range(LAYERS):
        p = f"model.layers.{ln}"
        t[f"{p}.input_layernorm.weight"] = 1 + 0.1 * rng.standard_normal(DIM)
        t[f"{p}.post_attention_layernorm.weight"] = 1 + 0.1 * rng.standard_normal(DIM)
        if qk:
            t[f"{p}.self_attn.q_norm.weight"] = 1 + 0.1 * rng.standard_normal(HD)
            t[f"{p}.self_attn.k_norm.weight"] = 1 + 0.1 * rng.standard_normal(HD)
        for n, shp in (
            ("self_attn.q_proj", (HEADS * HD, DIM)),
            ("self_attn.k_proj", (KV * HD, DIM)),
            ("self_attn.v_proj", (KV * HD, DIM)),
            ("self_attn.o_proj", (DIM, HEADS * HD)),
            ("mlp.gate_proj", (HIDDEN, DIM)),
            ("mlp.up_proj", (HIDDEN, DIM)),
            ("mlp.down_proj", (DIM, HIDDEN)),
        ):
            t[f"{p}.{n}.weight"] = mat(shp, 0.05, ternary)
    md = os.path.join(td, name)
    os.makedirs(md)
    write_safetensors(os.path.join(md, "model.safetensors"), t)
    cfg = {
        "hidden_size": DIM,
        "intermediate_size": HIDDEN,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV,
        "head_dim": HD,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e6,
        "tie_word_embeddings": tied,
        "eos_token_id": 151645,
    }
    if yarn:
        cfg["rope_scaling"] = {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 64,
        }
    json.dump(cfg, open(os.path.join(md, "config.json"), "w"))
    shutil.copy(tokenizer, os.path.join(md, "tokenizer.json"))
    out = os.path.join(td, name + ".asmbin")
    with contextlib.redirect_stdout(io.StringIO()):
        ew.export_model(md, out, 512, scale_dtype="fp16")
    shutil.rmtree(md)
    return out


def ref_logits(path, ids):
    m = AsmBinModel(path)
    kc = np.zeros((m.n_layers, len(ids) + 1, m.n_kv_heads, m.head_dim), np.float32)
    vc = np.zeros_like(kc)
    lg = None
    for pos, tid in enumerate(ids):
        lg = m.forward_token(tid, pos, kc, vc, compute_logits=pos == len(ids) - 1)
    flags = (m.tied, m.qk_norm)
    del m  # (views into its mmap may still be alive; the mapping goes with them)
    return lg, flags


def run_bin(binary, model, ids, dump):
    r = subprocess.run(
        [
            binary,
            "-m",
            model,
            "--raw",
            "--tokens",
            ",".join(map(str, ids)),
            "-n",
            "1",
            "-t",
            "4",
            "--dump-logits",
            dump,
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-400:])
    return np.fromfile(dump, np.float32), "ternary weights detected" in r.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tokenizer", default=os.path.join(ROOT, "models", "tb17-q2", "tokenizer.json")
    )
    ap.add_argument("--vocab", type=int, default=151669)
    ap.add_argument(
        "--bins", default="asm-llm-ref,asm-llm,asm-llm-gpu", help="binaries in build/ to test"
    )
    a = ap.parse_args()
    bins = {n: os.path.join(ROOT, "build", n) for n in a.bins.split(",")}
    bins = {n: p for n, p in bins.items() if os.path.exists(p)}
    # exact-arithmetic paths (f32 activations) vs int8-activation paths
    tol = {"asm-llm-ref": 0.99999, "asm-llm": 0.999, "asm-llm-gpu": 0.999}
    variants = [
        ("tied_qk", {"tied": True, "qk": True, "ternary": False}),
        ("untied_qk", {"tied": False, "qk": True, "ternary": False}),
        ("tied_noqk", {"tied": True, "qk": False, "ternary": False}),
        ("untied_noqk", {"tied": False, "qk": False, "ternary": False}),
        ("ternary_untied_noqk", {"tied": False, "qk": False, "ternary": True}),
        ("ternary_q8head", {"tied": False, "qk": True, "ternary": True, "ternary_head": False}),
        ("yarn_tied_qk", {"tied": True, "qk": True, "ternary": False, "yarn": True}),
    ]
    ids = [
        9707,
        11,
        1879,
        0,
        1096,
        374,
        264,
        1273,
        315,
        279,
        13027,
        220,
        16,
        17,
        18,
        13,
        576,
        4226,
        220,
        151645,
    ]
    ids = ids + [
        1000 + 37 * i for i in range(80)
    ]  # 100 tokens: past the YaRN original context of 64
    td = tempfile.mkdtemp(dir=os.path.join(ROOT, "build"))
    bad = 0
    try:
        for name, kw in variants:
            path = make(td, name, a.tokenizer, a.vocab, **kw)
            ref, flags = ref_logits(path, ids)
            line = f"{name:21s} (tied={flags[0]}, qk_norm={flags[1]})"
            for bn, bp in bins.items():
                got, t2 = run_bin(bp, path, ids, os.path.join(td, "dump.bin"))
                cos = float(np.dot(got, ref) / (np.linalg.norm(got) * np.linalg.norm(ref)))
                top = int(got.argmax()) == int(ref.argmax())
                ok = cos >= tol[bn] and top
                if bn == "asm-llm-gpu":  # the 2-bit path must engage exactly for all-ternary models
                    want_t2 = kw["ternary"] and kw.get("ternary_head", True)
                    ok &= t2 == want_t2
                bad += not ok
                line += f" | {bn}: cos={cos:.6f} top1={'ok' if top else 'DIFF'}{' t2' if bn == 'asm-llm-gpu' and t2 else ''}{'' if ok else ' FAIL'}"
            os.remove(path)
            print(line, flush=True)
    finally:
        shutil.rmtree(td, ignore_errors=True)
    print("PASS" if not bad else f"FAIL ({bad})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
