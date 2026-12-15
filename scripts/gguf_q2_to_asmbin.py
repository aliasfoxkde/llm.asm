#!/usr/bin/env python3
"""
Convert a ternary GGUF (Q2_0 / PQ2_0, e.g. prism-ml Ternary-Bonsai-1.7B) into
llm.asm's .asmbin (Q8_0) by plugging a lazy GGUF reader into export_weights.py.

Ternary weights {-1,0,+1}*scale map onto Q8_0 {-127,0,+127}*(scale/127), so the
conversion is lossless apart from fp16 rounding of the Q8_0 block scale.

Usage:
  python3 scripts/gguf_q2_to_asmbin.py --gguf model.gguf --tokenizer tokenizer.json \
      --out models/x.asmbin
"""

import argparse
import json
import os
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_weights as ew
from gguf_iq1_s import BLOCK_BYTES as IQ1_S_BLOCK_BYTES
from gguf_iq1_s import decode_iq1_s
from gguf_iq2_s import BLOCK_BYTES as IQ2_S_BLOCK_BYTES
from gguf_iq2_s import decode_iq2_s
from gguf_iq2_xs import BLOCK_BYTES as IQ2_XS_BLOCK_BYTES
from gguf_iq2_xs import decode_iq2_xs
from gguf_iq2_xxs import BLOCK_BYTES as IQ2_XXS_BLOCK_BYTES
from gguf_iq2_xxs import decode_iq2_xxs
from gguf_iq3_s import BLOCK_BYTES as IQ3_S_BLOCK_BYTES
from gguf_iq3_s import decode_iq3_s
from gguf_iq3_xxs import BLOCK_BYTES as IQ3_XXS_BLOCK_BYTES
from gguf_iq3_xxs import decode_iq3_xxs
from gguf_iq4_nl import BLOCK_BYTES as IQ4_NL_BLOCK_BYTES
from gguf_iq4_nl import decode_iq4_nl
from gguf_iq4_xs import BLOCK_BYTES as IQ4_XS_BLOCK_BYTES
from gguf_iq4_xs import decode_iq4_xs
from gguf_q4_k import BLOCK_BYTES as Q4_K_BLOCK_BYTES
from gguf_q4_k import decode_q4_k
from gguf_q5_k import BLOCK_BYTES as Q5_K_BLOCK_BYTES
from gguf_q5_k import decode_q5_k
from gguf_q6_k import BLOCK_BYTES as Q6_K_BLOCK_BYTES
from gguf_q6_k import decode_q6_k

GGML_F32, GGML_F16, GGML_BF16 = 0, 1, 30
GGML_Q8_0 = 8
GGML_IQ4_NL = 20
GGML_Q4_K = 12
GGML_Q5_K = 13
GGML_Q6_K = 14
GGML_IQ3_S = 21
GGML_IQ3_XXS = 18
GGML_IQ2_XXS = 16
GGML_IQ2_XS = 17
GGML_IQ1_S = 19
GGML_IQ2_S = 22
GGML_IQ4_XS = 23
GGML_Q2_0, GGML_PQ2_0 = 42, 142  # Q2_0: group 64 upstream (128 in legacy files); PQ2_0: group 128

# GGUF metadata value types
_SCALAR = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}


class GGUF:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        f = self.f
        assert f.read(4) == b"GGUF", "not a GGUF file"
        (self.version,) = struct.unpack("<I", f.read(4))
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
        self.meta = {}
        for _ in range(n_kv):
            key = self._str()
            (vt,) = struct.unpack("<I", f.read(4))
            self.meta[key] = self._val(vt)
        infos = []
        for _ in range(n_tensors):
            name = self._str()
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, off = struct.unpack("<IQ", f.read(12))
            infos.append((name, dims, ttype, off))
        align = int(self.meta.get("general.alignment", 32))
        data_start = (f.tell() + align - 1) // align * align
        file_size = os.fstat(f.fileno()).st_size
        # Tensor byte sizes from offset gaps (needed to tell Q2_0 group-64 vs legacy group-128)
        by_off = sorted(infos, key=lambda t: t[3])
        self.tensors = {}
        for i, (name, dims, ttype, off) in enumerate(by_off):
            end = by_off[i + 1][3] if i + 1 < len(by_off) else file_size - data_start
            self.tensors[name] = {
                "shape": tuple(reversed(dims)),
                "type": ttype,
                "start": data_start + off,
                "nbytes": end - off,
            }

    def _str(self):
        (n,) = struct.unpack("<Q", self.f.read(8))
        return self.f.read(n).decode("utf-8", errors="replace")

    def _val(self, vt):
        if vt in _SCALAR:
            fmt = _SCALAR[vt]
            return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]
        if vt == 8:
            return self._str()
        if vt == 9:
            et, n = struct.unpack("<IQ", self.f.read(12))
            return [self._val(et) for _ in range(n)]
        raise ValueError(f"unknown GGUF value type {vt}")

    def read_f32(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        shape, ttype = t["shape"], t["type"]
        n = int(np.prod(shape))
        self.f.seek(t["start"])
        if ttype == GGML_F32:
            return np.asarray(np.frombuffer(self.f.read(n * 4), dtype="<f4").reshape(shape).copy())
        if ttype == GGML_F16:
            return np.asarray(
                np.frombuffer(self.f.read(n * 2), dtype="<f2").astype(np.float32).reshape(shape)
            )
        if ttype == GGML_BF16:
            u16 = np.frombuffer(self.f.read(n * 2), dtype="<u2")
            return np.asarray((u16.astype(np.uint32) << 16).view(np.float32).reshape(shape))
        if ttype == GGML_IQ4_NL:
            if n % 32:
                raise ValueError(f"{name}: IQ4_NL element count must be divisible by 32")
            expected = (n // 32) * IQ4_NL_BLOCK_BYTES
            if not expected <= t["nbytes"] < expected + 64:
                raise ValueError(f"{name}: invalid IQ4_NL byte length")
            raw_bytes = self.f.read(expected)
            if len(raw_bytes) != expected:
                raise ValueError(f"{name}: truncated IQ4_NL payload")
            return np.asarray(decode_iq4_nl(raw_bytes, shape))
        if ttype == GGML_Q4_K:
            if n % 256:
                raise ValueError(f"{name}: Q4_K element count must be divisible by 256")
            expected = (n // 256) * Q4_K_BLOCK_BYTES
            if not expected <= t["nbytes"] < expected + 64:
                raise ValueError(f"{name}: invalid Q4_K byte length")
            raw_bytes = self.f.read(expected)
            if len(raw_bytes) != expected:
                raise ValueError(f"{name}: truncated Q4_K payload")
            return np.asarray(decode_q4_k(raw_bytes, shape))
        if ttype == GGML_Q5_K:
            if n % 256:
                raise ValueError(f"{name}: Q5_K element count must be divisible by 256")
            expected = (n // 256) * Q5_K_BLOCK_BYTES
            if not expected <= t["nbytes"] < expected + 64:
                raise ValueError(f"{name}: invalid Q5_K byte length")
            raw_bytes = self.f.read(expected)
            if len(raw_bytes) != expected:
                raise ValueError(f"{name}: truncated Q5_K payload")
            return np.asarray(decode_q5_k(raw_bytes, shape))
        if ttype == GGML_IQ3_S:
            if n % 256:
                raise ValueError(f"{name}: IQ3_S element count must be divisible by 256")
            expected = (n // 256) * IQ3_S_BLOCK_BYTES
            if not expected <= t["nbytes"] < expected + 64:
                raise ValueError(f"{name}: invalid IQ3_S byte length")
            raw_bytes = self.f.read(expected)
            if len(raw_bytes) != expected:
                raise ValueError(f"{name}: truncated IQ3_S payload")
            return np.asarray(decode_iq3_s(raw_bytes, shape))
        if ttype == GGML_IQ3_XXS:
            if n % 256:
                raise ValueError(f"{name}: IQ3_XXS element count must be divisible by 256")
            expected = (n // 256) * IQ3_XXS_BLOCK_BYTES
            if not expected <= t["nbytes"] < expected + 64:
                raise ValueError(f"{name}: invalid IQ3_XXS byte length")
            raw_bytes = self.f.read(expected)
            if len(raw_bytes) != expected:
                raise ValueError(f"{name}: truncated IQ3_XXS payload")
            return np.asarray(decode_iq3_xxs(raw_bytes, shape))
        if ttype == GGML_IQ2_XXS:
            if n % 256:
                raise ValueError(f"{name}: IQ2_XXS element count must be divisible by 256")
            expected = (n // 256) * IQ2_XXS_BLOCK_BYTES
            if not expected <= t["nbytes"] < expected + 64:
                raise ValueError(f"{name}: invalid IQ2_XXS byte length")
            raw_bytes = self.f.read(expected)
            if len(raw_bytes) != expected:
                raise ValueError(f"{name}: truncated IQ2_XXS payload")
            return np.asarray(decode_iq2_xxs(raw_bytes, shape))
        if ttype == GGML_IQ2_XS:
            if n % 256:
                raise ValueError(f"{name}: IQ2_XS element count must be divisible by 256")
            expected = (n // 256) * IQ2_XS_BLOCK_BYTES
            if not expected <= t["nbytes"] < expected + 64:
                raise ValueError(f"{name}: invalid IQ2_XS byte length")
            raw_bytes = self.f.read(expected)
            if len(raw_bytes) != expected:
                raise ValueError(f"{name}: truncated IQ2_XS payload")
            return np.asarray(decode_iq2_xs(raw_bytes, shape))
        if ttype == GGML_IQ1_S:
            if n % 256:
                raise ValueError(f"{name}: IQ1_S element count must be divisible by 256")
            expected = (n // 256) * IQ1_S_BLOCK_BYTES
            if not expected <= t["nbytes"] < expected + 64:
                raise ValueError(f"{name}: invalid IQ1_S byte length")
            raw_bytes = self.f.read(expected)
            if len(raw_bytes) != expected:
                raise ValueError(f"{name}: truncated IQ1_S payload")
            return np.asarray(decode_iq1_s(raw_bytes, shape))
        if ttype == GGML_IQ2_S:
            if n % 256:
                raise ValueError(f"{name}: IQ2_S element count must be divisible by 256")
            expected = (n // 256) * IQ2_S_BLOCK_BYTES
            if not expected <= t["nbytes"] < expected + 64:
                raise ValueError(f"{name}: invalid IQ2_S byte length")
            raw_bytes = self.f.read(expected)
            if len(raw_bytes) != expected:
                raise ValueError(f"{name}: truncated IQ2_S payload")
            return np.asarray(decode_iq2_s(raw_bytes, shape))
        if ttype == GGML_IQ4_XS:
            if n % 256:
                raise ValueError(f"{name}: IQ4_XS element count must be divisible by 256")
            expected = (n // 256) * IQ4_XS_BLOCK_BYTES
            if not expected <= t["nbytes"] < expected + 64:
                raise ValueError(f"{name}: invalid IQ4_XS byte length")
            raw_bytes = self.f.read(expected)
            if len(raw_bytes) != expected:
                raise ValueError(f"{name}: truncated IQ4_XS payload")
            return np.asarray(decode_iq4_xs(raw_bytes, shape))
        if ttype == GGML_Q6_K:
            if n % 256:
                raise ValueError(f"{name}: Q6_K element count must be divisible by 256")
            expected = (n // 256) * Q6_K_BLOCK_BYTES
            if not expected <= t["nbytes"] < expected + 64:
                raise ValueError(f"{name}: invalid Q6_K byte length")
            raw_bytes = self.f.read(expected)
            if len(raw_bytes) != expected:
                raise ValueError(f"{name}: truncated Q6_K payload")
            return np.asarray(decode_q6_k(raw_bytes, shape))
        if ttype == GGML_Q8_0:
            if n % 32:
                raise ValueError(f"{name}: Q8_0 element count must be divisible by 32")
            nblocks = n // 32
            expected = nblocks * 34  # fp16 scale followed by 32 signed int8 values
            if not expected <= t["nbytes"] < expected + 64:
                raise ValueError(f"{name}: invalid Q8_0 byte length")
            raw_bytes = self.f.read(expected)
            if len(raw_bytes) != expected:
                raise ValueError(f"{name}: truncated Q8_0 payload")
            blocks = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nblocks, 34)
            scales = blocks[:, :2].copy().view("<f2").astype(np.float32)
            values = blocks[:, 2:].view(np.int8).astype(np.float32)
            values *= scales
            return np.asarray(values.reshape(shape))
        if ttype in (GGML_Q2_0, GGML_PQ2_0):
            group = t.get("q2_group")
            if group is None:
                candidates = [
                    g
                    for g in (64, 128)
                    if n % g == 0
                    and (n // g) * (2 + g // 4) <= t["nbytes"] < (n // g) * (2 + g // 4) + 64
                ]
                if len(candidates) != 1:
                    raise ValueError(
                        f"{name}: ambiguous Q2_0 group size; supply source-backed q2_group (candidates={candidates})"
                    )
                group = candidates[0]
            if group not in (64, 128) or n % group:
                raise ValueError(f"{name}: invalid Q2_0 group size {group} for {n} elements")
            expected = (n // group) * (2 + group // 4)
            if not expected <= t["nbytes"] < expected + 64:
                raise ValueError(f"{name}: invalid Q2_0 byte length for group {group}")
            bsz = 2 + group // 4
            nb = n // group
            raw = np.frombuffer(self.f.read(nb * bsz), dtype=np.uint8).reshape(nb, bsz)
            d = raw[:, :2].copy().view("<f2").astype(np.float32)  # [nb, 1]
            qs = raw[:, 2:]
            # element j -> byte j/4, bits (j%4)*2 ; code q -> (q - 1) * d
            q = (qs[:, :, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3
            q = q.reshape(nb, group).astype(np.int8) - 1
            del qs, raw
            w = q.astype(np.float32)
            del q
            w *= d
            return np.asarray(w.reshape(shape))
        raise ValueError(f"{name}: unsupported GGML type {ttype}")


FIXED_NAMES = {
    "model.embed_tokens.weight": "token_embd.weight",
    "model.norm.weight": "output_norm.weight",
    "lm_head.weight": "output.weight",
}
LAYER_NAMES = {
    "input_layernorm": "attn_norm",
    "post_attention_layernorm": "ffn_norm",
    "self_attn.q_norm": "attn_q_norm",
    "self_attn.k_norm": "attn_k_norm",
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}


def hf_to_gguf_name(name):
    if name in FIXED_NAMES:
        return FIXED_NAMES[name]
    parts = name.split(".")  # model.layers.L.<group>.<proj>.weight
    return f"blk.{parts[2]}.{LAYER_NAMES['.'.join(parts[3:-1])]}.weight"


def gguf_to_hf_name(name):
    inv = {v: k for k, v in FIXED_NAMES.items()}
    if name in inv:
        return inv[name]
    parts = name.split(".")  # blk.L.<name>.weight
    if parts[0] != "blk":
        return None
    sub = {v: k for k, v in LAYER_NAMES.items()}.get(".".join(parts[2:-1]))
    return f"model.layers.{parts[1]}.{sub}.{parts[-1]}" if sub else None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--tokenizer", required=True, help="HF tokenizer.json for the same model")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--max-seq-len",
        type=int,
        default=0,
        help="header context limit (default: the GGUF's context_length)",
    )
    args = ap.parse_args()

    g = GGUF(args.gguf)
    arch = g.meta["general.architecture"]
    assert arch == "qwen3", f"only qwen3 GGUFs are supported (got {arch})"
    a = lambda k: g.meta[f"{arch}.{k}"]  # noqa: E731
    emb_shape = g.tensors["token_embd.weight"]["shape"]
    types = sorted({t["type"] for t in g.tensors.values()})
    print(
        f"GGUF v{g.version}: {len(g.tensors)} tensors, ggml types {types}, token_embd {emb_shape}"
    )
    for k in sorted(g.meta):
        if "rope" in k:
            print(f"  meta {k} = {g.meta[k]}")

    n_heads = a("attention.head_count")
    cfg = {
        "hidden_size": a("embedding_length"),
        "intermediate_size": a("feed_forward_length"),
        "num_hidden_layers": a("block_count"),
        "num_attention_heads": n_heads,
        "num_key_value_heads": a("attention.head_count_kv"),
        "head_dim": a("attention.key_length"),
        "vocab_size": emb_shape[0],
        "rms_norm_eps": a("attention.layer_norm_rms_epsilon"),
        "rope_theta": a("rope.freq_base"),
        "max_position_embeddings": g.meta.get(f"{arch}.context_length", 4096),
        **(
            {
                "rope_scaling": {
                    "rope_type": "yarn",
                    "factor": a("rope.scaling.factor"),
                    "original_max_position_embeddings": a("rope.scaling.original_context_length"),
                }
            }
            if g.meta.get(f"{arch}.rope.scaling.type") == "yarn"
            else {}
        ),
        "tie_word_embeddings": "output.weight" not in g.tensors,
    }
    print("config:", cfg)

    # Plug the GGUF reader into export_weights' safetensors hooks.
    # the exporter only looks at the tensor names of this header (q_norm present? lm_head?)
    hf_names = {n: {} for n in map(gguf_to_hf_name, g.tensors) if n}  # type: ignore[var-annotated]
    ew.load_safetensors_header = lambda path: (hf_names, 0)
    ew.read_tensor_f32 = lambda f, hdr, data_offset, name: g.read_f32(hf_to_gguf_name(name))

    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "config.json"), "w") as f:
            json.dump(cfg, f)
        os.symlink(os.path.abspath(args.tokenizer), os.path.join(td, "tokenizer.json"))
        os.symlink(os.path.abspath(args.gguf), os.path.join(td, "model.safetensors"))
        ew.export_model(td, args.out, args.max_seq_len, scale_dtype="fp16")


if __name__ == "__main__":
    main()
