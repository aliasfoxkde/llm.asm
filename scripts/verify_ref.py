#!/usr/bin/env python3
"""
Independent Python/NumPy reference implementation for .asmbin Qwen3-0.6B (Q8_0)
plus verification harness against:
  1. Original PyTorch BF16/FP32 Qwen3-0.6B (--compare-pt)
  2. Pure x86-64 assembly binary asm-llm (--compare-asm)
"""

import argparse
import math
import mmap
import os
import struct
import subprocess
import tempfile
import time
from typing import Any, cast

import numpy as np
from asmbin_metadata import (
    DTYPE_F32,
    DTYPE_Q4_0,
    DTYPE_Q8,
    GLOBAL_LAYER,
    LAYOUT_F32,
    LAYOUT_Q4_0,
    LAYOUT_Q8_SPLIT_F16,
    LAYOUT_Q8_SPLIT_F32,
    decode_table,
)

FIB_MULT = 0x9E3779B97F4A7C15
HT_BITS = 19


def align64(n: int) -> int:
    return (n + 63) & ~63


class AsmBinModel:
    def __init__(self, path: str):
        self.path = path
        self._f = open(path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.buf = memoryview(self._mm)

        hdr = struct.unpack_from("<4sIIIIIIIIIffIIIIQQQQQQfIQ", self.buf, 0)
        assert hdr[0] == b"ASML", f"Bad magic: {hdr[0]}"
        assert hdr[1] in (1, 2, 3), f"Bad version: {hdr[1]}"
        (
            self.magic,
            self.version,
            self.dim,
            self.hidden_dim,
            self.n_layers,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.vocab_size,
            self.max_seq_len,
            self.rms_norm_eps,
            self.rope_theta,
            self.eos_1,
            self.eos_2,
            self.ht_mask,
            self.flags,
            self.off_tokenizer,
            self.off_embed,
            self.off_layers,
            self.layer_stride,
            self.off_final_norm,
            self.file_size,
            self.rope_factor,
            self.rope_orig_ctx,
            self.off_lm_head,
        ) = hdr
        if self.version == 3:
            if len(self.buf) < 160 or self.file_size > len(self.buf):
                raise ValueError("truncated v3 .asmbin header")
            meta_offset, meta_size, meta_count, entry_size = struct.unpack_from(
                "<QQII", self.buf, 128
            )
            if (
                meta_offset % 64
                or meta_size < 16
                or meta_offset > self.file_size
                or meta_size > self.file_size - meta_offset
            ):
                raise ValueError("invalid v3 tensor metadata range")
            if entry_size != 40:
                raise ValueError("invalid v3 tensor metadata entry size")
            self.tensor_descriptors = decode_table(
                self.buf[meta_offset : meta_offset + meta_size], self.file_size
            )
            if len(self.tensor_descriptors) != meta_count:
                raise ValueError("v3 tensor metadata count mismatch")
            self.metadata_offset = meta_offset
            self.tensor_descriptor_map = {
                (item.tensor_id, item.layer): item for item in self.tensor_descriptors
            }
        else:
            self.tensor_descriptors = ()
            self.tensor_descriptor_map = {}
        self.tied = bool(self.flags & 1)
        self.qk_norm = bool(self.flags & 2)

        self.fp16_scales = bool(self.flags & 4) or (self.version == 2)
        self.scale_bytes = 2 if self.fp16_scales else 4
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        if self.version == 3:
            self._validate_tensor_descriptors()
        self._load_tokenizer()
        self._load_weights()

    def close(self):
        self.layers.clear()
        for attr in (
            "emb_q",
            "emb_s",
            "head_q",
            "head_s",
            "emb_weight",
            "head_weight",
            "precision_manifest",
            "final_norm",
            "byte_to_tok",
            "tok_offsets",
            "ht",
            "ht_keys",
            "ht_merged",
            "ht_rank",
        ):
            if hasattr(self, attr):
                delattr(self, attr)
        self.buf.release()
        self._mm.close()
        self._f.close()

    def _load_tokenizer(self):
        base = self.off_tokenizer
        off_b2t, off_offs, off_bytes, off_ht = struct.unpack_from("<QQQQ", self.buf, base)
        self.byte_to_tok = np.frombuffer(self.buf, dtype="<u4", count=256, offset=base + off_b2t)
        self.tok_offsets = np.frombuffer(
            self.buf, dtype="<u4", count=self.vocab_size + 1, offset=base + off_offs
        )
        bytes_len = int(self.tok_offsets[-1])
        self.tok_bytes = bytes(self.buf[base + off_bytes : base + off_bytes + bytes_len])
        ht_dtype = np.dtype([("key", "<u8"), ("merged_id", "<u4"), ("rank", "<u4")])
        self.ht = np.frombuffer(
            self.buf, dtype=ht_dtype, count=self.ht_mask + 1, offset=base + off_ht
        )
        self.ht_keys = self.ht["key"]
        self.ht_merged = self.ht["merged_id"]
        self.ht_rank = self.ht["rank"]

    def _validate_tensor_descriptors(self):
        expected: list[tuple[int, int, tuple[Any, ...]]] = [
            (1, GLOBAL_LAYER, (self.vocab_size, self.dim))
        ]
        for layer in range(self.n_layers):
            expected.extend(
                (tensor_id, layer, dims)
                for tensor_id, dims in (
                    (2, (self.dim,)),
                    (3, (self.head_dim,)),
                    (4, (self.head_dim,)),
                    (5, (self.dim,)),
                    (6, (self.q_dim, self.dim)),
                    (7, (self.kv_dim, self.dim)),
                    (8, (self.kv_dim, self.dim)),
                    (9, (self.dim, self.q_dim)),
                    (10, (self.hidden_dim, self.dim)),
                    (11, (self.hidden_dim, self.dim)),
                    (12, (self.dim, self.hidden_dim)),
                )
            )
        expected.append((13, GLOBAL_LAYER, (self.dim,)))
        if not self.tied:
            expected.append((14, GLOBAL_LAYER, (self.vocab_size, self.dim)))
        if len(self.tensor_descriptors) != len(expected):
            raise ValueError("v3 tensor descriptor inventory is incomplete")
        for descriptor, (tensor_id, layer, dims) in zip(
            self.tensor_descriptors, expected, strict=False
        ):
            if (descriptor.tensor_id, descriptor.layer, descriptor.dims) != (
                tensor_id,
                layer,
                dims,
            ):
                raise ValueError("v3 tensor descriptor identity/order/shape mismatch")
            if (
                descriptor.offset < 160
                or descriptor.offset + descriptor.length > self.metadata_offset
            ):
                raise ValueError("v3 tensor payload overlaps header or metadata")
            if tensor_id in (2, 3, 4, 5, 13):
                if descriptor.dtype != DTYPE_F32 or descriptor.layout != LAYOUT_F32:
                    raise ValueError("v3 normalization tensor must use F32 layout")
            elif descriptor.dtype == DTYPE_Q8:
                if descriptor.layout not in (LAYOUT_Q8_SPLIT_F16, LAYOUT_Q8_SPLIT_F32):
                    raise ValueError("unsupported v3 Q8 layout")
            elif descriptor.dtype == DTYPE_Q4_0:
                if descriptor.layout != LAYOUT_Q4_0:
                    raise ValueError("unsupported v3 Q4_0 layout")
            else:
                raise ValueError("unsupported v3 weight dtype")

    def _view_q8_0(self, offset: int, rows: int, cols: int, scale_bytes: int | None = None):
        nb = cols // 32
        scale_bytes = self.scale_bytes if scale_bytes is None else scale_bytes
        row_stride = cols + nb * scale_bytes
        raw = np.frombuffer(
            self.buf, dtype=np.uint8, count=rows * row_stride, offset=offset
        ).reshape(rows, row_stride)
        q = raw[:, :cols].view(np.int8)
        if scale_bytes == 2:
            s = np.ascontiguousarray(raw[:, cols:]).view("<f2").reshape(rows, nb).astype(np.float32)
        else:
            s = np.ascontiguousarray(raw[:, cols:]).view("<f4").reshape(rows, nb)
        return {"dtype": DTYPE_Q8, "q": q, "scales": s, "rows": rows, "cols": cols}

    def _view_q4_0(self, offset: int, rows: int, cols: int):
        if cols % 32:
            raise ValueError("Q4_0 row width must be divisible by 32")
        blocks = cols // 32
        raw = np.frombuffer(self.buf, dtype=np.uint8, count=rows * blocks * 18, offset=offset)
        raw = raw.reshape(rows, blocks, 18)
        scales = (
            np.ascontiguousarray(raw[:, :, :2]).view("<f2").reshape(rows, blocks).astype(np.float32)
        )
        return {
            "dtype": DTYPE_Q4_0,
            "packed": raw[:, :, 2:],
            "scales": scales,
            "rows": rows,
            "cols": cols,
        }

    def _view_weight(self, tensor_id: int, layer: int, offset: int, rows: int, cols: int):
        descriptor = self.tensor_descriptor_map.get((tensor_id, layer))
        if descriptor is None:
            return self._view_q8_0(offset, rows, cols)
        if descriptor.dims != (rows, cols):
            raise ValueError(f"tensor descriptor shape mismatch for id={tensor_id} layer={layer}")
        if descriptor.dtype == DTYPE_Q8:
            if descriptor.layout == LAYOUT_Q8_SPLIT_F16:
                return self._view_q8_0(descriptor.offset, rows, cols, 2)
            if descriptor.layout == LAYOUT_Q8_SPLIT_F32:
                return self._view_q8_0(descriptor.offset, rows, cols, 4)
        if descriptor.dtype == DTYPE_Q4_0 and descriptor.layout == LAYOUT_Q4_0:
            return self._view_q4_0(descriptor.offset, rows, cols)
        raise ValueError(f"unsupported weight descriptor for id={tensor_id} layer={layer}")

    def _view_norm(self, tensor_id: int, layer: int, offset: int, size: int):
        descriptor = self.tensor_descriptor_map.get((tensor_id, layer))
        if descriptor is None:
            return np.frombuffer(self.buf, dtype="<f4", count=size, offset=offset)
        if descriptor.dtype != DTYPE_F32 or descriptor.dims != (size,):
            raise ValueError(f"invalid F32 norm descriptor for id={tensor_id} layer={layer}")
        return np.frombuffer(self.buf, dtype="<f4", count=size, offset=descriptor.offset)

    def _precision_name(self, dtype: int, layout: int) -> str:
        if dtype == DTYPE_F32:
            return "F32"
        if dtype == DTYPE_Q4_0:
            return "Q4_0"
        if dtype == DTYPE_Q8:
            return "Q8_0_F16_SCALE" if layout == LAYOUT_Q8_SPLIT_F16 else "Q8_0_F32_SCALE"
        return f"UNKNOWN({dtype},{layout})"

    def _load_weights(self):
        self.emb_weight = self._view_weight(
            1, 0xFFFFFFFF, self.off_embed, self.vocab_size, self.dim
        )
        self.head_weight = (
            self.emb_weight
            if self.tied
            else self._view_weight(14, 0xFFFFFFFF, self.off_lm_head, self.vocab_size, self.dim)
        )
        if self.emb_weight["dtype"] == DTYPE_Q8:
            self.emb_q, self.emb_s = self.emb_weight["q"], self.emb_weight["scales"]
        if self.head_weight["dtype"] == DTYPE_Q8:
            self.head_q, self.head_s = self.head_weight["q"], self.head_weight["scales"]
        self.final_norm = self._view_norm(13, 0xFFFFFFFF, self.off_final_norm, self.dim)
        self.precision_manifest = [
            {
                "tensor_id": item.tensor_id,
                "layer": item.layer,
                "precision": self._precision_name(item.dtype, item.layout),
                "dims": list(item.dims),
                "offset": item.offset,
                "length": item.length,
            }
            for item in self.tensor_descriptors
        ]
        self.layers = []
        for ln in range(self.n_layers):
            pos = self.off_layers + ln * self.layer_stride
            in_norm = self._view_norm(2, ln, pos, self.dim)
            pos += self.dim * 4
            q_norm = self._view_norm(3, ln, pos, self.head_dim)
            pos += self.head_dim * 4
            k_norm = self._view_norm(4, ln, pos, self.head_dim)
            pos += self.head_dim * 4
            post_norm = self._view_norm(5, ln, pos, self.dim)
            pos += self.dim * 4

            def next_mat(tensor_id, rows, cols, ln=ln):
                nonlocal pos
                pos = align64(pos)
                descriptor = self.tensor_descriptor_map.get((tensor_id, ln))
                mat_offset = descriptor.offset if descriptor else pos
                mat = self._view_weight(tensor_id, ln, mat_offset, rows, cols)
                if descriptor:
                    pos = descriptor.offset + descriptor.length
                else:
                    pos += rows * (cols + (cols // 32) * self.scale_bytes)
                return mat

            self.layers.append(
                {
                    "in_norm": in_norm,
                    "q_norm": q_norm,
                    "k_norm": k_norm,
                    "post_norm": post_norm,
                    "q_proj": next_mat(6, self.q_dim, self.dim),
                    "k_proj": next_mat(7, self.kv_dim, self.dim),
                    "v_proj": next_mat(8, self.kv_dim, self.dim),
                    "o_proj": next_mat(9, self.dim, self.q_dim),
                    "gate_proj": next_mat(10, self.hidden_dim, self.dim),
                    "up_proj": next_mat(11, self.hidden_dim, self.dim),
                    "down_proj": next_mat(12, self.dim, self.hidden_dim),
                }
            )

    def ht_lookup(self, left_id: int, right_id: int):
        key = (left_id << 32) | right_id
        slot = ((key * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> (64 - HT_BITS)
        while True:
            r = int(self.ht_rank[slot])
            if r == 0xFFFFFFFF:
                return None
            if int(self.ht_keys[slot]) == key:
                return int(self.ht_merged[slot]), r
            slot = (slot + 1) & self.ht_mask

    def encode_bpe(self, text: str) -> list[int]:
        raw = text.encode("utf-8")
        if not raw:
            return []
        toks = [int(self.byte_to_tok[b]) for b in raw]
        while len(toks) > 1:
            best_rank = 0xFFFFFFFF
            best_i = -1
            best_c = -1
            for i in range(len(toks) - 1):
                res = self.ht_lookup(toks[i], toks[i + 1])
                if res is not None and res[1] < best_rank:
                    best_c, best_rank = res
                    best_i = i
            if best_i < 0:
                break
            toks[best_i] = best_c
            del toks[best_i + 1]
        return toks

    def format_chat_prompt(self, user_prompt: str, think: bool = False) -> list[int]:
        # <|im_start|>user\n + BPE(user_prompt) + <|im_end|>\n<|im_start|>assistant\n [+ <think>\n\n</think>\n\n]
        ids = [151644, 872, 198, *self.encode_bpe(user_prompt), 151645, 198, 151644, 77091, 198]
        if not think:
            ids += [151667, 271, 151668, 271]
        return ids

    def decode(self, ids: list[int]) -> str:
        out = bytearray()
        for tid in ids:
            if 0 <= tid < self.vocab_size:
                a = int(self.tok_offsets[tid])
                b = int(self.tok_offsets[tid + 1])
                out.extend(self.tok_bytes[a:b])
        return out.decode("utf-8", errors="replace")

    @staticmethod
    def matvec_q8_f32(wq: np.ndarray, ws: np.ndarray, x: np.ndarray) -> np.ndarray:
        M, K = wq.shape
        nb = K // 32
        wb = wq.reshape(M, nb, 32).astype(np.float32)
        xb = x.reshape(nb, 32).astype(np.float32)
        # Per-block FP32 dot products scaled by Q8_0 block scales (matches AVX2 kernel)
        dots = np.einsum("mnb,nb->mn", wb, xb, optimize=True).astype(np.float32)
        return np.asarray(np.sum(dots * ws, axis=1, dtype=np.float32))

    @staticmethod
    def matvec_q4_0_f32(weight, x: np.ndarray) -> np.ndarray:
        packed = weight["packed"]
        scales = weight["scales"]
        _rows, blocks, _ = packed.shape
        xb = x.reshape(blocks, 32).astype(np.float32, copy=False)
        low = ((packed & 0x0F).astype(np.int8) - 8).astype(np.float32)
        high = ((packed >> 4).astype(np.int8) - 8).astype(np.float32)
        low_dot = np.einsum("mbj,bj->mb", low, xb[:, :16], optimize=True).astype(np.float32)
        high_dot = np.einsum("mbj,bj->mb", high, xb[:, 16:], optimize=True).astype(np.float32)
        block_dot = (low_dot + high_dot).astype(np.float32)
        return np.asarray(np.sum(block_dot * scales, axis=1, dtype=np.float32))

    @classmethod
    def matvec_weight(cls, weight, x: np.ndarray) -> np.ndarray:
        if weight["dtype"] == DTYPE_Q8:
            return cls.matvec_q8_f32(weight["q"], weight["scales"], x)
        if weight["dtype"] == DTYPE_Q4_0:
            return cls.matvec_q4_0_f32(weight, x)
        raise ValueError(f"unsupported weight dtype {weight['dtype']}")

    @staticmethod
    def dequant_weight_row(weight, row: int) -> np.ndarray:
        if weight["dtype"] == DTYPE_Q8:
            q = weight["q"][row].reshape(-1, 32).astype(np.float32)
            return np.asarray((q * weight["scales"][row][:, None]).reshape(-1))
        if weight["dtype"] == DTYPE_Q4_0:
            packed = weight["packed"][row]
            low = (packed & 0x0F).astype(np.int8) - 8
            high = (packed >> 4).astype(np.int8) - 8
            decoded = np.empty((packed.shape[0], 32), dtype=np.float32)
            decoded[:, :16] = low
            decoded[:, 16:] = high
            return np.asarray((decoded * weight["scales"][row][:, None]).reshape(-1))
        raise ValueError(f"unsupported weight dtype {weight['dtype']}")

    @staticmethod
    def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
        ss = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
        inv = np.float32(1.0) / np.sqrt(ss + np.float32(eps))
        return np.asarray((x * inv * w).astype(np.float32))

    @staticmethod
    def silu_mul(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
        # Overflow-free SiLU matching AVX2 implementation
        ax = np.abs(gate)
        e = np.exp(-ax).astype(np.float32)
        num = np.where(gate < 0, e, np.float32(1.0))
        silu = (gate * num) / (np.float32(1.0) + e)
        return np.asarray((silu * up).astype(np.float32))

    def forward_token(
        self,
        token_id: int,
        pos: int,
        k_cache: np.ndarray,
        v_cache: np.ndarray,
        compute_logits: bool = True,
    ):
        # Embedding dequantization
        x = self.dequant_weight_row(self.emb_weight, token_id)

        half = self.head_dim // 2
        freqs, mscale = self.rope_freqs()
        angles = pos * freqs
        cos_v = (np.cos(angles) * mscale).astype(np.float32)[None, :]
        sin_v = (np.sin(angles) * mscale).astype(np.float32)[None, :]
        scale = np.float32(1.0 / math.sqrt(self.head_dim))
        gqa_group = self.n_heads // self.n_kv_heads

        for ln in range(self.n_layers):
            L = self.layers[ln]
            h = self.rmsnorm(x, L["in_norm"], self.rms_norm_eps)
            q = self.matvec_weight(L["q_proj"], h).reshape(self.n_heads, self.head_dim)
            k = self.matvec_weight(L["k_proj"], h).reshape(self.n_kv_heads, self.head_dim)
            v = self.matvec_weight(L["v_proj"], h).reshape(self.n_kv_heads, self.head_dim)

            # QK-Norm per head (Qwen3; absent in Llama-style models)
            if self.qk_norm:
                q = self.rmsnorm(q, L["q_norm"], self.rms_norm_eps)
                k = self.rmsnorm(k, L["k_norm"], self.rms_norm_eps)

            # Split-half RoPE
            q1, q2 = q[:, :half], q[:, half:]
            q = np.concatenate([q1 * cos_v - q2 * sin_v, q2 * cos_v + q1 * sin_v], axis=-1)
            k1, k2 = k[:, :half], k[:, half:]
            k = np.concatenate([k1 * cos_v - k2 * sin_v, k2 * cos_v + k1 * sin_v], axis=-1)

            k_cache[ln, pos] = k
            v_cache[ln, pos] = v

            # GQA attention
            att_out = np.zeros((self.n_heads, self.head_dim), dtype=np.float32)
            for head in range(self.n_heads):
                kv_h = head // gqa_group
                scores = (k_cache[ln, : pos + 1, kv_h] @ q[head]) * scale
                scores = scores - np.max(scores)
                probs = np.exp(scores).astype(np.float32)
                probs = probs / np.sum(probs, dtype=np.float32)
                att_out[head] = probs @ v_cache[ln, : pos + 1, kv_h]

            x = x + self.matvec_weight(L["o_proj"], att_out.reshape(-1))

            # SwiGLU MLP
            h2 = self.rmsnorm(x, L["post_norm"], self.rms_norm_eps)
            gate = self.matvec_weight(L["gate_proj"], h2)
            up = self.matvec_weight(L["up_proj"], h2)
            act = self.silu_mul(gate, up)
            x = x + self.matvec_weight(L["down_proj"], act)

        if not compute_logits:
            return None
        x = self.rmsnorm(x, self.final_norm, self.rms_norm_eps)
        return self.matvec_weight(self.head_weight, x)

    def rope_freqs(self):
        """inv_freq and cos/sin scale; YaRN as in HF transformers (beta_fast 32, beta_slow 1)."""
        d = self.head_dim
        inv = 1.0 / (self.rope_theta ** (np.arange(0, d, 2, dtype=np.float64) / d))
        if not (self.rope_factor > 1.0 and self.rope_orig_ctx):
            return inv, 1.0
        f, orig, base = float(self.rope_factor), self.rope_orig_ctx, float(self.rope_theta)
        corr = lambda n: d * math.log(orig / (n * 2 * math.pi)) / (2 * math.log(base))  # noqa: E731
        low, high = max(math.floor(corr(32)), 0), min(math.ceil(corr(1)), d - 1)
        if low == high:
            high += 0.001
        ramp = np.clip((np.arange(d // 2) - low) / (high - low), 0, 1)
        return inv * ((1 - ramp) + ramp / f), 0.1 * math.log(f) + 1.0

    def generate_greedy(self, prompt_ids: list[int], max_new_tokens: int = 64):
        max_len = len(prompt_ids) + max_new_tokens + 4
        k_cache = np.zeros(
            (self.n_layers, max_len, self.n_kv_heads, self.head_dim), dtype=np.float32
        )
        v_cache = np.zeros(
            (self.n_layers, max_len, self.n_kv_heads, self.head_dim), dtype=np.float32
        )

        prefill_logits: np.ndarray | None = None
        for pos, tid in enumerate(prompt_ids):
            is_last = pos == len(prompt_ids) - 1
            lg = self.forward_token(tid, pos, k_cache, v_cache, compute_logits=is_last)
            if is_last:
                prefill_logits = lg

        gen = []
        next_tok = int(np.argmax(cast("np.ndarray", prefill_logits)))
        for step in range(max_new_tokens):
            if next_tok in (self.eos_1, self.eos_2):
                break
            gen.append(next_tok)
            if step == max_new_tokens - 1:
                break
            lg = self.forward_token(
                next_tok, len(prompt_ids) + step, k_cache, v_cache, compute_logits=True
            )
            next_tok = int(np.argmax(lg))
        return prefill_logits, gen


def metrics(a: np.ndarray, b: np.ndarray):
    diff = np.abs(a - b)
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))
    cos = float(
        np.dot(a.astype(np.float64), b.astype(np.float64))
        / (np.linalg.norm(a.astype(np.float64)) * np.linalg.norm(b.astype(np.float64)))
    )
    return max_abs, mean_abs, cos


def main():
    ap = argparse.ArgumentParser(description="Verify .asmbin against PyTorch FP32 and asm-llm")
    ap.add_argument(
        "--model",
        "--asmbin",
        dest="asmbin",
        default="models/qwen3-0.6b-q8_0.asmbin",
        help="Path to exported .asmbin model",
    )
    ap.add_argument("--prompt", default="Explain how a CPU cache works in 3 concise sentences.")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--think", action="store_true")
    ap.add_argument(
        "--ref-dir",
        "--compare-pt",
        dest="compare_pt",
        default=None,
        help="Path to HuggingFace Qwen3-0.6B directory for PyTorch FP32 check",
    )
    ap.add_argument("--compare-asm", default=None, help="Path to compiled build/asm-llm binary")
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    model = AsmBinModel(args.asmbin)
    stored_precisions = {
        item["precision"] for item in model.precision_manifest if item["precision"] != "F32"
    }
    precision_label = "+".join(sorted(stored_precisions)) if stored_precisions else "Q8_0"
    prompt_ids = model.format_chat_prompt(args.prompt, think=args.think)
    print(f"Prompt ({len(prompt_ids)} tokens): {args.prompt!r}")
    print(f"Prompt IDs: {prompt_ids}")

    t0 = time.time()
    ref_logits, ref_gen = model.generate_greedy(prompt_ids, max_new_tokens=args.max_tokens)
    dt = time.time() - t0
    print(f"\n[Python .asmbin {precision_label} ref] ({dt:.1f}s, {len(ref_gen)} tokens):")
    print(f"  top5 ids   : {np.argsort(ref_logits)[-5:][::-1].tolist()}")
    print(f"  top5 logits: {[round(float(x), 4) for x in np.sort(ref_logits)[-5:][::-1]]}")
    print(f"  gen ids    : {ref_gen}")
    print(f"  decoded    : {model.decode(ref_gen)!r}")

    pt_logits = None
    pt_gen_clean = None
    if args.compare_pt:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.compare_pt)
        msgs = [{"role": "user", "content": args.prompt}]
        chat_str = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=args.think
        )
        hf_ids = tok.encode(chat_str, add_special_tokens=False)
        print(f"\n[Tokenizer check vs HF] exact_match={hf_ids == prompt_ids}")
        if hf_ids != prompt_ids:
            print(f"  HF ids : {hf_ids}")
            print(f"  ASM ids: {prompt_ids}")

        pt_model = AutoModelForCausalLM.from_pretrained(args.compare_pt, dtype=torch.float32)
        pt_model.eval()
        with torch.no_grad():
            inp = torch.tensor([prompt_ids])
            attention_mask = torch.ones_like(inp)
            pt_logits = pt_model(inp, attention_mask=attention_mask).logits[0, -1].numpy()
            pt_gen = pt_model.generate(
                inp, attention_mask=attention_mask, max_new_tokens=args.max_tokens, do_sample=False
            )[0, len(prompt_ids) :].tolist()
        # Strip EOS
        pt_gen_clean = []
        for t in pt_gen:
            if t in (model.eos_1, model.eos_2):
                break
            pt_gen_clean.append(t)

        max_d, mean_d, cos = metrics(ref_logits, pt_logits)
        prefix_match = 0
        for a, b in zip(ref_gen, pt_gen_clean, strict=False):
            if a == b:
                prefix_match += 1
            else:
                break
        print(f"\n[Python .asmbin {precision_label} vs PyTorch FP32]")
        print(f"  max_abs_diff     : {max_d:.6f}")
        print(f"  mean_abs_diff    : {mean_d:.6f}")
        print(f"  cosine_similarity: {cos:.7f}")
        print(f"  top1_match       : {int(np.argmax(ref_logits)) == int(np.argmax(pt_logits))}")
        print(f"  greedy_prefix    : {prefix_match}/{min(len(ref_gen), len(pt_gen_clean))} tokens")
        print(f"  PT decoded       : {tok.decode(pt_gen_clean)!r}")

    if args.compare_asm:
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
            dump_path = tf.name
        try:
            cmd = [
                args.compare_asm,
                "-m",
                args.asmbin,
                "-p",
                args.prompt,
                "-n",
                str(args.max_tokens),
                "-t",
                str(args.threads),
                "--dump-logits",
                dump_path,
                "--print-tokens",
            ]
            if args.think:
                cmd.append("--think")
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            asm_logits = np.fromfile(dump_path, dtype="<f4")
            assert asm_logits.shape == (model.vocab_size,), f"Bad logits shape {asm_logits.shape}"

            # Parse prompt and gen token IDs from stderr
            asm_prompt_ids = None
            asm_gen_ids = None
            for line in proc.stderr.splitlines():
                if line.startswith("PROMPT_TOKENS:"):
                    asm_prompt_ids = [int(x) for x in line.split(":", 1)[1].strip().split(",") if x]
                elif line.startswith("GEN_TOKENS:"):
                    asm_gen_ids = [int(x) for x in line.split(":", 1)[1].strip().split(",") if x]

            max_d, mean_d, cos = metrics(asm_logits, ref_logits)
            top10_asm = np.argsort(asm_logits)[-10:][::-1].tolist()
            top10_ref = np.argsort(ref_logits)[-10:][::-1].tolist()
            exact_gen = asm_gen_ids == ref_gen
            match_cnt = sum(1 for a, b in zip(asm_gen_ids or [], ref_gen, strict=False) if a == b)
            print(f"\n[Pure x86-64 asm-llm vs Python .asmbin {precision_label} ref]")
            print(f"  prompt_tok_match : {asm_prompt_ids == prompt_ids}")
            print(f"  max_abs_diff     : {max_d:.7f}")
            print(f"  mean_abs_diff    : {mean_d:.7f}")
            print(f"  cosine_similarity: {cos:.9f}")
            print(
                f"  top10_match      : {top10_asm == top10_ref} (asm={top10_asm[:5]}, ref={top10_ref[:5]})"
            )
            print(f"  greedy_match     : {exact_gen} ({match_cnt}/{len(ref_gen)} tokens)")
            if pt_logits is not None and pt_gen_clean is not None:
                p_max_d, p_mean_d, p_cos = metrics(asm_logits, pt_logits)
                p_prefix = 0
                for a, b in zip(asm_gen_ids or [], pt_gen_clean, strict=False):
                    if a == b:
                        p_prefix += 1
                    else:
                        break
                p_match = sum(
                    1 for a, b in zip(asm_gen_ids or [], pt_gen_clean, strict=False) if a == b
                )
                print("\n[Pure x86-64 asm-llm vs PyTorch FP32]")
                print(f"  max_abs_diff     : {p_max_d:.6f}")
                print(f"  mean_abs_diff    : {p_mean_d:.6f}")
                print(f"  cosine_similarity: {p_cos:.7f}")
                print(
                    f"  top1_match       : {int(np.argmax(asm_logits)) == int(np.argmax(pt_logits))}"
                )
                print(
                    f"  greedy_prefix    : {p_prefix}/{min(len(asm_gen_ids or []), len(pt_gen_clean))} tokens (pos_match={p_match}/{len(pt_gen_clean)})"
                )
            print(f"  asm stdout       : {proc.stdout!r}")
            print(f"  asm stderr       :\n{proc.stderr.strip()}")
            if not exact_gen:
                print(f"  ASM gen ids: {asm_gen_ids}")
                print(f"  REF gen ids: {ref_gen}")
        finally:
            if os.path.exists(dump_path):
                os.unlink(dump_path)

    model.close()


if __name__ == "__main__":
    main()
