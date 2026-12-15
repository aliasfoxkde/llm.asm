#!/usr/bin/env python3
"""
Export Qwen3-0.6B (BF16 safetensors + tokenizer.json) into a compact,
64-byte aligned, directly mmap-able .asmbin file for pure x86-64 asm-llm.

Weight format: Per-row split Q8_0 (block size = 32, symmetric int8 in [-127, 127]):
  Each row of K elements (K multiple of 32) is stored as:
    - v2 (--scale-dtype fp16, default): [K int8 weights][K/32 * 2B fp16 scales]
      For Qwen3-0.6B (K in {1024, 2048, 3072}), row strides are {1088, 2176, 3264} B.
    - v1 (--scale-dtype fp32):          [K int8 weights][K/32 * 4B fp32 scales]
      For Qwen3-0.6B (K in {1024, 2048, 3072}), row strides are {1152, 2304, 3456} B.
  Every row stride is an exact multiple of 64 bytes, ensuring 32-byte aligned AVX2 loads.
"""

import argparse
import json
import os
import struct
import time

import numpy as np
from asmbin_metadata import (
    DTYPE_F32,
    DTYPE_Q4_0,
    DTYPE_Q8,
    ENTRY_BYTES,
    GLOBAL_LAYER,
    LAYOUT_F32,
    LAYOUT_Q4_0,
    LAYOUT_Q8_SPLIT_F16,
    LAYOUT_Q8_SPLIT_F32,
    TensorDescriptor,
    encode_table,
)

MAGIC = b"ASML"
VERSION_V1 = 1
VERSION_V2 = 2
VERSION_V3 = 3
FLAG_TIED_EMB = 1
FLAG_QK_NORM = 2
FLAG_FP16_SCALES = 4
HEADER_SIZE = 128
TOK_HEADER_SIZE = 64
HT_BITS = 19
HT_SIZE = 1 << HT_BITS  # 524,288 slots for 151,387 merges (load factor ~0.289)
HT_MASK = HT_SIZE - 1
FIB_MULT = 0x9E3779B97F4A7C15


def align64(n: int) -> int:
    return (n + 63) & ~63


def pad64(f) -> int:
    pos = f.tell()
    aligned = align64(pos)
    if aligned > pos:
        f.write(b"\x00" * (aligned - pos))
    return aligned


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs], strict=False))


def load_safetensors_header(path: str):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    data_offset = 8 + hdr_len
    return hdr, data_offset


def read_tensor_f32(f, hdr, data_offset: int, name: str) -> np.ndarray:
    meta = hdr[name]
    dtype = meta["dtype"]
    shape = tuple(meta["shape"])
    start, end = meta["data_offsets"]
    f.seek(data_offset + start)
    raw = f.read(end - start)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        f32 = (u16.astype(np.uint32) << 16).view(np.float32)
        return np.asarray(f32.reshape(shape))
    elif dtype == "F32":
        return np.asarray(np.frombuffer(raw, dtype=np.float32).reshape(shape).copy())
    elif dtype == "F16":
        return np.asarray(np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape))
    else:
        raise ValueError(f"Unsupported dtype {dtype} for tensor {name}")


def eos_token_ids(model_dir, cfg, tok_path):
    """Two end-of-generation ids for the header: generation_config / config eos_token_id first,
    then the usual chat end tokens the tokenizer defines (<|im_end|>, <|endoftext|>, <|eot_id|>...)."""
    ids = []
    generation_path = os.path.join(model_dir, "generation_config.json")
    generation = {}
    if os.path.exists(generation_path):
        with open(generation_path, encoding="utf-8") as f:
            generation = json.load(f)
    for source in (generation, cfg):
        e = source.get("eos_token_id")
        for x in e if isinstance(e, list) else [e] if e is not None else []:
            if int(x) not in ids:
                ids.append(int(x))
    try:
        with open(tok_path, encoding="utf-8") as f:
            added = {t["content"]: t["id"] for t in json.load(f).get("added_tokens", [])}
    except (OSError, ValueError):
        added = {}
    for name in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "</s>"):
        if name in added and added[name] not in ids:
            ids.append(added[name])
    if not ids:
        raise ValueError("no eos_token_id in the config and no known end token in the tokenizer")
    return ids[0], (ids[1] if len(ids) > 1 else ids[0])


def quantize_matrix_q8_0_row_split(w: np.ndarray, scale_dtype: str = "fp16") -> bytes:
    """Quantize [M, K] float32 matrix into per-row split Q8_0 bytes."""
    assert w.ndim == 2
    M, K = w.shape
    assert K % 32 == 0, f"K={K} must be a multiple of 32"
    nb = K // 32
    blocks = w.reshape(M, nb, 32).astype(np.float32, copy=False)
    amax = np.max(np.abs(blocks), axis=2)  # [M, nb]
    scale_f32 = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(0.0)).astype(np.float32)
    if scale_dtype == "fp16":
        scale_f16 = scale_f32.astype(np.float16)
        scale_eff = scale_f16.astype(np.float32)
        inv_scale = np.where(scale_eff > 0.0, np.float32(1.0) / scale_eff, np.float32(0.0)).astype(
            np.float32
        )
        q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -127, 127).astype(np.int8)
        s_bytes = scale_f16.astype("<f2").view(np.uint8).reshape(M, nb * 2)
        scale_bytes_per_block = 2
    elif scale_dtype == "fp32":
        inv_scale = np.where(scale_f32 > 0.0, np.float32(1.0) / scale_f32, np.float32(0.0)).astype(
            np.float32
        )
        q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -127, 127).astype(np.int8)
        s_bytes = scale_f32.astype("<f4").view(np.uint8).reshape(M, nb * 4)
        scale_bytes_per_block = 4
    else:
        raise ValueError(f"Unsupported scale_dtype: {scale_dtype}")
    q_flat = q.reshape(M, K)  # [M, K] int8
    # Pack each row contiguously: [K int8][nb*scale_bytes_per_block scale bytes]
    row_packed = np.concatenate([q_flat.view(np.uint8), s_bytes], axis=1)
    assert row_packed.shape == (M, K + nb * scale_bytes_per_block)
    return bytes(row_packed.tobytes())


def quantize_matrix_q4_0(w: np.ndarray) -> bytes:
    """Quantize a matrix in row batches, preserving the scalar Q4_0 oracle."""
    if w.ndim != 2 or w.shape[1] % 32:
        raise ValueError("Q4_0 matrices must be rank 2 with row width divisible by 32")
    rows, cols = w.shape
    blocks_per_row = cols // 32
    output = bytearray()
    # Bound temporary storage while avoiding a Python call per 32-value block.
    for row_start in range(0, rows, 4096):
        batch = np.ascontiguousarray(w[row_start : row_start + 4096], dtype=np.float32)
        if not np.isfinite(batch).all():
            raise ValueError("Q4_0 input values must be finite")
        blocks = batch.reshape(batch.shape[0], blocks_per_row, 32)
        max_indices = np.argmax(np.abs(blocks), axis=2)
        signed_max = np.take_along_axis(blocks, max_indices[..., None], axis=2)[..., 0]
        scales = (signed_max / np.float32(-8.0)).astype(np.float32, copy=False)
        inverse = np.divide(np.float32(1.0), scales, out=np.zeros_like(scales), where=scales != 0.0)
        normalized = np.add(
            np.multiply(blocks, inverse[..., None], dtype=np.float32),
            np.float32(8.5),
            dtype=np.float32,
        )
        quantized = np.clip(normalized.astype(np.int32), 0, 15).astype(np.uint8)
        packed = quantized[..., :16] | (quantized[..., 16:] << 4)
        scale_bytes = scales.astype("<f2", copy=False).view(np.uint8).reshape(-1, blocks_per_row, 2)
        encoded = np.empty((*packed.shape[:-1], 18), dtype=np.uint8)
        encoded[..., :2] = scale_bytes
        encoded[..., 2:] = packed
        output.extend(encoded.tobytes())
    return bytes(output)


def build_tokenizer_blob(tok_json_path: str, vocab_size: int) -> bytes:
    with open(tok_json_path, encoding="utf-8") as f:
        tj = json.load(f)

    vocab = tj["model"]["vocab"]
    merges = tj["model"]["merges"]
    added_tokens = tj.get("added_tokens", [])

    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    # 1. byte_to_tok[256] (a vocab without some single-byte tokens maps them to <unk> / id 0)
    unk_id = vocab.get(tj["model"].get("unk_token") or "", 0)
    missing = [b for b in range(256) if b2u[b] not in vocab]
    if missing:
        print(
            f"Tokenizer: {len(missing)} byte(s) without a token (e.g. 0x{missing[0]:02x}) -> id {unk_id}"
        )
    byte_to_tok = np.array([vocab.get(b2u[b], unk_id) for b in range(256)], dtype=np.uint32)

    # 2. Raw decoded UTF-8 byte string for every token ID 0..vocab_size-1
    tok_raw = [b""] * vocab_size
    for piece, tid in vocab.items():
        if tid < vocab_size:
            tok_raw[tid] = bytes(u2b[ch] for ch in piece)
    for at in added_tokens:
        tid = at["id"]
        if tid < vocab_size:
            tok_raw[tid] = at["content"].encode("utf-8")

    tok_offsets = np.zeros(vocab_size + 1, dtype=np.uint32)
    chunks = []
    cur = 0
    for tid in range(vocab_size):
        b = tok_raw[tid]
        tok_offsets[tid] = cur
        chunks.append(b)
        cur += len(b)
    tok_offsets[vocab_size] = cur
    tok_bytes = b"".join(chunks)

    # 3. Pre-built Fibonacci-hashed open-addressing merge table
    # Entry layout (16 bytes): <Q key, <I merged_id, <I rank (0xFFFFFFFF = empty)
    ht_keys = np.zeros(HT_SIZE, dtype=np.uint64)
    ht_merged = np.zeros(HT_SIZE, dtype=np.uint32)
    ht_rank = np.full(HT_SIZE, 0xFFFFFFFF, dtype=np.uint32)

    max_probe = 0
    total_probes = 0
    for rank, m in enumerate(merges):
        if isinstance(m, list):
            a, b = m[0], m[1]
        else:
            a, b = m.split(" ")
        ia = vocab[a]
        ib = vocab[b]
        ic = vocab[a + b]
        key = (ia << 32) | ib
        slot = ((key * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> (64 - HT_BITS)
        probes = 1
        while ht_rank[slot] != 0xFFFFFFFF:
            slot = (slot + 1) & HT_MASK
            probes += 1
        ht_keys[slot] = key
        ht_merged[slot] = ic
        ht_rank[slot] = rank
        total_probes += probes
        if probes > max_probe:
            max_probe = probes

    avg_probe = total_probes / len(merges) if merges else 0.0
    print(
        f"Tokenizer: {len(merges)} merges in {HT_SIZE} slots "
        f"(load={len(merges) / HT_SIZE:.3f}, avg_probe={avg_probe:.2f}, max_probe={max_probe}), "
        f"tok_bytes={len(tok_bytes):,} B"
    )

    # Pack structured array for merge table
    ht_dtype = np.dtype([("key", "<u8"), ("merged_id", "<u4"), ("rank", "<u4")])
    ht_arr = np.empty(HT_SIZE, dtype=ht_dtype)
    ht_arr["key"] = ht_keys
    ht_arr["merged_id"] = ht_merged
    ht_arr["rank"] = ht_rank
    ht_bytes = ht_arr.tobytes()

    # Lay out sub-sections inside tokenizer blob (all 64-byte aligned relative to blob start)
    off_byte_to_tok = TOK_HEADER_SIZE
    off_tok_offsets = align64(off_byte_to_tok + byte_to_tok.nbytes)
    off_tok_bytes = align64(off_tok_offsets + tok_offsets.nbytes)
    off_merge_ht = align64(off_tok_bytes + len(tok_bytes))
    total_tok_size = align64(off_merge_ht + len(ht_bytes))

    buf = bytearray(total_tok_size)
    struct.pack_into(
        "<QQQQ",
        buf,
        0,
        off_byte_to_tok,
        off_tok_offsets,
        off_tok_bytes,
        off_merge_ht,
    )
    buf[off_byte_to_tok : off_byte_to_tok + byte_to_tok.nbytes] = byte_to_tok.tobytes()
    buf[off_tok_offsets : off_tok_offsets + tok_offsets.nbytes] = tok_offsets.tobytes()
    buf[off_tok_bytes : off_tok_bytes + len(tok_bytes)] = tok_bytes
    buf[off_merge_ht : off_merge_ht + len(ht_bytes)] = ht_bytes
    return bytes(buf)


def export_model(
    model_dir: str,
    out_path: str,
    max_seq_len: int = 0,
    scale_dtype: str = "fp16",
    tensor_metadata: bool = False,
    q4_tensors=(),
):
    """max_seq_len: context limit stored in the header (0 = the model's max_position_embeddings);
    the runtime -c option can only lower it."""
    t0 = time.time()
    use_fp16 = scale_dtype == "fp16"
    version = VERSION_V3 if tensor_metadata else VERSION_V2 if use_fp16 else VERSION_V1
    q4_tensors = set(q4_tensors)
    quantizable_ids = {1, 6, 7, 8, 9, 10, 11, 12, 14}
    if q4_tensors and not tensor_metadata:
        raise ValueError("Q4_0 output requires --tensor-metadata v3")
    if q4_tensors - quantizable_ids:
        raise ValueError("Q4_0 selection contains a non-quantized tensor ID")
    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = json.load(f)

    dim = int(cfg["hidden_size"])
    hidden_dim = int(cfg["intermediate_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim") or dim // n_heads)
    vocab_size = int(cfg["vocab_size"])
    rms_norm_eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg["rope_theta"])
    if not max_seq_len:
        max_seq_len = int(cfg.get("max_position_embeddings") or 4096)
    rs = cfg.get("rope_scaling") or {}
    rs_type = rs.get("rope_type", rs.get("type"))
    if rs_type == "yarn":
        rope_factor = float(rs["factor"])
        rope_orig_ctx = int(rs["original_max_position_embeddings"])
        for k in ("beta_fast", "beta_slow", "attention_factor", "mscale", "mscale_all_dim"):
            assert k not in rs, (
                f"rope_scaling.{k} is not supported (llm.asm assumes the HF defaults)"
            )
    elif rs_type in (None, "default"):
        rope_factor, rope_orig_ctx = 0.0, 0
    else:
        raise ValueError(f"unsupported rope_scaling type {rs_type!r}")

    st_path = os.path.join(model_dir, "model.safetensors")
    tok_path = os.path.join(model_dir, "tokenizer.json")
    hdr, data_offset = load_safetensors_header(st_path)
    # HF default: tied unless the checkpoint carries its own lm_head
    tie_emb = bool(cfg.get("tie_word_embeddings", "lm_head.weight" not in hdr))
    if not tie_emb and "lm_head.weight" not in hdr:
        raise ValueError("tie_word_embeddings=False but the checkpoint has no lm_head.weight")
    if tie_emb and 14 in q4_tensors:
        raise ValueError("Q4_0 tensor ID 14 is absent when embeddings are tied")
    qk_norm = "model.layers.0.self_attn.q_norm.weight" in hdr  # Qwen3; Llama / Mistral have none
    if any(
        k.endswith((".q_proj.bias", ".k_proj.bias", ".v_proj.bias", ".o_proj.bias")) for k in hdr
    ):
        raise ValueError("attention biases (Qwen2-style) are not supported")
    eos_ids = eos_token_ids(model_dir, cfg, tok_path)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tok_blob = build_tokenizer_blob(tok_path, vocab_size)
    descriptors = []  # type: ignore[var-annotated]
    q8_layout = LAYOUT_Q8_SPLIT_F16 if use_fp16 else LAYOUT_Q8_SPLIT_F32

    def write_tensor(tensor_id, layer, dtype, layout, dims, payload):
        offset = out.tell()
        out.write(payload)
        descriptors.append(
            TensorDescriptor(tensor_id, layer, dtype, layout, tuple(dims), offset, len(payload))
        )

    def write_weight(tensor_id, layer, matrix):
        if tensor_id in q4_tensors:
            write_tensor(
                tensor_id,
                layer,
                DTYPE_Q4_0,
                LAYOUT_Q4_0,
                matrix.shape,
                quantize_matrix_q4_0(matrix),
            )
        else:
            write_tensor(
                tensor_id,
                layer,
                DTYPE_Q8,
                q8_layout,
                matrix.shape,
                quantize_matrix_q8_0_row_split(matrix, scale_dtype=scale_dtype),
            )

    with open(st_path, "rb") as sf, open(out_path, "wb") as out:
        # Reserve header
        out.write(b"\x00" * (160 if tensor_metadata else HEADER_SIZE))

        # 1. Tokenizer section
        off_tokenizer = pad64(out)
        out.write(tok_blob)

        # 2. Embeddings (tied with lm_head)
        off_embed = pad64(out)
        emb = read_tensor_f32(sf, hdr, data_offset, "model.embed_tokens.weight")
        assert emb.shape == (vocab_size, dim), f"Unexpected embed shape {emb.shape}"
        if "lm_head.weight" in hdr and tie_emb:
            lmh = read_tensor_f32(sf, hdr, data_offset, "lm_head.weight")
            max_diff = float(np.max(np.abs(emb - lmh)))
            assert max_diff == 0.0, f"tie_word_embeddings=True but diff={max_diff}"
            print("Verified embed_tokens == lm_head exact (max_diff=0.0)")
            del lmh
        embed_precision = "Q4_0" if 1 in q4_tensors else f"Q8_0 (scale_dtype={scale_dtype})"
        print(f"Quantizing embed_tokens {emb.shape} -> {embed_precision} (v{version})...")
        write_weight(1, GLOBAL_LAYER, emb)
        del emb

        # 3. Transformer layers (fixed 64-byte aligned stride)
        off_layers = pad64(out)
        layer_stride = 0
        for ln in range(n_layers):
            layer_start = pad64(out)
            prefix = f"model.layers.{ln}"

            # 4 FP32 norm vectors
            in_norm = read_tensor_f32(sf, hdr, data_offset, f"{prefix}.input_layernorm.weight")
            if qk_norm:
                q_norm = read_tensor_f32(sf, hdr, data_offset, f"{prefix}.self_attn.q_norm.weight")
                k_norm = read_tensor_f32(sf, hdr, data_offset, f"{prefix}.self_attn.k_norm.weight")
            else:  # unused slots (flag clear) keep the layer layout identical
                q_norm = k_norm = np.ones(head_dim, np.float32)
            post_norm = read_tensor_f32(
                sf, hdr, data_offset, f"{prefix}.post_attention_layernorm.weight"
            )

            assert in_norm.shape == (dim,)
            assert q_norm.shape == (head_dim,)
            assert k_norm.shape == (head_dim,)
            assert post_norm.shape == (dim,)

            write_tensor(
                2, ln, DTYPE_F32, LAYOUT_F32, in_norm.shape, in_norm.astype("<f4").tobytes()
            )
            write_tensor(3, ln, DTYPE_F32, LAYOUT_F32, q_norm.shape, q_norm.astype("<f4").tobytes())
            write_tensor(4, ln, DTYPE_F32, LAYOUT_F32, k_norm.shape, k_norm.astype("<f4").tobytes())
            write_tensor(
                5, ln, DTYPE_F32, LAYOUT_F32, post_norm.shape, post_norm.astype("<f4").tobytes()
            )

            # 7 Q8_0 projection matrices in fixed order
            proj_specs = [
                (f"{prefix}.self_attn.q_proj.weight", (n_heads * head_dim, dim)),
                (f"{prefix}.self_attn.k_proj.weight", (n_kv_heads * head_dim, dim)),
                (f"{prefix}.self_attn.v_proj.weight", (n_kv_heads * head_dim, dim)),
                (f"{prefix}.self_attn.o_proj.weight", (dim, n_heads * head_dim)),
                (f"{prefix}.mlp.gate_proj.weight", (hidden_dim, dim)),
                (f"{prefix}.mlp.up_proj.weight", (hidden_dim, dim)),
                (f"{prefix}.mlp.down_proj.weight", (dim, hidden_dim)),
            ]
            for tensor_id, (name, expected_shape) in enumerate(proj_specs, 6):
                pad64(out)
                mat = read_tensor_f32(sf, hdr, data_offset, name)
                assert mat.shape == expected_shape, (
                    f"{name}: got {mat.shape}, expected {expected_shape}"
                )
                write_weight(tensor_id, ln, mat)

            layer_end = pad64(out)
            this_stride = layer_end - layer_start
            if ln == 0:
                layer_stride = this_stride
            else:
                assert this_stride == layer_stride, (
                    f"Layer {ln} stride {this_stride} != {layer_stride}"
                )

            if (ln + 1) % 7 == 0 or ln == n_layers - 1:
                print(f"  Exported layer {ln + 1}/{n_layers} (stride={layer_stride:,} B)")

        # 4. Final RMSNorm
        off_final_norm = pad64(out)
        final_norm = read_tensor_f32(sf, hdr, data_offset, "model.norm.weight")
        assert final_norm.shape == (dim,)
        write_tensor(
            13,
            GLOBAL_LAYER,
            DTYPE_F32,
            LAYOUT_F32,
            final_norm.shape,
            final_norm.astype("<f4").tobytes(),
        )

        # 5. Untied LM head (same Q8_0 row format as the embedding)
        off_lm_head = 0
        if not tie_emb:
            off_lm_head = pad64(out)
            lmh = read_tensor_f32(sf, hdr, data_offset, "lm_head.weight")
            assert lmh.shape == (vocab_size, dim), f"Unexpected lm_head shape {lmh.shape}"
            print(f"Quantizing lm_head {lmh.shape} -> Q8_0 (untied)...")
            write_weight(14, GLOBAL_LAYER, lmh)
            del lmh
        used_q4_ids = {desc.tensor_id for desc in descriptors if desc.dtype == DTYPE_Q4_0}
        if used_q4_ids != q4_tensors:
            raise ValueError("one or more selected Q4_0 tensor IDs were not exported")
        metadata_offset = metadata_size = 0
        metadata_blob = b""
        if tensor_metadata:
            metadata_offset = pad64(out)
            metadata_blob = encode_table(descriptors)
            metadata_size = len(metadata_blob)
            out.write(metadata_blob)
        file_size = pad64(out)

        # Write 128-byte header
        flags = (
            (FLAG_TIED_EMB if tie_emb else 0)
            | (FLAG_QK_NORM if qk_norm else 0)
            | (FLAG_FP16_SCALES if use_fp16 else 0)
        )
        eos_1, eos_2 = eos_ids
        header = struct.pack(
            "<4sIIIIIIIIIffIIIIQQQQQQfIQ",
            MAGIC,
            version,
            dim,
            hidden_dim,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_seq_len,
            rms_norm_eps,
            rope_theta,
            eos_1,
            eos_2,
            HT_MASK,
            flags,
            off_tokenizer,
            off_embed,
            off_layers,
            layer_stride,
            off_final_norm,
            file_size,
            rope_factor,
            rope_orig_ctx,
            off_lm_head,
        )
        assert len(header) == HEADER_SIZE
        out.seek(0)
        out.write(header)
        if tensor_metadata:
            extension = struct.pack(
                "<QQII8x", metadata_offset, metadata_size, len(descriptors), ENTRY_BYTES
            )
            assert len(extension) == 32
            out.write(extension)

    dt = time.time() - t0
    print(f"\nExport complete: {out_path}")
    print(f"  Format       : .asmbin v{version} (scale_dtype={scale_dtype}, flags=0x{flags:x})")
    print(f"  Total size   : {file_size:,} bytes ({file_size / (1024**2):.2f} MiB)")
    print(f"  off_tokenizer: {off_tokenizer:,}")
    print(f"  off_embed    : {off_embed:,}")
    print(f"  off_layers   : {off_layers:,} (stride={layer_stride:,} x {n_layers})")
    print(f"  off_final_nrm: {off_final_norm:,}")
    print(f"  Elapsed      : {dt:.2f} s")


def main():
    ap = argparse.ArgumentParser(description="Export Qwen3-0.6B safetensors to .asmbin Q8_0/Q4_0")
    ap.add_argument(
        "--model-dir",
        default="models/qwen3-0.6b-bf16",
        help="Directory containing Qwen3-0.6B config.json, model.safetensors, tokenizer.json",
    )
    ap.add_argument("--out", default="models/qwen3-0.6b-q8_0.asmbin", help="Output .asmbin path")
    ap.add_argument(
        "--max-seq-len", type=int, default=0, help="header context limit (default: the model's)"
    )
    ap.add_argument(
        "--scale-dtype",
        choices=["fp16", "fp32"],
        default="fp16",
        help="Per-block Q8_0 scale dtype (fp16 -> v2 compact, fp32 -> v1 legacy)",
    )
    ap.add_argument(
        "--tensor-metadata", action="store_true", help="write .asmbin v3 per-tensor descriptors"
    )
    ap.add_argument(
        "--q4-tensors",
        default="",
        help="comma-separated tensor IDs to store as experimental Q4_0 (requires --tensor-metadata)",
    )
    args = ap.parse_args()
    q4_tensors = [int(value) for value in args.q4_tensors.split(",") if value]
    export_model(
        args.model_dir,
        args.out,
        args.max_seq_len,
        scale_dtype=args.scale_dtype,
        tensor_metadata=args.tensor_metadata,
        q4_tensors=q4_tensors,
    )


if __name__ == "__main__":
    main()
