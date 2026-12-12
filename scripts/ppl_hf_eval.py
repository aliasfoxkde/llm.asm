#!/usr/bin/env python3
"""Reference perplexity for a local Hugging Face causal language model."""

import argparse
import hashlib
import json
import math
import time

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--ctx", type=int, default=512)
    parser.add_argument("--chunks", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    with open(args.text, encoding="utf-8") as stream:
        text = stream.read()
    token_ids = tokenizer.encode(text, add_special_tokens=False).ids
    chunk_count = min(args.chunks, len(token_ids) // args.ctx)
    first = args.ctx // 2
    scored_per_chunk = args.ctx - 1 - first
    if chunk_count < 1:
        raise SystemExit("text is shorter than one context window")

    model = AutoModelForCausalLM.from_pretrained(
        args.reference_dir, dtype=torch.float32, local_files_only=True
    )
    model.eval()
    nll = []
    started = time.perf_counter()
    for index in range(chunk_count):
        chunk = token_ids[index * args.ctx : (index + 1) * args.ctx]
        inputs = torch.tensor([chunk], dtype=torch.long)
        mask = torch.ones_like(inputs)
        with torch.no_grad():
            logits = model(inputs, attention_mask=mask).logits[0, first : args.ctx - 1]
            targets = torch.tensor(chunk[first + 1 : args.ctx], dtype=torch.long)
            losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
        nll.extend(losses.double().cpu().numpy().tolist())
        del logits, losses
        print(
            f"[{index + 1}/{chunk_count}] cumulative_ppl={math.exp(float(np.mean(nll))):.4f}",
            flush=True,
        )

    values = np.asarray(nll, dtype=np.float64)
    mean = float(values.mean())
    ppl = math.exp(mean)
    standard_error = float(values.std(ddof=1) / math.sqrt(len(values)))
    report = {
        "reference_safetensors_sha256": sha256(f"{args.reference_dir}/model.safetensors"),
        "tokenizer_sha256": sha256(args.tokenizer),
        "text_sha256": sha256(args.text),
        "tokens_in_text": len(token_ids),
        "context_tokens": args.ctx,
        "chunks": chunk_count,
        "tokens_scored": len(values),
        "torch_threads": args.threads,
        "ppl": ppl,
        "ppl_standard_error": ppl * standard_error,
        "elapsed_seconds": time.perf_counter() - started,
    }
    with open(args.report, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
