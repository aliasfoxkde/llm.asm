#!/usr/bin/env python3
"""Compare an .asmbin model's prefill logits with its BF16/F16 HF source."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def log_softmax(values):
    values = values.astype(np.float64)
    maximum = values.max()
    return values - maximum - np.log(np.exp(values - maximum).sum())


def compare(reference, candidate):
    ref64 = reference.astype(np.float64)
    cand64 = candidate.astype(np.float64)
    ref_logp = log_softmax(reference)
    cand_logp = log_softmax(candidate)
    ref_prob = np.exp(ref_logp)
    return {
        "max_abs_error": float(np.max(np.abs(reference - candidate))),
        "mean_abs_error": float(np.mean(np.abs(reference - candidate))),
        "rmse": float(np.sqrt(np.mean((ref64 - cand64) ** 2))),
        "cosine": float(np.dot(ref64, cand64) / (np.linalg.norm(ref64) * np.linalg.norm(cand64))),
        "kl_reference_to_candidate": float(np.sum(ref_prob * (ref_logp - cand_logp))),
        "top1_match": bool(reference.argmax() == candidate.argmax()),
        "top5_overlap": len(set(np.argsort(reference)[-5:]) & set(np.argsort(candidate)[-5:])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Q8/Q4 .asmbin candidate")
    parser.add_argument("--reference-dir", required=True, help="Local BF16/F16 Hugging Face model")
    parser.add_argument("--binary", required=True, help="Production asm-llm binary")
    parser.add_argument(
        "--prompts-json", required=True, help="JSON array of non-empty token-ID arrays"
    )
    parser.add_argument("--report", required=True, help="Output JSON report")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--min-mean-cosine", type=float, default=0.99)
    parser.add_argument("--min-top1-agreement", type=float, default=0.95)
    args = parser.parse_args()

    with open(args.prompts_json, encoding="utf-8") as stream:
        prompts = json.load(stream)
    if (
        not isinstance(prompts, list)
        or not prompts
        or any(
            not isinstance(row, list) or not row or any(not isinstance(token, int) for token in row)
            for row in prompts
        )
    ):
        raise SystemExit("prompts JSON must be a non-empty array of non-empty integer arrays")

    torch.set_num_threads(args.torch_threads)
    reference = AutoModelForCausalLM.from_pretrained(
        args.reference_dir, dtype=torch.float32, local_files_only=True
    )
    reference.eval()

    results = []
    with tempfile.TemporaryDirectory() as directory:
        for index, prompt_ids in enumerate(prompts):
            dump_path = os.path.join(directory, f"logits-{index}.f32")
            cmd = [
                args.binary,
                "-m",
                args.model,
                "--raw",
                "--tokens",
                ",".join(map(str, prompt_ids)),
                "-n",
                "1",
                "-t",
                str(args.threads),
                "--dump-logits",
                dump_path,
            ]
            start = time.perf_counter()
            proc = subprocess.run(cmd, capture_output=True, text=True)
            elapsed = time.perf_counter() - start
            if proc.returncode:
                raise SystemExit(f"assembly inference failed ({proc.returncode}): {proc.stderr}")
            candidate = np.fromfile(dump_path, dtype="<f4")
            input_ids = torch.tensor([prompt_ids], dtype=torch.long)
            attention_mask = torch.ones_like(input_ids)
            with torch.no_grad():
                expected = (
                    reference(input_ids, attention_mask=attention_mask)
                    .logits[0, -1]
                    .float()
                    .numpy()
                )
            if candidate.shape != expected.shape:
                raise SystemExit(
                    f"logit shape mismatch: asm={candidate.shape}, reference={expected.shape}"
                )
            results.append(
                {
                    "index": index,
                    "prompt_tokens": len(prompt_ids),
                    "assembly_elapsed_seconds": elapsed,
                    **compare(expected, candidate),
                }
            )

    mean_cosine = float(np.mean([row["cosine"] for row in results]))
    top1_agreement = float(np.mean([row["top1_match"] for row in results]))
    passed = mean_cosine >= args.min_mean_cosine and top1_agreement >= args.min_top1_agreement
    report = {
        "model_sha256": sha256(args.model),
        "reference_model_safetensors_sha256": sha256(
            os.path.join(args.reference_dir, "model.safetensors")
        ),
        "binary_sha256": sha256(args.binary),
        "prompt_ids_sha256": sha256(args.prompts_json),
        "threads": args.threads,
        "torch_threads": args.torch_threads,
        "thresholds": {
            "min_mean_cosine": args.min_mean_cosine,
            "min_top1_agreement": args.min_top1_agreement,
        },
        "summary": {
            "mean_cosine": mean_cosine,
            "minimum_cosine": min(row["cosine"] for row in results),
            "top1_agreement": top1_agreement,
            "passed": passed,
        },
        "prompts": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report["summary"], indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
