#!/usr/bin/env python3
"""Perplexity of an llm.asm binary, computed the way llama.cpp's llama-perplexity does.

The text is tokenized with the HF tokenizer, split into chunks of n_ctx tokens,
each chunk is prefilled with --dump-all-logits, and only the second half of each
chunk is scored (logits[j] -> token[j+1] for j in [n_ctx/2, n_ctx-1)), so the
numbers are directly comparable with `llama-perplexity -c <n_ctx> --chunks <n>`.

Usage:
  ppl_eval.py --bin build/asm-llm-gpu --model models/tb17-q8_0.asmbin \
              --tokenizer models/tb17-q2/tokenizer.json \
              --text ~/LLM/eval/data/wikitext-2-raw/wiki.test.raw --chunks 40
"""
import argparse, math, os, subprocess, sys, tempfile, time
import numpy as np
from tokenizers import Tokenizer


def log_softmax_rows(x):
    x = x.astype(np.float64)
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--chunks", type=int, default=40)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--tmpdir", help="where the per-chunk logits dump goes (~0.3 GB at ctx 512); "
                    "default: the system temp dir (often a RAM-backed tmpfs)")
    ap.add_argument("--ref-bin", help="second binary (e.g. build/asm-llm-ref): also report its PPL, "
                    "mean KL(ref || bin) and top-1 agreement on the same tokens")
    a = ap.parse_args()

    tok = Tokenizer.from_file(a.tokenizer)
    text = open(a.text, encoding="utf-8").read()
    ids = tok.encode(text, add_special_tokens=False).ids
    n_chunks = min(a.chunks, len(ids) // a.ctx)
    first = a.ctx // 2
    print(f"{len(ids)} tokens, {n_chunks} chunks x {a.ctx}, scoring {a.ctx - 1 - first}/chunk", flush=True)

    nll, nll_ref, kl, agree, cnt = [], [], [], 0, 0
    t0 = time.time()
    with tempfile.TemporaryDirectory(dir=a.tmpdir) as td:
        dump = os.path.join(td, "logits.bin")

        def run(binary, chunk):
            cmd = [binary, "-m", a.model, "--raw", "-n", "1", "-c", str(a.ctx + 8), "-t", str(a.threads),
                   "--tokens", ",".join(map(str, chunk)), "--dump-all-logits", dump]
            r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if r.returncode != 0:
                sys.exit(f"{binary} failed:\n{r.stderr}")
            lg = np.fromfile(dump, np.float32)
            if lg.size % a.ctx:
                sys.exit(f"{binary}: truncated logits dump ({lg.size * 4} bytes) - disk full?")
            lg = lg.reshape(a.ctx, -1)[first:a.ctx - 1]
            return log_softmax_rows(lg)

        for c in range(n_chunks):
            chunk = ids[c * a.ctx:(c + 1) * a.ctx]
            tgt = np.array(chunk[first + 1:a.ctx])
            rows = np.arange(len(tgt))
            lp = run(a.bin, chunk)
            nll.extend(-lp[rows, tgt])
            cnt += len(tgt)
            msg = f"[{c + 1}]{math.exp(np.mean(nll)):.4f}"
            if a.ref_bin:
                lr = run(a.ref_bin, chunk)
                nll_ref.extend(-lr[rows, tgt])
                kl.extend((np.exp(lr) * (lr - lp)).sum(axis=1))
                agree += int((lr.argmax(axis=1) == lp.argmax(axis=1)).sum())
                msg += f"/{math.exp(np.mean(nll_ref)):.4f}"
            print(msg, end=" ", flush=True)
    print()

    def report(name, v):
        v = np.array(v)
        # llama-perplexity reports PPL +/- the standard error propagated from ln(PPL)
        ppl = math.exp(v.mean())
        print(f"{name}: PPL = {ppl:.4f} +/- {ppl * v.std(ddof=1) / math.sqrt(len(v)):.4f}")

    report(a.bin, nll)
    if a.ref_bin:
        report(a.ref_bin, nll_ref)
        print(f"mean KL(ref || bin) = {np.mean(kl):.3e}, max = {np.max(kl):.3e}, "
              f"top-1 agreement = {100 * agree / cnt:.2f}%")
    print(f"{cnt} tokens scored in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
