#!/usr/bin/env python3
"""SA0.4: Measure existing single-engine baseline with CPU fixture.

Records render, tokenize, prompt-token count, cached-token count, queue wait,
prefill/decode and memory. Writes raw manifest and repeatable command.

Usage:
    python3 scripts/session_baseline.py [--turns N] [--out PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
import uuid
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import server  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10
        ).stdout.strip()
    except Exception:
        return ""


def _file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()[:16]


def collect_manifest(args: argparse.Namespace) -> dict[str, Any]:
    cpu_model = ""
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            if line.startswith("Model name"):
                cpu_model = line.split(":", 1)[1].strip()
    except Exception:
        pass
    return {
        "run_id": uuid.uuid4().hex[:12],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "branch": _git("branch", "--show-current"),
        "os": f"{platform.system()} {platform.release()}",
        "kernel": platform.release(),
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "tokenizers": Tokenizer.__module__,
        "model_path": args.model,
        "model_hash": _file_hash(args.model),
        "tokenizer_path": args.tokenizer,
        "tokenizer_hash": _file_hash(args.tokenizer),
        "template": "qwen3",
        "engine_bin": os.path.join(ROOT, "build", "asm-llm"),
        "engine_bin_hash": _file_hash(os.path.join(ROOT, "build", "asm-llm")),
        "threads": args.threads,
        "ctx": args.ctx,
        "turns": args.turns,
    }


# ---------------------------------------------------------------------------
# Deterministic workload (reuse from session_benchmark)
# ---------------------------------------------------------------------------
SYSTEM_TEXT = "You are a helpful coding assistant. Be concise and correct."

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the repository.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
]

_USER_TEXTS = [
    "List the files in the src directory.",
    "Explain what the build system does in one sentence.",
    "Read the file `src/main.py` and summarize it.",
    "Find every use of `render_chat` in the codebase.",
    "What is the time complexity of binary search?",
]


def _user_text(turn: int) -> str:
    return _USER_TEXTS[turn % len(_USER_TEXTS)]


def _assistant_text(turn: int) -> str:
    return (
        f"Turn {turn}: acknowledged. Here is a concise, deterministic response "
        f"that varies in length to grow the prompt realistically. "
        + ("extra detail. " * (turn % 4))
    )


def build_generation_states(n_turns: int) -> list[dict[str, Any]]:
    """Build the message-list snapshot at each of `n_turns` generation points."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_TEXT}]
    states: list[dict[str, Any]] = []
    for turn in range(n_turns):
        messages.append({"role": "user", "content": _user_text(turn)})
        states.append({"turn": turn, "messages": list(messages)})
        messages.append({"role": "assistant", "content": _assistant_text(turn)})
    return states


# ---------------------------------------------------------------------------
# Baseline measurement
# ---------------------------------------------------------------------------
def measure_baseline(args: argparse.Namespace, manifest: dict[str, Any]) -> dict[str, Any]:
    """Measure baseline metrics: render, tokenize, prompt tokens, cached tokens,
    prefill/decode, memory."""
    tok = Tokenizer.from_file(args.tokenizer)
    encode = lambda text: tok.encode(text, add_special_tokens=False).ids  # noqa: E731

    states = build_generation_states(args.turns)

    # Start engine
    cmd = [
        args.engine,
        "-m",
        args.model,
        "--serve",
        "-c",
        str(args.ctx),
        "-t",
        str(args.threads),
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None

    # Wait for READY
    line = proc.stdout.readline().strip()
    if not line.startswith("READY"):
        raise RuntimeError(f"Engine failed to start: {line}")

    records: list[dict[str, Any]] = []
    memory_samples: list[int] = []

    try:
        for st in states:
            messages = st["messages"]
            turn = st["turn"]

            # --- CPU-side: render + tokenize ---
            t0 = time.perf_counter()
            rendered = server.render_chat(messages, TOOLS, False)
            t1 = time.perf_counter()
            prompt_ids = encode(rendered)
            t2 = time.perf_counter()

            # --- Engine-side: generate ---
            t3 = time.perf_counter()
            # Send prompt: G <max_tokens> <temp*1000> <top_p*1000> <seed> <penalty*1000> <lp> <n_stops> <n_ids> <chooser>
            # Body: comma-separated token IDs
            n_stops = 0
            prompt_str = ",".join(map(str, prompt_ids))
            proc.stdin.write(f"G 32 800 900 {1234 + turn} 1000 0 {n_stops} {len(prompt_ids)} 0\n")
            proc.stdin.write(prompt_str + "\n")
            proc.stdin.flush()

            # Read events
            n_cached = 0
            out_ids = []
            prefill_us = 0
            decode_us = 0

            while True:
                line = proc.stdout.readline().strip()
                if not line:
                    break
                f = line.split()
                if f[0] == "P":
                    n_cached = int(f[1])
                elif f[0] == "T":
                    out_ids.append(int(f[1]))
                elif f[0] == "E":
                    prefill_us = int(f[3])
                    decode_us = int(f[4])
                    break
                elif f[0] == "X":
                    # Error
                    break

            t4 = time.perf_counter()

            # --- Memory sample ---
            mem_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            memory_samples.append(mem_rss)

            records.append(
                {
                    "turn": turn,
                    "render_s": t1 - t0,
                    "tokenize_s": t2 - t1,
                    "generate_s": t4 - t3,
                    "prompt_tokens": len(prompt_ids),
                    "prompt_chars": len(rendered),
                    "cached_tokens": n_cached,
                    "output_tokens": len(out_ids),
                    "prefill_ms": prefill_us / 1000,
                    "decode_ms": decode_us / 1000,
                    "memory_rss_kb": mem_rss,
                }
            )

    finally:
        proc.stdin.close()
        proc.wait(timeout=5)

    return {
        "records": records,
        "memory_samples": memory_samples,
    }


def summarize(values: list[float]) -> dict[str, Any]:
    if not values:
        return {}
    s = sorted(values)
    n = len(s)
    p95_idx = int(n * 0.95)
    p99_idx = int(n * 0.99)
    return {
        "n": n,
        "median": round(statistics.median(values), 6),
        "mean": round(statistics.mean(values), 6),
        "p95": round(s[min(p95_idx, n - 1)], 6),
        "p99": round(s[min(p99_idx, n - 1)], 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
    }


def aggregate(result: dict[str, Any]) -> dict[str, Any]:
    records = result["records"]
    return {
        "render_s": summarize([r["render_s"] for r in records]),
        "tokenize_s": summarize([r["tokenize_s"] for r in records]),
        "generate_s": summarize([r["generate_s"] for r in records]),
        "prefill_ms": summarize([r["prefill_ms"] for r in records]),
        "decode_ms": summarize([r["decode_ms"] for r in records]),
        "prompt_tokens": {
            "first": records[0]["prompt_tokens"] if records else None,
            "last": records[-1]["prompt_tokens"] if records else None,
            "total": sum(r["prompt_tokens"] for r in records),
        },
        "cached_tokens": {
            "total": sum(r["cached_tokens"] for r in records),
            "median": summarize([r["cached_tokens"] for r in records])["median"],
        },
        "output_tokens": {
            "total": sum(r["output_tokens"] for r in records),
            "median": summarize([r["output_tokens"] for r in records])["median"],
        },
        "memory_rss_kb": {
            "first": result["memory_samples"][0] if result["memory_samples"] else None,
            "last": result["memory_samples"][-1] if result["memory_samples"] else None,
            "max": max(result["memory_samples"]) if result["memory_samples"] else None,
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=os.path.join(ROOT, "models", "qwen3-0.6b-q8_0.asmbin"))
    p.add_argument(
        "--tokenizer", default=os.path.join(ROOT, "models", "qwen3-0.6b", "tokenizer.json")
    )
    p.add_argument("--engine", default=os.path.join(ROOT, "build", "asm-llm"))
    p.add_argument("--turns", type=int, default=10)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument(
        "--out",
        default=os.path.join(
            ROOT, "docs", "sessions", "evidence", "2026-12-13-sa0-baseline-raw.json"
        ),
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = collect_manifest(args)
    print(f"[sa0.4] run_id={manifest['run_id']} turns={args.turns}")

    result = measure_baseline(args, manifest)
    summary = aggregate(result)

    output = {"manifest": manifest, "summary": summary, "records": result["records"]}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)

    print(f"[sa0.4] render median={summary['render_s']['median'] * 1e3:.3f}ms")
    print(f"[sa0.4] tokenize median={summary['tokenize_s']['median'] * 1e3:.3f}ms")
    print(f"[sa0.4] generate median={summary['generate_s']['median'] * 1e3:.3f}ms")
    print(f"[sa0.4] prefill median={summary['prefill_ms']['median']:.3f}ms")
    print(f"[sa0.4] decode median={summary['decode_ms']['median']:.3f}ms")
    print(
        f"[sa0.4] prompt tokens: first={summary['prompt_tokens']['first']} last={summary['prompt_tokens']['last']}"
    )
    print(f"[sa0.4] cached tokens total={summary['cached_tokens']['total']}")
    print(
        f"[sa0.4] memory RSS: first={summary['memory_rss_kb']['first']}KB last={summary['memory_rss_kb']['last']}KB"
    )
    print(f"[sa0.4] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
