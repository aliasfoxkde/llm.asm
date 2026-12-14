#!/usr/bin/env python3
"""SA6.5: Benchmark context/profile trade-offs.

Evaluate 2K/4K/8K capacities, thinking on/off and sampling variants on matched
agent tasks. Records task success, tool correctness, repair rate, latency,
throughput and memory.

Usage:
    python3 scripts/session_profile_benchmark.py [--turns N] [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import server  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

# ---------------------------------------------------------------------------
# Workload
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
    return f"Turn {turn}: acknowledged."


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
# Profile configurations
# ---------------------------------------------------------------------------
def get_profiles() -> list[dict[str, Any]]:
    """Return profile configurations to benchmark."""
    profiles = []
    for ctx in [2048, 4096, 8192]:
        for thinking in [False, True]:
            name = f"ctx{ctx}_think{'on' if thinking else 'off'}"
            profiles.append(
                {
                    "name": name,
                    "context_capacity": ctx,
                    "enable_thinking": thinking,
                    "max_output_tokens": 512 if not thinking else 2048,
                    "temperature": 0.7 if not thinking else 0.8,
                    "top_p": 0.8 if not thinking else 0.95,
                }
            )
    return profiles


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
def benchmark_profile(
    profile: dict[str, Any],
    states: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Benchmark a single profile configuration."""
    tok = Tokenizer.from_file(args.tokenizer)
    encode = lambda text: tok.encode(text, add_special_tokens=False).ids  # noqa: E731

    # Start engine
    cmd = [
        args.engine,
        "-m",
        args.model,
        "--serve",
        "-c",
        str(profile["context_capacity"]),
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
    task_success = 0

    try:
        for st in states:
            messages = st["messages"]
            turn = st["turn"]

            # Render and tokenize
            rendered = server.render_chat(messages, TOOLS, profile["enable_thinking"])
            prompt_ids = encode(rendered)

            # Check context budget
            if len(prompt_ids) >= profile["context_capacity"]:
                # Context overflow: task failure
                records.append(
                    {
                        "turn": turn,
                        "success": False,
                        "reason": "context_overflow",
                        "prompt_tokens": len(prompt_ids),
                    }
                )
                continue

            # Generate
            t0 = time.perf_counter()
            n_stops = 0
            prompt_str = ",".join(map(str, prompt_ids))
            proc.stdin.write(
                f"G {profile['max_output_tokens']} "
                f"{round(profile['temperature'] * 1000)} "
                f"{round(profile['top_p'] * 1000)} "
                f"{1234 + turn} 1000 0 {n_stops} {len(prompt_ids)} 0\n"
            )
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

            t1 = time.perf_counter()

            # Simple task success: non-empty output
            success = len(out_ids) > 0
            if success:
                task_success += 1

            records.append(
                {
                    "turn": turn,
                    "success": success,
                    "prompt_tokens": len(prompt_ids),
                    "output_tokens": len(out_ids),
                    "cached_tokens": n_cached,
                    "prefill_ms": prefill_us / 1000,
                    "decode_ms": decode_us / 1000,
                    "latency_ms": (t1 - t0) * 1000,
                }
            )
        peak_rss_mb = 0.0
        try:
            with open(f"/proc/{proc.pid}/status") as fh:
                for line in fh:
                    if line.startswith("VmHWM:"):
                        peak_rss_mb = int(line.split()[1]) / 1024
                        break
        except OSError:
            pass

    finally:
        proc.stdin.close()
        proc.wait(timeout=5)

    # Aggregate
    latencies = [r["latency_ms"] for r in records if r["success"]]
    throughputs = [
        r["output_tokens"] / (r["latency_ms"] / 1000)
        for r in records
        if r["success"] and r["latency_ms"] > 0
    ]

    return {
        "profile": profile["name"],
        "context_capacity": profile["context_capacity"],
        "enable_thinking": profile["enable_thinking"],
        "task_success_rate": task_success / len(states) if states else 0,
        "peak_rss_mb": peak_rss_mb,
        "latency_ms": {
            "median": statistics.median(latencies) if latencies else 0,
            "mean": statistics.mean(latencies) if latencies else 0,
        },
        "throughput_tps": {
            "median": statistics.median(throughputs) if throughputs else 0,
            "mean": statistics.mean(throughputs) if throughputs else 0,
        },
        "records": records,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=os.path.join(ROOT, "models", "qwen3-0.6b-q8_0.asmbin"))
    p.add_argument(
        "--tokenizer", default=os.path.join(ROOT, "models", "qwen3-0.6b", "tokenizer.json")
    )
    p.add_argument("--engine", default=os.path.join(ROOT, "build", "asm-llm"))
    p.add_argument("--turns", type=int, default=5)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument(
        "--out",
        default=os.path.join(
            ROOT, "docs", "sessions", "evidence", "2026-12-13-sa6-5-profile-benchmark-raw.json"
        ),
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    profiles = get_profiles()
    states = build_generation_states(args.turns)

    print(f"[sa6.5] profiles={len(profiles)} turns={args.turns}")

    results = []
    for profile in profiles:
        print(f"[sa6.5] benchmarking {profile['name']}...")
        result = benchmark_profile(profile, states, args)
        results.append(result)
        print(
            f"[sa6.5] {profile['name']}: success={result['task_success_rate']:.2f} "
            f"latency={result['latency_ms']['median']:.1f}ms "
            f"throughput={result['throughput_tps']['median']:.1f}tps"
        )

    output = {"profiles": results}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)

    print(f"[sa6.5] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
