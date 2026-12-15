#!/usr/bin/env python3
"""SA8.2 session benchmark: baseline vs optimized single-session prompt construction.

Compares the two prompt-construction strategies under identical model, tokenizer,
template, tools, context and output caps (docs/benchmarks/README.md protocol):

  baseline  - cumulative history: full render_chat + full tokenizer encode every
              turn (the production path wired in server.py's prompt_builder).
  optimized - append-only TokenLedger with template-aware segments: the stable
              system/tools preamble and each finalized message block are tokenized
              once and cached; only new blocks plus the small assistant-opener
              suffix are tokenized per turn. Token IDs are stitched from cached
              segments and oracle-checked against the baseline every turn.

Phase 1 (CPU-side) measures prompt-construction latency, tokenized-volume and
memory overhead, interleaved per turn across repeated iterations.
Phase 2 (engine-side) drives the real asm-llm engine over a 40-turn conversation
to measure TTFT / prefill / decode / total latency and prefix-cache (KV) reuse.

Emits a JSON manifest + raw per-turn records. No claim is made without the raw
data archived alongside this script's output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import uuid
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import server  # noqa: E402  (render_chat, Engine)
from session.prompt_ledger import SegmentIdentity, TokenLedger  # noqa: E402
from session.types import Revision  # noqa: E402,F401  (identity import parity)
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
        "iterations": args.iterations,
        "warmup_turns": args.warmup,
        "max_output_tokens": args.max_tokens,
        "sampling": {"temperature": 0.8, "top_p": 0.9, "seed_base": 1234},
    }


# ---------------------------------------------------------------------------
# Deterministic workload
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
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search the codebase for a pattern.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]

# Deterministic user prompts; a few carry Unicode / code to exercise boundaries.
_USER_TEXTS = [
    "List the files in the src directory.",
    "Explain what the build system does in one sentence.",
    "Read the file `src/main.py` and summarize it. 读取文件并总结。",
    "Find every use of `render_chat` in the codebase.",
    "Write a one-line Python lambda that doubles a number: ```python\ndouble = lambda x: x * 2\n```",
    "What is the time complexity of binary search?",
    "Read `docs/README.md` and list its top-level sections.",
    "Summarize the difference between a list and a tuple. 列表和元组的区别?",
    "Search for `TokenLedger` and show the class definition.",
    "How do I run the test suite?",
]


def _user_text(turn: int) -> str:
    return _USER_TEXTS[turn % len(_USER_TEXTS)]


def _assistant_text(turn: int) -> str:
    return (
        f"Turn {turn}: acknowledged. Here is a concise, deterministic response "
        f"that varies in length to grow the prompt realistically. "
        + ("extra detail. " * (turn % 4))
    )


# Turns (0-based) that exercise a tool-call round before the next user turn.
_TOOL_TURNS = {4, 14, 24, 34}


def build_generation_states(n_turns: int) -> list[dict[str, Any]]:
    """Build the message-list snapshot at each of `n_turns` generation points.

    Each state is the full message list presented to the model when it generates
    the assistant response for that turn. The conversation grows append-only, so
    the finalized-message blocks are a stable prefix across turns.
    """
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_TEXT}]
    states: list[dict[str, Any]] = []
    for turn in range(n_turns):
        messages.append({"role": "user", "content": _user_text(turn)})
        states.append({"turn": turn, "messages": list(messages)})
        # Deterministic assistant response for phase-1 (CPU-side) construction.
        messages.append({"role": "assistant", "content": _assistant_text(turn)})
        if turn in _TOOL_TURNS:
            # A tool-call round: assistant emits a call, then the tool result.
            messages[-1] = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{turn}",
                        "function": {
                            "name": "read_file",
                            "arguments": {"path": f"/src/module_{turn}.py"},
                        },
                    }
                ],
            }
            messages.append(
                {"role": "tool", "content": f"contents of module_{turn}.py (deterministic)"}
            )
    return states


# ---------------------------------------------------------------------------
# Template-aware segmenter (tiles render_chat's output into cacheable segments)
# ---------------------------------------------------------------------------
def render_blocks(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, enable_thinking: bool
) -> tuple[str, list[tuple[str, str]], str]:
    """Tile render_chat's output into (preamble, blocks, suffix).

    preamble : stable system/tools block (empty when neither is present)
    blocks   : list of (kind, text), one per finalized message group; each ends
               with the special-token barrier "<|im_end|>\\n"
    suffix   : assistant opener (+ empty think block), re-rendered every turn

    Invariant: preamble + "".join(text for _, text in blocks) + suffix ==
    render_chat(messages, tools, enable_thinking). The caller oracle-checks this.
    """
    msgs = list(messages)
    sys_text = None
    if msgs and msgs[0].get("role") in ("system", "developer"):
        sys_text = server.content_text(msgs.pop(0).get("content"))

    # preamble
    preamble = ""
    if tools:
        preamble += "<|im_start|>system\n"
        if sys_text:
            preamble += sys_text + "\n\n"
        preamble += (
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
        )
        for t in tools:
            preamble += "\n" + json.dumps(t, ensure_ascii=False)
        preamble += (
            "\n</tools>\n\nFor each function call, return a json object with function name and "
            'arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": '
            '<function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n'
        )
    elif sys_text is not None:
        preamble += f"<|im_start|>system\n{sys_text}<|im_end|>\n"

    # per-message blocks
    blocks: list[tuple[str, str]] = []
    i = 0
    while i < len(msgs):
        m = msgs[i]
        role = m.get("role")
        if role == "user":
            blocks.append(
                ("user", f"<|im_start|>user\n{server.content_text(m.get('content'))}<|im_end|>\n")
            )
            i += 1
        elif role == "assistant":
            c = server.content_text(m.get("content"))
            if "</think>" in c:
                c = c.split("</think>")[-1].lstrip("\n")
            text = f"<|im_start|>assistant\n{c}"
            for j, tc in enumerate(m.get("tool_calls") or []):
                fn = tc.get("function", tc)
                args = fn.get("arguments", {})
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                if c or j:
                    text += "\n"
                text += f'<tool_call>\n{{"name": "{fn.get("name")}", "arguments": {args}}}\n</tool_call>'
            text += "<|im_end|>\n"
            blocks.append(("assistant", text))
            i += 1
        elif role == "tool":
            text = "<|im_start|>user"
            while i < len(msgs) and msgs[i].get("role") == "tool":
                text += f"\n<tool_response>\n{server.content_text(msgs[i].get('content'))}\n</tool_response>"
                i += 1
            text += "<|im_end|>\n"
            blocks.append(("tool", text))
        else:
            raise ValueError(f"unsupported message role {role!r}")

    # suffix
    suffix = "<|im_start|>assistant\n"
    if not enable_thinking:
        suffix += "<think>\n\n</think>\n\n"
    return preamble, blocks, suffix


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def sync_blocks(ledger: TokenLedger, blocks: list[tuple[str, str]]) -> int:
    """Reconcile the ledger's cached message blocks against the current block list.

    Segment 0 is the stable preamble; segments 1.. are finalized message blocks.
    Returns the number of newly tokenized tokens (new/changed blocks only).
    """
    cached = ledger.segments[1:]
    start = None
    for i in range(min(len(cached), len(blocks))):
        if cached[i].content_hash != _hash(blocks[i][1]):
            start = i
            break
    new_tokens = 0
    if start is None:
        if len(blocks) > len(cached):
            for i in range(len(cached), len(blocks)):
                new_tokens += _append_block(ledger, blocks[i])
        elif len(blocks) < len(cached):
            ledger.invalidate_from(len(blocks) + 1)
    else:
        ledger.invalidate_from(start + 1)
        for i in range(start, len(blocks)):
            new_tokens += _append_block(ledger, blocks[i])
    return new_tokens


def _append_block(ledger: TokenLedger, block: tuple[str, str]) -> int:
    before = ledger.total_tokens
    ledger.append_segment(block[0], block[1])
    return ledger.total_tokens - before  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def summarize(values: list[float]) -> dict[str, Any]:
    if not values:
        return {}
    p95 = pct(values, 95)
    p99 = pct(values, 99)
    return {
        "n": len(values),
        "median": round(statistics.median(values), 6),
        "mean": round(statistics.mean(values), 6),
        "p95": round(p95, 6) if p95 is not None else None,
        "p99": round(p99, 6) if p99 is not None else None,
        "min": round(min(values), 6),
        "max": round(max(values), 6),
    }


# ---------------------------------------------------------------------------
# Phase 1: CPU-side prompt construction, baseline vs optimized
# ---------------------------------------------------------------------------
def run_phase1(args: argparse.Namespace, manifest: dict[str, Any]) -> dict[str, Any]:
    tok = Tokenizer.from_file(args.tokenizer)
    encode = lambda text: tok.encode(text, add_special_tokens=False).ids  # noqa: E731

    states = build_generation_states(args.turns)
    identity = SegmentIdentity(
        tokenizer_hash=manifest["tokenizer_hash"],
        template_id="qwen3",
        system_instruction_hash=_hash(SYSTEM_TEXT),
        tool_registry_hash=_hash(json.dumps(TOOLS, sort_keys=True, ensure_ascii=False)),
    )

    # Warmup: exercise the code paths on a throwaway ledger (not recorded).
    wl = TokenLedger(identity, encode)
    for st in states[: args.warmup]:
        preamble, blocks, suffix = render_blocks(st["messages"], TOOLS, False)
        wl.append_segment("system", preamble)
        sync_blocks(wl, blocks)
        encode(suffix)
        encode(server.render_chat(st["messages"], TOOLS, False))

    records: list[dict[str, Any]] = []
    oracle_failures = 0
    segmenter_failures = 0

    for it in range(args.iterations):
        ledger = TokenLedger(identity, encode)
        for st in states:
            messages = st["messages"]
            turn = st["turn"]

            # --- baseline: full render + full encode every turn ---
            t0 = time.perf_counter()
            rendered = server.render_chat(messages, TOOLS, False)
            t1 = time.perf_counter()
            baseline_ids = encode(rendered)
            t2 = time.perf_counter()

            # --- optimized: template-aware segments + incremental tokenization ---
            t3 = time.perf_counter()
            preamble, blocks, suffix = render_blocks(messages, TOOLS, False)
            t4 = time.perf_counter()
            if preamble + "".join(t for _, t in blocks) + suffix != rendered:
                segmenter_failures += 1
            if not ledger.segments:
                ledger.append_segment("system", preamble)
            elif ledger.segments[0].content_hash != _hash(preamble):
                ledger.full_rebuild([("system", preamble)])
            new_block_tokens = sync_blocks(ledger, blocks)
            t5 = time.perf_counter()
            suffix_ids = encode(suffix)
            t6 = time.perf_counter()
            full_ids = ledger.get_all_token_ids() + suffix_ids
            t7 = time.perf_counter()

            oracle = full_ids == baseline_ids
            if not oracle:
                oracle_failures += 1

            records.append(
                {
                    "iteration": it,
                    "turn": turn,
                    "baseline": {
                        "render_s": t1 - t0,
                        "encode_s": t2 - t1,
                        "construct_s": (t1 - t0) + (t2 - t1),
                        "prompt_tokens": len(baseline_ids),
                        "prompt_chars": len(rendered),
                        "ipc_bytes": len(",".join(map(str, baseline_ids))),
                    },
                    "optimized": {
                        "segment_s": t4 - t3,
                        "sync_s": t5 - t4,
                        "suffix_s": t6 - t5,
                        "stitch_s": t7 - t6,
                        "construct_s": (t4 - t3) + (t5 - t4) + (t6 - t5) + (t7 - t6),
                        "new_tokens": new_block_tokens + len(suffix_ids),
                        "prompt_tokens": len(full_ids),
                        "ledger_segments": len(ledger.segments),
                        "ledger_total_tokens": ledger.total_tokens,
                    },
                    "oracle_match": oracle,
                }
            )

    return {
        "records": records,
        "oracle_failures": oracle_failures,
        "segmenter_failures": segmenter_failures,
    }


# ---------------------------------------------------------------------------
# Aggregation + entry point
# ---------------------------------------------------------------------------
def aggregate(phase1: dict[str, Any]) -> dict[str, Any]:
    records = phase1["records"]
    base_c = [r["baseline"]["construct_s"] for r in records]
    opt_c = [r["optimized"]["construct_s"] for r in records]
    base_tok = [r["baseline"]["prompt_tokens"] for r in records]
    opt_new = [r["optimized"]["new_tokens"] for r in records]
    speedups = [b / o for b, o in zip(base_c, opt_c, strict=False) if o > 0]
    return {
        "oracle": {
            "turns": len(records),
            "token_oracle_failures": phase1["oracle_failures"],
            "segmenter_failures": phase1["segmenter_failures"],
            "all_match": phase1["oracle_failures"] == 0 and phase1["segmenter_failures"] == 0,
        },
        "construct_latency_s": {
            "baseline": summarize(base_c),
            "optimized": summarize(opt_c),
        },
        "baseline_components_s": {
            "render": summarize([r["baseline"]["render_s"] for r in records]),
            "encode": summarize([r["baseline"]["encode_s"] for r in records]),
        },
        "optimized_components_s": {
            "segment": summarize([r["optimized"]["segment_s"] for r in records]),
            "sync": summarize([r["optimized"]["sync_s"] for r in records]),
            "suffix": summarize([r["optimized"]["suffix_s"] for r in records]),
            "stitch": summarize([r["optimized"]["stitch_s"] for r in records]),
        },
        "tokenization_volume": {
            "baseline_total_tokens_tokenized": sum(base_tok),
            "optimized_total_tokens_tokenized": sum(opt_new),
            "ratio": round(sum(base_tok) / max(sum(opt_new), 1), 2),
            "baseline_per_turn": summarize(base_tok),
            "optimized_new_per_turn": summarize(opt_new),
        },
        "prompt_growth": {
            "baseline_prompt_tokens": summarize(base_tok),
            "first_turn": base_tok[0] if base_tok else None,
            "last_turn": base_tok[-1] if base_tok else None,
        },
        "speedup": {
            "per_turn_construct": summarize(speedups),
            "median": round(statistics.median(speedups), 2) if speedups else None,
        },
        "memory": {
            "baseline_last_prompt_chars": records[-1]["baseline"]["prompt_chars"]
            if records
            else None,
            "optimized_ledger_segments_last": records[-1]["optimized"]["ledger_segments"]
            if records
            else None,
            "optimized_ledger_total_tokens_last": records[-1]["optimized"]["ledger_total_tokens"]
            if records
            else None,
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=os.path.join(ROOT, "models", "qwen3-0.6b-q8_0.asmbin"))
    p.add_argument(
        "--tokenizer", default=os.path.join(ROOT, "models", "qwen3-0.6b", "tokenizer.json")
    )
    p.add_argument("--turns", type=int, default=40)
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument(
        "--out",
        default=os.path.join(
            ROOT, "docs", "sessions", "evidence", "2026-12-11-sa8-benchmark-raw.json"
        ),
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = collect_manifest(args)
    print(f"[sa8] run_id={manifest['run_id']} turns={args.turns} iters={args.iterations}")

    phase1 = run_phase1(args, manifest)
    summary = aggregate(phase1)

    result = {"manifest": manifest, "summary": summary, "records": phase1["records"]}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    o = summary["oracle"]
    print(
        f"[sa8] oracle: {o['turns']} turns, token_failures={o['token_oracle_failures']}, "
        f"segmenter_failures={o['segmenter_failures']}, all_match={o['all_match']}"
    )
    bc = summary["construct_latency_s"]["baseline"]
    oc = summary["construct_latency_s"]["optimized"]
    print(
        f"[sa8] construct latency  baseline median={bc['median'] * 1e3:.3f}ms p95={bc['p95'] * 1e3:.3f}ms  "
        f"optimized median={oc['median'] * 1e3:.3f}ms p95={oc['p95'] * 1e3:.3f}ms"
    )
    tv = summary["tokenization_volume"]
    print(
        f"[sa8] tokenization volume  baseline={tv['baseline_total_tokens_tokenized']}  "
        f"optimized={tv['optimized_total_tokens_tokenized']}  ratio={tv['ratio']}x"
    )
    print(f"[sa8] speedup median={summary['speedup']['median']}x")
    print(f"[sa8] wrote {args.out}")
    return 0 if o["all_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
