#!/usr/bin/env python3
"""SA3.6: Quantify tokenization and IPC overhead.

Compare full tokenization/full prompt pipe payload with segmented ledger and
suffix payload estimates. Records raw CPU timings and byte counts.

Usage:
    python3 scripts/session_ipc_overhead.py [--turns N] [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import server  # noqa: E402
from session.prompt_ledger import SegmentIdentity, TokenLedger  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

# ---------------------------------------------------------------------------
# Workload (reuse from session_benchmark)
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
# Template-aware segmenter (reuse from session_benchmark)
# ---------------------------------------------------------------------------
def render_blocks(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, enable_thinking: bool
) -> tuple[str, list[tuple[str, str]], str]:
    """Tile render_chat's output into (preamble, blocks, suffix)."""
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
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()[:16]


def sync_blocks(ledger: TokenLedger, blocks: list[tuple[str, str]]) -> int:
    """Reconcile the ledger's cached message blocks against the current block list."""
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
                before = ledger.total_tokens
                ledger.append_segment(blocks[i][0], blocks[i][1])
                new_tokens += ledger.total_tokens - before
        elif len(blocks) < len(cached):
            ledger.invalidate_from(len(blocks) + 1)
    else:
        ledger.invalidate_from(start + 1)
        for i in range(start, len(blocks)):
            before = ledger.total_tokens
            ledger.append_segment(blocks[i][0], blocks[i][1])
            new_tokens += ledger.total_tokens - before
    return new_tokens


# ---------------------------------------------------------------------------
# IPC overhead measurement
# ---------------------------------------------------------------------------
def measure_ipc_overhead(args: argparse.Namespace) -> dict[str, Any]:
    """Measure IPC overhead: full prompt payload vs segmented ledger + suffix."""
    tok = Tokenizer.from_file(args.tokenizer)
    encode = lambda text: tok.encode(text, add_special_tokens=False).ids  # noqa: E731

    states = build_generation_states(args.turns)

    identity = SegmentIdentity(
        tokenizer_hash="test",
        template_id="qwen3",
        system_instruction_hash=_hash(SYSTEM_TEXT),
        tool_registry_hash=_hash(json.dumps(TOOLS, sort_keys=True)),
    )

    records: list[dict[str, Any]] = []

    for st in states:
        messages = st["messages"]
        turn = st["turn"]

        # --- Baseline: full render + full tokenize + full IPC payload ---
        t0 = time.perf_counter()
        rendered = server.render_chat(messages, TOOLS, False)
        t1 = time.perf_counter()
        baseline_ids = encode(rendered)
        t2 = time.perf_counter()
        # IPC payload: comma-separated token IDs
        baseline_payload = ",".join(map(str, baseline_ids))
        t3 = time.perf_counter()

        # --- Optimized: segmented ledger + suffix ---
        t4 = time.perf_counter()
        preamble, blocks, suffix = render_blocks(messages, TOOLS, False)
        t5 = time.perf_counter()

        # Build or update ledger
        if turn == 0:
            ledger = TokenLedger(identity, encode)
            ledger.append_segment("system", preamble)
            sync_blocks(ledger, blocks)
        else:
            # Reuse ledger from previous turn (simulated by rebuilding each time for this test)
            ledger = TokenLedger(identity, encode)
            ledger.append_segment("system", preamble)
            sync_blocks(ledger, blocks)

        t6 = time.perf_counter()
        suffix_ids = encode(suffix)
        t7 = time.perf_counter()
        optimized_ids = ledger.get_all_token_ids() + suffix_ids
        t8 = time.perf_counter()
        # IPC payload: only new tokens (suffix) + ledger state reference
        optimized_payload = ",".join(map(str, suffix_ids))
        t9 = time.perf_counter()

        # Verify oracle
        oracle_match = optimized_ids == baseline_ids

        records.append(
            {
                "turn": turn,
                "baseline": {
                    "render_s": t1 - t0,
                    "tokenize_s": t2 - t1,
                    "serialize_s": t3 - t2,
                    "total_s": (t1 - t0) + (t2 - t1) + (t3 - t2),
                    "prompt_tokens": len(baseline_ids),
                    "payload_bytes": len(baseline_payload.encode()),
                },
                "optimized": {
                    "segment_s": t5 - t4,
                    "ledger_s": t6 - t5,
                    "suffix_tokenize_s": t7 - t6,
                    "stitch_s": t8 - t7,
                    "serialize_s": t9 - t8,
                    "total_s": (t5 - t4) + (t6 - t5) + (t7 - t6) + (t8 - t7) + (t9 - t8),
                    "new_tokens": len(suffix_ids),
                    "payload_bytes": len(optimized_payload.encode()),
                    "ledger_segments": len(ledger.segments),
                },
                "oracle_match": oracle_match,
            }
        )

    return {"records": records}


def summarize(values: list[float]) -> dict[str, Any]:
    if not values:
        return {}
    s = sorted(values)
    n = len(s)
    return {
        "n": n,
        "median": round(statistics.median(values), 6),
        "mean": round(statistics.mean(values), 6),
        "p95": round(s[min(int(n * 0.95), n - 1)], 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
    }


def aggregate(result: dict[str, Any]) -> dict[str, Any]:
    records = result["records"]
    base_total = [r["baseline"]["total_s"] for r in records]
    opt_total = [r["optimized"]["total_s"] for r in records]
    speedups = [b / o for b, o in zip(base_total, opt_total, strict=False) if o > 0]

    return {
        "oracle": {
            "turns": len(records),
            "all_match": all(r["oracle_match"] for r in records),
        },
        "baseline_total_s": summarize(base_total),
        "optimized_total_s": summarize(opt_total),
        "speedup": {
            "median": round(statistics.median(speedups), 2) if speedups else None,
            "mean": round(statistics.mean(speedups), 2) if speedups else None,
        },
        "payload_bytes": {
            "baseline_total": sum(r["baseline"]["payload_bytes"] for r in records),
            "optimized_total": sum(r["optimized"]["payload_bytes"] for r in records),
            "ratio": round(
                sum(r["baseline"]["payload_bytes"] for r in records)
                / max(sum(r["optimized"]["payload_bytes"] for r in records), 1),
                2,
            ),
        },
        "tokenization_volume": {
            "baseline_total": sum(r["baseline"]["prompt_tokens"] for r in records),
            "optimized_new": sum(r["optimized"]["new_tokens"] for r in records),
            "ratio": round(
                sum(r["baseline"]["prompt_tokens"] for r in records)
                / max(sum(r["optimized"]["new_tokens"] for r in records), 1),
                2,
            ),
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--tokenizer", default=os.path.join(ROOT, "models", "qwen3-0.6b", "tokenizer.json")
    )
    p.add_argument("--turns", type=int, default=20)
    p.add_argument(
        "--out",
        default=os.path.join(
            ROOT, "docs", "sessions", "evidence", "2026-12-13-sa3-6-ipc-overhead-raw.json"
        ),
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print(f"[sa3.6] turns={args.turns}")

    result = measure_ipc_overhead(args)
    summary = aggregate(result)

    output = {"summary": summary, "records": result["records"]}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)

    o = summary["oracle"]
    print(f"[sa3.6] oracle: {o['turns']} turns, all_match={o['all_match']}")
    print(f"[sa3.6] baseline total median={summary['baseline_total_s']['median'] * 1e3:.3f}ms")
    print(f"[sa3.6] optimized total median={summary['optimized_total_s']['median'] * 1e3:.3f}ms")
    print(f"[sa3.6] speedup median={summary['speedup']['median']}x")
    pb = summary["payload_bytes"]
    print(
        f"[sa3.6] payload bytes: baseline={pb['baseline_total']} optimized={pb['optimized_total']} ratio={pb['ratio']}x"
    )
    tv = summary["tokenization_volume"]
    print(
        f"[sa3.6] tokenization volume: baseline={tv['baseline_total']} optimized={tv['optimized_new']} ratio={tv['ratio']}x"
    )
    print(f"[sa3.6] wrote {args.out}")
    return 0 if o["all_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
