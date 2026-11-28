#!/usr/bin/env python3
"""
OpenAI-compatible HTTP server for llm.asm (Qwen3 models).

  python3 scripts/server.py --model models/tb17-q8_0-yarn.asmbin (or a ternary .gguf, converted once) \
      --tokenizer models/tb17-q2/tokenizer.json [--engines 2] [--port 8080] [--api-key KEY]

Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions.
Supported request fields: messages (system / user / assistant with tool_calls / tool), tools,
tool_choice ("none" | "auto" | "required" | a named function), max_tokens /
max_completion_tokens, temperature, top_p, seed, stop, stream (SSE), logprobs, top_logprobs,
repetition_penalty (HF semantics; defaults: temperature 0.7, top_p 0.8),
response_format {"type": "json_object" | "json_schema"} (output constrained to one valid JSON object by
grammar-guided decoding; a json_schema is passed to the model as an instruction, not enforced), chat_template_kwargs.enable_thinking (Qwen3 reasoning; the
reasoning is returned in message.reasoning_content). n must be 1.

Each engine is one `asm-llm-gpu --serve` process (model + KV cache in VRAM, ~2 GB at 4K context).
Requests go to a free engine, preferring the one whose KV cache shares the longest token prefix
with the prompt (multi-turn chats only prefill the new turn). An engine that dies (e.g. a CUDA
error) is restarted; the request it was serving fails with HTTP 500.
Only the Python standard library and `tokenizers` (HF) are needed.
"""
import argparse, json, os, re, subprocess, sys, threading, time, uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tokenizers import Tokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


class JsonPrefix:
    """Incremental validator: is the text so far a prefix of one JSON object (RFC 8259)?
    feed(ch) -> False when ch cannot continue a valid document. `done` once the object closed.
    Runs of whitespace outside strings are capped (keeps a sampled model from padding forever)."""
    MAX_WS = 24

    def __init__(self, top_object=True):
        self.stack = []          # '{' / '['
        self.state = "obj_start" if top_object else "value"
        self.str_key = False
        self.esc = 0             # 0, 1 after '\', 2..5 inside \\uXXXX
        self.lit = ""            # remaining letters of true / false / null
        self.ws = 0
        self.done = False

    def copy(self):
        c = JsonPrefix.__new__(JsonPrefix)
        c.__dict__ = {**self.__dict__, "stack": list(self.stack)}
        return c

    def _after_value(self):
        if not self.stack:
            self.done = True
            self.state = "end"
        else:
            self.state = "obj_next" if self.stack[-1] == "{" else "arr_next"

    def feed(self, ch):
        st = self.state
        if self.done:
            return ch in " \t\r\n" and self._ws()
        if st == "string":
            if self.esc == 1:
                if ch == "u":
                    self.esc = 2
                    return True
                self.esc = 0
                return ch in '"\\/bfnrt'
            if self.esc >= 2:
                if ch not in "0123456789abcdefABCDEF":
                    return False
                self.esc = 0 if self.esc == 5 else self.esc + 1
                return True
            if ch == "\\":
                self.esc = 1
                return True
            if ch == '"':
                if self.str_key:
                    self.state = "colon"
                else:
                    self._after_value()
                return True
            return ord(ch) >= 0x20
        if st.startswith("num"):
            if self._num(ch):
                return True
            if st not in ("num_int0", "num_int", "num_frac", "num_exp"):
                return False         # number cannot end here
            self._after_value()
            return self.feed(ch)
        if st == "lit":
            if ch != self.lit[0]:
                return False
            self.lit = self.lit[1:]
            if not self.lit:
                self._after_value()
            return True
        if ch in " \t\r\n":
            return self._ws()
        self.ws = 0
        if st == "obj_start":          # top level: only an object
            if ch == "{":
                self.stack.append("{")
                self.state = "key_or_end"
                return True
            return False
        if st in ("key_or_end", "key"):
            if ch == '"':
                self.state, self.str_key = "string", True
                return True
            if ch == "}" and st == "key_or_end":
                self.stack.pop()
                self._after_value()
                return True
            return False
        if st == "colon":
            if ch == ":":
                self.state = "value"
                return True
            return False
        if st in ("value", "value_or_end"):
            if ch == "]" and st == "value_or_end":
                self.stack.pop()
                self._after_value()
                return True
            return self._value(ch)
        if st in ("obj_next", "arr_next"):
            if ch == ",":
                self.state = "key" if st == "obj_next" else "value"
                return True
            if ch == ("}" if st == "obj_next" else "]"):
                self.stack.pop()
                self._after_value()
                return True
            return False
        return False

    def _ws(self):
        self.ws += 1
        return self.ws <= self.MAX_WS

    def _value(self, ch):
        if ch == "{":
            self.stack.append("{")
            self.state = "key_or_end"
        elif ch == "[":
            self.stack.append("[")
            self.state = "value_or_end"
        elif ch == '"':
            self.state, self.str_key = "string", False
        elif ch == "-":
            self.state = "num_sign"
        elif ch == "0":
            self.state = "num_int0"
        elif ch in "123456789":
            self.state = "num_int"
        elif ch in "tfn":
            self.state, self.lit = "lit", {"t": "rue", "f": "alse", "n": "ull"}[ch]
        else:
            return False
        if len(self.stack) > 64:
            return False
        return True

    def _num(self, ch):
        st = self.state
        d = ch in "0123456789"
        nxt = {("num_sign", True): "num_int0" if ch == "0" else "num_int",
               ("num_int", True): "num_int", ("num_frac0", True): "num_frac", ("num_frac", True): "num_frac",
               ("num_esign", True): "num_exp", ("num_exp0", True): "num_exp", ("num_exp", True): "num_exp"}.get((st, d))
        if nxt:
            self.state = nxt
            return True
        if ch == "." and st in ("num_int0", "num_int"):
            self.state = "num_frac0"
            return True
        if ch in "eE" and st in ("num_int0", "num_int", "num_frac"):
            self.state = "num_exp0"
            return True
        if ch in "+-" and st == "num_exp0":
            self.state = "num_esign"
            return True
        return False


class EngineError(RuntimeError):
    pass


class Engine:
    """One --serve process. Not thread-safe: the pool hands it to one request at a time."""

    def __init__(self, idx, cmd):
        self.idx, self.cmd = idx, cmd
        self.cached = []            # token ids whose KV the engine holds (prompt + output)
        self.proc = None
        self.start()

    def start(self):
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)
        line = self.proc.stdout.readline()
        if not line.startswith("READY"):
            raise EngineError(f"engine {self.idx} failed to start: {line!r}")
        _, self.max_seq, self.vocab = line.split()
        self.max_seq, self.vocab = int(self.max_seq), int(self.vocab)
        self.cached = []

    def alive(self):
        return self.proc and self.proc.poll() is None

    def generate(self, ids, max_tokens, temperature, top_p, seed, penalty, lp, stops, chooser=None):
        """Yields ("P", n_cached) once, ("T", id, lp_info) per token, ("E", reason, n_gen, pf_us, dec_us).
        chooser(candidates) -> token id: constrained decoding; candidates = [(id, logit), ...] (best first)."""
        hdr = (f"G {max_tokens} {round(temperature * 1000)} {round(top_p * 1000)} {seed} "
               f"{round(penalty * 1000)} {lp} {len(stops)} {len(ids)} {1 if chooser else 0}\n")
        body = "".join(s.encode().hex() + "\n" for s in stops) + ",".join(map(str, ids)) + "\n"
        out = []
        try:
            self.proc.stdin.write(hdr + body)
            self.proc.stdin.flush()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise EngineError("engine exited")
                f = line.split()
                if f[0] == "C":
                    n = int(f[1])
                    cands = [(int(f[2 + 2 * j]), int(f[3 + 2 * j]) / 1e6) for j in range(n)]
                    self.proc.stdin.write(f"S {chooser(cands)}\n")
                    self.proc.stdin.flush()
                elif f[0] == "P":
                    yield ("P", int(f[1]))
                elif f[0] == "T":
                    tid = int(f[1])
                    out.append(tid)
                    info = None
                    if len(f) > 2:
                        k = int(f[3])
                        info = (int(f[2]) / 1e6, [(int(f[4 + 2 * j]), int(f[5 + 2 * j]) / 1e6) for j in range(k)])
                    yield ("T", tid, info)
                elif f[0] == "E":
                    n_gen = int(f[2])
                    # KV holds the prompt and every generated token except the last one
                    self.cached = list(ids) + out[:max(n_gen - 1, 0)]
                    yield ("E", f[1], n_gen, int(f[3]), int(f[4]))
                    return
                elif f[0] == "X":
                    raise ValueError(line[2:].strip())
        except (BrokenPipeError, EngineError, OSError) as e:
            self.restart()
            raise EngineError(f"engine {self.idx} died ({e}); restarted") from e

    def restart(self):
        try:
            self.proc.kill()
        except Exception:
            pass
        self.start()


class Pool:
    def __init__(self, n, cmd):
        self.engines = [Engine(i, cmd) for i in range(n)]
        self.free = list(self.engines)
        self.cv = threading.Condition()

    def acquire(self, ids):
        with self.cv:
            while not self.free:
                self.cv.wait()

            def lcp(e):
                n = 0
                for a, b in zip(e.cached, ids):
                    if a != b:
                        break
                    n += 1
                return n
            e = max(self.free, key=lcp)
            self.free.remove(e)
        if not e.alive():  # died while idle: restart before use
            try:
                e.restart()
            except EngineError:
                self.release(e)
                raise
        return e

    def release(self, e):
        with self.cv:
            self.free.append(e)
            self.cv.notify()


# ------------------------------------------------------------------------------------------
# Qwen3 chat template (tokenizer_config.json of Qwen3, incl. tools and hybrid thinking)
# ------------------------------------------------------------------------------------------
def content_text(c):
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    return "".join(p.get("text", "") for p in c if p.get("type") in ("text", "input_text"))


def render_chat(messages, tools, enable_thinking):
    s = ""
    msgs = list(messages)
    sys_text = None
    if msgs and msgs[0].get("role") in ("system", "developer"):
        sys_text = content_text(msgs.pop(0).get("content"))
    if tools:
        s += "<|im_start|>system\n"
        if sys_text:
            s += sys_text + "\n\n"
        s += ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
              "You are provided with function signatures within <tools></tools> XML tags:\n<tools>")
        for t in tools:
            s += "\n" + json.dumps(t, ensure_ascii=False)
        s += ("\n</tools>\n\nFor each function call, return a json object with function name and arguments "
              "within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, "
              "\"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n")
    elif sys_text is not None:
        s += f"<|im_start|>system\n{sys_text}<|im_end|>\n"
    i = 0
    while i < len(msgs):
        m = msgs[i]
        role = m.get("role")
        if role == "user":
            s += f"<|im_start|>user\n{content_text(m.get('content'))}<|im_end|>\n"
        elif role == "assistant":
            c = content_text(m.get("content"))
            if "</think>" in c:  # earlier turns keep only the answer
                c = c.split("</think>")[-1].lstrip("\n")
            s += f"<|im_start|>assistant\n{c}"
            for j, tc in enumerate(m.get("tool_calls") or []):
                fn = tc.get("function", tc)
                args = fn.get("arguments", {})
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                if c or j:
                    s += "\n"
                s += f'<tool_call>\n{{"name": "{fn.get("name")}", "arguments": {args}}}\n</tool_call>'
            s += "<|im_end|>\n"
        elif role == "tool":
            s += "<|im_start|>user"
            while i < len(msgs) and msgs[i].get("role") == "tool":
                s += f"\n<tool_response>\n{content_text(msgs[i].get('content'))}\n</tool_response>"
                i += 1
            s += "<|im_end|>\n"
            continue
        else:
            raise ValueError(f"unsupported message role {role!r}")
        i += 1
    s += "<|im_start|>assistant\n"
    if not enable_thinking:
        s += "<think>\n\n</think>\n\n"
    return s


def render_plain(messages, style):
    """ChatML (SmolLM2, many fine-tunes) or Llama-3 template; no tools / thinking."""
    s = "<|begin_of_text|>" if style == "llama3" else ""
    for m in messages:
        role = "system" if m.get("role") == "developer" else m.get("role")
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"role {role!r} needs the qwen3 chat template")
        c = content_text(m.get("content"))
        if style == "llama3":
            s += f"<|start_header_id|>{role}<|end_header_id|>\n\n{c}<|eot_id|>"
        else:
            s += f"<|im_start|>{role}\n{c}<|im_end|>\n"
    return s + ("<|start_header_id|>assistant<|end_header_id|>\n\n" if style == "llama3" else "<|im_start|>assistant\n")


def parse_tool_calls(text):
    calls = []
    for m in TOOL_CALL_RE.finditer(text):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        args = obj.get("arguments", {})
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": obj.get("name", ""),
                                   "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}})
    return calls


# ------------------------------------------------------------------------------------------
class App:
    def __init__(self, a):
        self.tok = Tokenizer.from_file(a.tokenizer)
        cmd = [a.bin, "-m", a.model, "--serve", "-c", str(a.ctx), "-t", str(a.threads)]
        self.pool = Pool(a.engines, cmd)
        self.model_name = a.model_name or os.path.splitext(os.path.basename(a.model))[0]
        self.api_key = a.api_key
        self.max_seq = self.pool.engines[0].max_seq
        self.default_max = a.default_max_tokens
        self.template = a.chat_template
        self.eos_ids = {self.tok.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>")} - {None}
        # constrained-JSON fallback: single-character tokens, structure first (always makes progress)
        chars = '{}[]":,0" ' + "123456789-.eE+nulltrfase" + "".join(chr(c) for c in range(0x20, 0x7F))
        self.json_fallback = []
        for ch in dict.fromkeys(chars):
            ids1 = self.tok.encode(ch, add_special_tokens=False).ids
            if len(ids1) == 1:
                self.json_fallback.append(ids1[0])

    def tok_text(self, tid):
        return self.tok.decode([tid], skip_special_tokens=False)

    def lp_entry(self, tid, lp):
        t = self.tok_text(tid)
        return {"token": t, "logprob": lp, "bytes": list(t.encode("utf-8"))}

    def json_chooser(self, temperature, top_p, seed):
        """Constrained decoding to one JSON object: among the engine's top candidates keep the tokens
        whose text continues a valid JSON prefix, then sample (temperature / top_p) or take the best.
        Once the object is closed the end-of-turn token is forced."""
        import math, random
        rng = random.Random(seed)
        st = {"json": JsonPrefix()}
        eos = self.tok.token_to_id("<|eot_id|>" if self.template == "llama3" else "<|im_end|>")

        def fits(tid):
            t = self.tok_text(tid)
            if not t or tid in self.eos_ids or (t.startswith("<|") and t.endswith("|>")):
                return None
            j = st["json"].copy()
            for ch in t:
                if not j.feed(ch):
                    return None
            return j

        def choose(cands):
            if st["json"].done:
                return eos
            ok = [(tid, lg, j) for tid, lg in cands for j in [fits(tid)] if j is not None]
            if not ok:  # nothing in the top candidates fits: first single-character token that does
                for tid in self.json_fallback:
                    nj = fits(tid)
                    if nj is not None:
                        st["json"] = nj
                        return tid
                return eos
            if temperature <= 0:
                tid, _, j = ok[0]
            else:
                m = ok[0][1]
                w = [math.exp((lg - m) / temperature) for _, lg, _ in ok]
                tot, acc, keep = sum(w), 0.0, []
                for x, wi in zip(ok, w):
                    keep.append((x, wi))
                    acc += wi
                    if acc >= top_p * tot:
                        break
                r = rng.random() * sum(wi for _, wi in keep)
                for (x, wi) in keep:
                    r -= wi
                    if r <= 0:
                        break
                tid, _, j = x
            st["json"] = j
            return tid
        return choose

    def run(self, ids, p, stream_cb):
        """Generate for prompt ids. stream_cb(text_delta) is called for streamed text.
        Returns dict(text, finish, n_gen, n_cached, logprobs)."""
        if len(ids) >= self.max_seq:
            raise ValueError(f"prompt has {len(ids)} tokens; the context is {self.max_seq}")
        max_tokens = p.get("max_completion_tokens") or p.get("max_tokens") or self.default_max
        max_tokens = max(1, min(int(max_tokens), self.max_seq - len(ids)))
        # defaults: Qwen3's recommended sampling for non-thinking chat
        temperature = float(p["temperature"]) if p.get("temperature") is not None else 0.7
        top_p = float(p["top_p"]) if p.get("top_p") is not None else 0.8
        seed = int(p.get("seed", 0) or 0) or int.from_bytes(os.urandom(4), "little") | 1
        penalty = float(p.get("repetition_penalty", 1.0) or 1.0)
        stops = p.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        stops = [s for s in stops if s][:8]
        if any(len(s.encode()) > 64 for s in stops):
            raise ValueError("stop strings are limited to 64 bytes")
        want_lp = bool(p.get("logprobs"))
        top_lp = int(p.get("top_logprobs") or 0) if want_lp else 0
        if top_lp > 20:
            raise ValueError("top_logprobs must be <= 20")
        lp_mode = (1 + top_lp) if want_lp else 0
        chooser = self.json_chooser(temperature, top_p, seed) if p.get("_json") else None

        e = self.pool.acquire(ids)
        try:
            out_ids, lps, sent, n_cached = [], [], "", 0
            hold = max((len(s) for s in stops), default=1) - 1
            finish = "length"
            for ev in e.generate(ids, max_tokens, temperature, top_p, seed, penalty, lp_mode, stops, chooser):
                if ev[0] == "P":
                    n_cached = ev[1]
                elif ev[0] == "T":
                    out_ids.append(ev[1])
                    if ev[2] is not None:
                        lp, alts = ev[2]
                        ent = self.lp_entry(ev[1], lp)
                        ent["top_logprobs"] = [self.lp_entry(t, l) for t, l in alts]
                        lps.append(ent)
                    if stream_cb:
                        text = self.tok.decode(out_ids, skip_special_tokens=True)
                        safe = len(text) - hold
                        while safe > len(sent) and text[safe - 1] == "�":  # incomplete UTF-8
                            safe -= 1
                        cut = min((text.find(s) for s in stops if s in text), default=-1)
                        if cut >= 0:
                            safe = min(safe, cut)
                        if safe > len(sent):
                            stream_cb(text[len(sent):safe])
                            sent = text[:safe]
                else:
                    _, reason, n_gen, pf_us, dec_us = ev
                    finish = {"eos": "stop", "stop": "stop", "length": "length", "ctx": "length"}[reason]
            text = self.tok.decode(out_ids, skip_special_tokens=True)
            cut = min((text.find(s) for s in stops if s in text), default=-1)
            if cut >= 0:
                text = text[:cut]
            if stream_cb and len(text) > len(sent):
                stream_cb(text[len(sent):])
            return {"text": text, "finish": finish, "n_gen": len(out_ids), "n_cached": n_cached,
                    "logprobs": lps if want_lp else None, "prefill_ms": pf_us / 1000, "decode_ms": dec_us / 1000}
        finally:
            self.pool.release(e)


def make_handler(app):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            sys.stderr.write("[server] " + fmt % args + "\n")

        def send_json(self, code, obj):
            b = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def error(self, code, msg, typ="invalid_request_error"):
            self.send_json(code, {"error": {"message": msg, "type": typ}})

        def authorized(self):
            if not app.api_key:
                return True
            if self.headers.get("Authorization", "") == f"Bearer {app.api_key}":
                return True
            self.error(401, "invalid API key", "authentication_error")
            return False

        def do_GET(self):
            if self.path == "/health":
                ok = all(e.alive() for e in app.pool.engines)
                return self.send_json(200 if ok else 503, {"status": "ok" if ok else "degraded",
                                                           "engines": len(app.pool.engines)})
            if not self.authorized():
                return
            if self.path == "/v1/models":
                return self.send_json(200, {"object": "list", "data": [
                    {"id": app.model_name, "object": "model", "created": 0, "owned_by": "llm.asm",
                     "max_model_len": app.max_seq}]})
            self.error(404, f"no route {self.path}")

        def do_POST(self):
            if not self.authorized():
                return
            try:
                n = int(self.headers.get("Content-Length", 0))
                p = json.loads(self.rfile.read(n) or b"{}")
            except (ValueError, json.JSONDecodeError):
                return self.error(400, "body is not valid JSON")
            if int(p.get("n", 1) or 1) != 1:
                return self.error(400, "only n = 1 is supported")
            try:
                if self.path == "/v1/chat/completions":
                    return self.chat(p)
                if self.path == "/v1/completions":
                    return self.completion(p)
                self.error(404, f"no route {self.path}")
            except ValueError as e:
                self.error(400, str(e))
            except EngineError as e:
                self.error(500, str(e), "server_error")

        # --- SSE helpers
        def sse_start(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

        def sse(self, obj):
            data = b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode()) + b"\n\n"
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        def sse_end(self):
            self.sse(b"[DONE]")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

        def usage(self, ids, r):
            return {"prompt_tokens": len(ids), "completion_tokens": r["n_gen"],
                    "total_tokens": len(ids) + r["n_gen"], "prompt_tokens_details": {"cached_tokens": r["n_cached"]}}

        def chat(self, p):
            msgs = p.get("messages")
            if not isinstance(msgs, list) or not msgs:
                raise ValueError("messages must be a non-empty list")
            tools = p.get("tools") or []
            choice = p.get("tool_choice", "auto")
            if choice == "none":
                tools = []
            elif isinstance(choice, dict):  # a named function: offer only that one
                name = choice.get("function", {}).get("name")
                tools = [t for t in tools if t.get("function", {}).get("name") == name]
            thinking = bool((p.get("chat_template_kwargs") or {}).get("enable_thinking", False))
            if app.template != "qwen3":
                if tools:
                    raise ValueError("tools need the qwen3 chat template")
                thinking = False
            rf = (p.get("response_format") or {}).get("type", "text")
            if rf in ("json_object", "json_schema"):
                if tools:
                    raise ValueError("response_format json cannot be combined with tools")
                thinking = False
                p = {**p, "_json": True}
                schema = ((p.get("response_format") or {}).get("json_schema") or {}).get("schema")
                # the grammar guarantees valid JSON; the instruction (and schema) steer the content
                hint = "Respond with a JSON object."
                if schema is not None:
                    hint = "Respond with a JSON object that matches this JSON schema:\n" + json.dumps(schema, ensure_ascii=False)
                if msgs[0].get("role") in ("system", "developer"):
                    msgs = [{**msgs[0], "content": content_text(msgs[0].get("content")) + "\n\n" + hint}] + msgs[1:]
                else:
                    msgs = [{"role": "system", "content": hint}] + msgs
            if app.template == "qwen3":
                prompt = render_chat(msgs, [t.get("function", t) if t.get("type") == "function" else t for t in tools], thinking)
            else:
                prompt = render_plain(msgs, app.template)
            if tools and choice == "required":
                prompt += "<tool_call>\n"
            ids = app.tok.encode(prompt, add_special_tokens=False).ids
            cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
            base = {"id": cid, "created": created, "model": app.model_name}

            def split_reasoning(text):
                if not thinking:
                    return None, text
                if "</think>" not in text:  # still reasoning when max_tokens ran out
                    return text.replace("<think>", "").strip(), ""
                r, ans = text.split("</think>", 1)
                return r.replace("<think>", "").strip(), ans.lstrip("\n")

            if not p.get("stream"):
                r = app.run(ids, p, None)
                text = ("<tool_call>\n" + r["text"]) if (tools and choice == "required") else r["text"]
                reasoning, text = split_reasoning(text)
                msg = {"role": "assistant", "content": text}
                calls = parse_tool_calls(text) if tools else []
                finish = r["finish"]
                if calls:
                    msg["content"] = TOOL_CALL_RE.sub("", text).strip() or None
                    msg["tool_calls"] = calls
                    finish = "tool_calls"
                if reasoning is not None:
                    msg["reasoning_content"] = reasoning
                ch = {"index": 0, "message": msg, "finish_reason": finish,
                      "logprobs": {"content": r["logprobs"]} if r["logprobs"] is not None else None}
                return self.send_json(200, {**base, "object": "chat.completion", "choices": [ch],
                                            "usage": self.usage(ids, r)})

            # streaming: text deltas as they come; tool calls (and anything after "<tool_call>")
            # are held back and sent as one tool_calls delta at the end
            self.sse_start()
            chunk = lambda delta, fin=None: {**base, "object": "chat.completion.chunk",  # noqa: E731
                                             "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}
            self.sse(chunk({"role": "assistant", "content": ""}))
            state = {"buf": "", "sent": 0, "in_think": thinking, "held": tools and choice == "required"}

            def cb(delta):
                state["buf"] += delta
                buf = state["buf"]
                while state["sent"] < len(buf):
                    rest = buf[state["sent"]:]
                    if state["in_think"]:
                        k = rest.find("</think>")
                        if k < 0:
                            safe = len(rest) - len("</think>") + 1
                            if safe > 0:
                                self.sse(chunk({"reasoning_content": rest[:safe].replace("<think>", "")}))
                                state["sent"] += safe
                            return
                        if k:
                            self.sse(chunk({"reasoning_content": rest[:k].replace("<think>", "")}))
                        state["sent"] += k + len("</think>")
                        state["in_think"] = False
                        continue
                    if state["held"]:
                        return
                    if tools:
                        k = rest.find("<tool_call>")
                        if k >= 0:
                            if rest[:k].strip():
                                self.sse(chunk({"content": rest[:k]}))
                            state["sent"] += k
                            state["held"] = True
                            return
                        safe = len(rest) - len("<tool_call>") + 1
                        if safe <= 0:
                            return
                        rest = rest[:safe]
                    self.sse(chunk({"content": rest}))
                    state["sent"] += len(rest)

            r = app.run(ids, p, cb)
            tail = state["buf"][state["sent"]:]
            finish = r["finish"]
            if state["held"] or tools:
                text = ("<tool_call>\n" if (tools and choice == "required") else "") + tail
                calls = parse_tool_calls(text) if tools else []
                if calls:
                    self.sse(chunk({"tool_calls": [{"index": j, **c} for j, c in enumerate(calls)]}))
                    finish = "tool_calls"
                elif text.strip():
                    self.sse(chunk({"content": text}))
            elif tail and not state["in_think"]:
                self.sse(chunk({"content": tail}))
            final = chunk({}, finish)
            if (p.get("stream_options") or {}).get("include_usage"):
                final["usage"] = self.usage(ids, r)
            self.sse(final)
            self.sse_end()

        def completion(self, p):
            prompt = p.get("prompt", "")
            if isinstance(prompt, list):
                if len(prompt) != 1:
                    raise ValueError("only a single prompt is supported")
                prompt = prompt[0]
            ids = prompt if isinstance(prompt, list) else app.tok.encode(prompt, add_special_tokens=False).ids
            if not ids:
                raise ValueError("empty prompt")
            cid, created = "cmpl-" + uuid.uuid4().hex[:24], int(time.time())
            base = {"id": cid, "created": created, "model": app.model_name, "object": "text_completion"}
            if p.get("logprobs") is not None and not isinstance(p.get("logprobs"), bool):
                p = {**p, "top_logprobs": int(p["logprobs"]), "logprobs": True}
            if not p.get("stream"):
                r = app.run(ids, p, None)
                lp = None
                if r["logprobs"] is not None:
                    lp = {"tokens": [e["token"] for e in r["logprobs"]],
                          "token_logprobs": [e["logprob"] for e in r["logprobs"]],
                          "top_logprobs": [{t["token"]: t["logprob"] for t in e["top_logprobs"]} for e in r["logprobs"]]}
                return self.send_json(200, {**base, "choices": [{"index": 0, "text": r["text"], "logprobs": lp,
                                                                 "finish_reason": r["finish"]}],
                                            "usage": self.usage(ids, r)})
            self.sse_start()
            r = app.run(ids, p, lambda d: self.sse({**base, "choices": [{"index": 0, "text": d, "finish_reason": None}]}))
            self.sse({**base, "choices": [{"index": 0, "text": "", "finish_reason": r["finish"]}]})
            self.sse_end()

    return H


def ensure_asmbin(gguf, tokenizer):
    """A ternary GGUF (Q2_0 / PQ2_0) is converted once to <name>.asmbin next to it (or reused)."""
    out = os.path.splitext(gguf)[0] + ".asmbin"
    if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(gguf):
        return out
    print(f"[server] converting {gguf} -> {out} (once)", file=sys.stderr, flush=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gguf_q2_to_asmbin.py"), "--gguf", gguf,
                    "--tokenizer", tokenizer, "--out", out + ".tmp"], check=True, stdout=subprocess.DEVNULL)
    os.replace(out + ".tmp", out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help=".asmbin model, or a ternary .gguf (converted once)")
    ap.add_argument("--tokenizer", required=True, help="HF tokenizer.json of the same model")
    ap.add_argument("--bin", default=os.path.join(ROOT, "build", "asm-llm-gpu"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--engines", type=int, default=1, help="parallel engines (each holds its own KV cache)")
    ap.add_argument("--ctx", type=int, default=4096, help="context length per engine")
    ap.add_argument("--default-max-tokens", type=int, default=1024)
    ap.add_argument("--model-name", help="name reported by /v1/models (default: file name)")
    ap.add_argument("--api-key", default=os.environ.get("LLMASM_API_KEY"))
    ap.add_argument("--chat-template", choices=("qwen3", "chatml", "llama3"), default="qwen3",
                    help="qwen3: tools + thinking; chatml / llama3: plain chat")
    ap.add_argument("--threads", type=int, default=os.cpu_count(), help="CPU threads per engine (CPU build)")
    ap.add_argument("--bin-cpu", action="store_true", help="use build/asm-llm (CPU) instead of the GPU engine")
    a = ap.parse_args()
    if a.model.endswith(".gguf"):
        a.model = ensure_asmbin(a.model, a.tokenizer)
    if a.bin_cpu:
        a.bin = os.path.join(ROOT, "build", "asm-llm")
    app = App(a)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(app))
    print(f"[server] {app.model_name}: {a.engines} engine(s), ctx {app.max_seq}, http://{a.host}:{a.port}/v1",
          file=sys.stderr, flush=True)
    import signal
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for e in app.pool.engines:  # engines also exit on stdin EOF; don't wait for that
            try:
                e.proc.kill()
            except Exception:
                pass


if __name__ == "__main__":
    main()
