"""Claude Code -> Rivet's local models.
Speaks Anthropic's Messages API on 127.0.0.1:4490 and translates to the OpenAI API of a Rivet engine.
Point Claude Code at it with ANTHROPIC_BASE_URL=http://127.0.0.1:4490 (see ~/Offline/.claude/settings.json).
To keep first replies fast, Claude Code's very long system prompt and tool descriptions are condensed."""
import json, os, re, sys, time, uuid, urllib.request, urllib.parse
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

PORT = int(os.environ.get("CLAUDE_PROXY_PORT", "4490"))
RIVET = "http://127.0.0.1:4480"
MODEL = os.environ.get("CLAUDE_PROXY_MODEL", "aran/jetson")
FULL = os.environ.get("CLAUDE_PROXY_FULL") == "1"          # 1 = send Claude Code's prompts untrimmed (slower)

SYSTEM = ("You are a coding agent running in the user's terminal on their Mac, fully offline. Use the tools to read, search, edit and run things; "
          "do the work instead of describing it. Read a file before editing it. Make small, exact edits. Keep replies short and plain. "
          "When the task is done, say what you changed in one or two sentences.")


PICK = [("pico", "aran/pico"), ("lfm", "aran/pico"), ("mainframe", "aran/mainframe"), ("80b", "aran/mainframe"), ("qwen3-next", "aran/mainframe"), ("jetson", "aran/jetson"), ("coder", "aran/coder"), ("pi-5", "aran/raspberry-pi-5"), ("pi5", "aran/raspberry-pi-5"),
        ("pi-4", "aran/raspberry-pi-5"), ("pi4", "aran/raspberry-pi-5"), ("pi-3", "aran/raspberry-pi-3"), ("pi3", "aran/raspberry-pi-3"),
        ("esp32", "aran/esp32-s3"), ("astra", "aran/jetson"), ("sol", "aran/raspberry-pi-5"), ("terra", "aran/raspberry-pi-5"), ("luna", "aran/esp32-s3"), ("mini", "aran/raspberry-pi-5"), ("nano", "aran/esp32-s3"), ("opus", "aran/jetson"), ("sonnet", "aran/raspberry-pi-5"), ("haiku", "aran/esp32-s3")]
LIST = [("mainframe", "Mainframe (Qwen3-Next 80B, biggest)"), ("jetson", "Jetson (Qwen 3.6 35B, smartest)"), ("pi-5", "Raspberry Pi 5 (Gemma 4 26B)"),
        ("pi-3", "Raspberry Pi 3 (gpt-oss 20B)"), ("esp32", "ESP32-S3 (Qwen 3.5 4B, sees images)"), ("pico", "Pico (LFM2 8B, fastest ~110 w/s)")]
def pick(name):
    n = (name or "").lower()
    for k, mid in PICK:
        if k in n: return mid
    return MODEL

def rivet(path, body):
    req = urllib.request.Request(RIVET + path, json.dumps(body).encode(), {"Content-Type": "application/json", "X-Rivet": "1"})
    with urllib.request.urlopen(req, timeout=900) as r: return json.load(r)


def short(desc, n=320):
    d = re.sub(r"\s+", " ", desc or "").strip()
    if len(d) <= n: return d
    cut = d[:n]; dot = cut.rfind(". ")
    return cut[: dot + 1] if dot > 80 else cut + "…"


def slim_schema(s, depth=0):
    if isinstance(s, dict):
        out = {}
        for k, v in s.items():
            if k == "description" and isinstance(v, str): out[k] = short(v, 140)
            elif k in ("examples", "$schema", "additionalProperties"): continue
            else: out[k] = slim_schema(v, depth + 1)
        return out
    if isinstance(s, list): return [slim_schema(x, depth + 1) for x in s]
    return s


def env_lines(system_text):
    keep = [l.strip() for l in system_text.splitlines()
            if re.search(r"working directory|platform|os version|today'?s date|is directory a git repo|shell", l, re.I) and len(l) < 300]
    return "\n".join(dict.fromkeys(keep))


def to_openai(body):
    sys_txt = body.get("system") or ""
    if isinstance(sys_txt, list): sys_txt = "\n".join(b.get("text", "") for b in sys_txt if isinstance(b, dict))
    msgs = [{"role": "system", "content": sys_txt if FULL else SYSTEM + ("\n\n" + env_lines(sys_txt) if env_lines(sys_txt) else "")}]
    for m in body.get("messages", []):
        c = m.get("content")
        if m.get("role") == "system":                    # local chat templates only allow one system message, first
            st = c if isinstance(c, str) else "\n".join(b.get("text", "") for b in c or [] if isinstance(b, dict))
            if st.strip(): msgs[0]["content"] += "\n\n" + (st if FULL else env_lines(st) or st[:1500])
            continue
        if isinstance(c, str): msgs.append({"role": m["role"], "content": c}); continue
        text, calls, results = [], [], []
        for b in c or []:
            t = b.get("type")
            if t == "text":
                tx = b.get("text", "")
                if not FULL and m["role"] == "user" and tx.startswith("<system-reminder>") and len(tx) > 1500: continue   # long reminders cost minutes
                text.append(tx)
            elif t == "tool_use": calls.append({"id": b["id"], "type": "function", "function": {"name": b["name"], "arguments": json.dumps(b.get("input", {}))}})
            elif t == "tool_result":
                rc = b.get("content")
                if isinstance(rc, list): rc = "\n".join(x.get("text", "[image]") for x in rc if isinstance(x, dict))
                results.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": (("Error: " if b.get("is_error") else "") + str(rc or ""))[:20000]})
        if m["role"] == "assistant":
            a = {"role": "assistant", "content": "\n".join(text)}
            if calls: a["tool_calls"] = calls
            msgs.append(a)
        else:
            msgs.extend(results)
            if text: msgs.append({"role": "user", "content": "\n".join(text)})
    tools = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", "") if FULL else short(t.get("description", "")),
              "parameters": t.get("input_schema", {"type": "object"}) if FULL else slim_schema(t.get("input_schema", {"type": "object"}))}}
             for t in body.get("tools", []) if t.get("name") and t.get("type", "custom") in ("custom", None, "function") or "input_schema" in t]
    req = {"messages": msgs, "stream": True, "temperature": body.get("temperature", 0.3), "max_tokens": min(int(body.get("max_tokens", 8000)), 16000),
           "chat_template_kwargs": {"enable_thinking": False}}
    if tools: req["tools"] = tools
    return req



# ---------------- OpenAI "Responses" API (what Codex speaks) -> local chat completions ----------------
def responses_to_chat(b):
    msgs = []
    sysparts = [b["instructions"]] if b.get("instructions") else []
    def text_of(c):
        if isinstance(c, str): return c
        return "\n".join(x.get("text", "") for x in (c or []) if isinstance(x, dict) and x.get("type") in ("input_text", "output_text", "text"))
    pending = None
    for it in (b.get("input") if isinstance(b.get("input"), list) else [{"type": "message", "role": "user", "content": b.get("input") or ""}]):
        t = it.get("type", "message")
        if t == "message":
            role = it.get("role", "user")
            if role in ("system", "developer"): sysparts.append(text_of(it.get("content"))); continue
            pending = None
            msgs.append({"role": role, "content": text_of(it.get("content"))})
        elif t == "function_call":
            if not (msgs and msgs[-1]["role"] == "assistant" and pending is msgs[-1]):
                pending = {"role": "assistant", "content": "", "tool_calls": []}; msgs.append(pending)
            pending["tool_calls"].append({"id": it.get("call_id"), "type": "function", "function": {"name": it.get("name"), "arguments": it.get("arguments") or "{}"}})
        elif t == "function_call_output":
            out = it.get("output"); out = out if isinstance(out, str) else json.dumps(out)
            msgs.append({"role": "tool", "tool_call_id": it.get("call_id"), "content": out[:20000]})
        elif t in ("reasoning",): continue
    sysm = "\n\n".join(x for x in sysparts if x)
    if not FULL and len(sysm) > 6000: sysm = SYSTEM + "\n\n" + env_lines(sysm)
    tools = []
    for t in b.get("tools") or []:
        if t.get("type") == "function":
            tools.append({"type": "function", "function": {"name": t["name"], "description": t.get("description", "") if FULL else short(t.get("description", ""), 400),
                                                           "parameters": t.get("parameters") or {"type": "object", "properties": {}}}})
    req = {"messages": ([{"role": "system", "content": sysm}] if sysm else []) + msgs, "stream": True, "temperature": 0.3,
           "max_tokens": int(b.get("max_output_tokens") or 8000), "chat_template_kwargs": {"enable_thinking": False}}
    if tools: req["tools"] = tools
    return req


def handle_responses(h, b):
    try: eng = rivet("/engine/ensure", {"model": pick(b.get("model"))})
    except Exception as e: return h._json(503, {"error": {"message": f"Rivet isn't running: {e}"}})
    if not eng.get("url"): return h._json(503, {"error": {"message": eng.get("error", "no engine")}})
    req = responses_to_chat(b); req["model"] = eng["model"]
    print(time.strftime("%H:%M:%S"), "responses", b.get("model"), "->", eng.get("label"), "items", len(req["messages"]), "tools", len(req.get("tools", [])), flush=True)
    rid = "resp_" + uuid.uuid4().hex[:24]; seq = [0]
    h.send_response(200); h.send_header("Content-Type", "text/event-stream"); h.send_header("Cache-Control", "no-cache"); h.end_headers()
    def ev(kind, data):
        data["type"] = kind; data["sequence_number"] = seq[0]; seq[0] += 1
        h.wfile.write(f"event: {kind}\ndata: {json.dumps(data)}\n\n".encode()); h.wfile.flush()
    base = {"id": rid, "object": "response", "created_at": int(time.time()), "model": b.get("model", "rivet"), "status": "in_progress", "output": []}
    ev("response.created", {"response": base}); ev("response.in_progress", {"response": base})
    output, text_item, calls = [], None, {}
    def open_text():
        nonlocal text_item
        if text_item is None:
            text_item = {"id": "msg_" + uuid.uuid4().hex[:20], "type": "message", "role": "assistant", "status": "in_progress", "content": [], "_text": ""}
            text_item["_i"] = len(output); output.append(text_item)
            ev("response.output_item.added", {"output_index": text_item["_i"], "item": {k: v for k, v in text_item.items() if not k.startswith("_")}})
            ev("response.content_part.added", {"item_id": text_item["id"], "output_index": text_item["_i"], "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}})
    try:
        r = urllib.request.urlopen(urllib.request.Request(eng["url"] + "/v1/chat/completions", json.dumps(req).encode(), {"Content-Type": "application/json"}), timeout=1800)
        for line in r:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            try: o = json.loads(line[5:])
            except Exception: continue
            if "tool_progress" in o: continue
            d = ((o.get("choices") or [{}])[0].get("delta") or {})
            if d.get("content"):
                open_text(); text_item["_text"] += d["content"]
                ev("response.output_text.delta", {"item_id": text_item["id"], "output_index": text_item["_i"], "content_index": 0, "delta": d["content"]})
            for tc in d.get("tool_calls") or []:
                k = tc.get("index", 0); fn = tc.get("function") or {}
                if k not in calls:
                    it = {"id": "fc_" + uuid.uuid4().hex[:20], "type": "function_call", "status": "in_progress", "call_id": tc.get("id") or ("call_" + uuid.uuid4().hex[:20]),
                          "name": fn.get("name", ""), "arguments": "", "_i": len(output)}
                    calls[k] = it; output.append(it)
                    ev("response.output_item.added", {"output_index": it["_i"], "item": {x: y for x, y in it.items() if not x.startswith("_")}})
                it = calls[k]
                if fn.get("arguments"):
                    it["arguments"] += fn["arguments"]
                    ev("response.function_call_arguments.delta", {"item_id": it["id"], "output_index": it["_i"], "delta": fn["arguments"]})
    except Exception as e:
        open_text(); msg = f"\n[local model error: {e}]"; text_item["_text"] += msg
        ev("response.output_text.delta", {"item_id": text_item["id"], "output_index": text_item["_i"], "content_index": 0, "delta": msg})
    final = []
    for it in output:
        if it["type"] == "message":
            part = {"type": "output_text", "text": it["_text"], "annotations": []}
            ev("response.output_text.done", {"item_id": it["id"], "output_index": it["_i"], "content_index": 0, "text": it["_text"]})
            ev("response.content_part.done", {"item_id": it["id"], "output_index": it["_i"], "content_index": 0, "part": part})
            done = {"id": it["id"], "type": "message", "role": "assistant", "status": "completed", "content": [part]}
        else:
            ev("response.function_call_arguments.done", {"item_id": it["id"], "output_index": it["_i"], "arguments": it["arguments"] or "{}"})
            done = {"id": it["id"], "type": "function_call", "status": "completed", "call_id": it["call_id"], "name": it["name"], "arguments": it["arguments"] or "{}"}
        ev("response.output_item.done", {"output_index": it["_i"], "item": done}); final.append(done)
    base.update(status="completed", output=final, usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
                "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}})
    ev("response.completed", {"response": base})

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        m1 = re.match(r"^/v1/models/([^/?]+)", self.path)
        if m1:                                              # Claude Code checks a model exists before using it
            mid = urllib.parse.unquote(m1.group(1)); name = dict(LIST).get(mid) or next((v for k, v in LIST if k in mid.lower()), None) or ("Rivet → " + mid)
            return self._json(200, {"id": mid, "object": "model", "type": "model", "display_name": name, "created_at": "2026-11-24T00:00:00Z", "owned_by": "rivet"})
        if self.path.startswith("/v1/models"):
            return self._json(200, {"object": "list", "data": [{"id": k, "object": "model", "owned_by": "rivet", "type": "model", "display_name": v, "created_at": "2026-11-24T00:00:00Z"} for k, v in LIST],
                                    "has_more": False, "first_id": LIST[0][0], "last_id": LIST[-1][0]})
        self._json(200, {"ok": True})

    def do_HEAD(self): self.send_response(200); self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path.startswith("/v1/messages/count_tokens"):
            return self._json(200, {"input_tokens": len(json.dumps(body)) // 4})
        if self.path.startswith("/v1/responses"): return handle_responses(self, body)
        if self.path.startswith("/v1/chat/completions"):          # OpenAI door (Codex, any OpenAI app): pick the model by name, pass straight through
            try: eng = rivet("/engine/ensure", {"model": pick(body.get("model"))})
            except Exception as e: return self._json(503, {"error": {"message": f"Rivet isn't running: {e}"}})
            if not eng.get("url"): return self._json(503, {"error": {"message": eng.get("error", "no engine")}})
            body["model"] = eng["model"]
            msgs = body.get("messages", [])
            sysm = [m for m in msgs if m.get("role") in ("system", "developer")]
            if sysm:                                               # one system message, first (local templates insist)
                body["messages"] = [{"role": "system", "content": "\n\n".join(m["content"] if isinstance(m["content"], str) else json.dumps(m["content"]) for m in sysm)}] + [m for m in msgs if m.get("role") not in ("system", "developer")]
            print(time.strftime("%H:%M:%S"), "openai", "->", eng.get("label"), flush=True)
            try:
                r = urllib.request.urlopen(urllib.request.Request(eng["url"] + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800)
            except urllib.error.HTTPError as e:
                return self._json(e.code, {"error": {"message": e.read().decode()[:500]}})
            self.send_response(200); self.send_header("Content-Type", r.headers.get("Content-Type", "application/json")); self.end_headers()
            for line in r:
                if b"tool_progress" in line: continue
                self.wfile.write(line); self.wfile.flush()
            return
        if not self.path.startswith("/v1/messages"): return self._json(404, {"error": {"type": "not_found", "message": self.path}})
        try: eng = rivet("/engine/ensure", {"model": pick(body.get("model"))})
        except Exception as e: return self._json(529, {"type": "error", "error": {"type": "overloaded_error", "message": f"Rivet isn't running: {e}"}})
        if not eng.get("url"): return self._json(529, {"type": "error", "error": {"type": "overloaded_error", "message": eng.get("error", "no engine")}})
        req = to_openai(body); req["model"] = eng["model"]
        print(time.strftime("%H:%M:%S"), "asked", body.get("model"), "->", eng.get("label"), eng.get("url"), "msgs", len(req["messages"]), "tools", len(req.get("tools", [])), "chars", len(json.dumps(req)), flush=True)
        mid = "msg_" + uuid.uuid4().hex[:24]
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache"); self.end_headers()

        def ev(kind, data):
            data["type"] = kind
            self.wfile.write(f"event: {kind}\ndata: {json.dumps(data)}\n\n".encode()); self.wfile.flush()

        ev("message_start", {"message": {"id": mid, "type": "message", "role": "assistant", "model": body.get("model", "rivet-local"), "content": [],
                                          "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}})
        idx, open_kind, tools_open, out_tokens, stop = -1, None, {}, 0, "end_turn"
        try:
            r = urllib.request.urlopen(urllib.request.Request(eng["url"] + "/v1/chat/completions", json.dumps(req).encode(), {"Content-Type": "application/json"}), timeout=1800)
            for line in r:
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]": continue
                try: o = json.loads(line[5:])
                except Exception: continue
                if "tool_progress" in o: continue
                ch = (o.get("choices") or [{}])[0]; d = ch.get("delta") or {}
                if d.get("content"):
                    if open_kind != "text":
                        if open_kind: ev("content_block_stop", {"index": idx})
                        idx += 1; open_kind = "text"; ev("content_block_start", {"index": idx, "content_block": {"type": "text", "text": ""}})
                    ev("content_block_delta", {"index": idx, "delta": {"type": "text_delta", "text": d["content"]}}); out_tokens += 1
                for tc in d.get("tool_calls") or []:
                    k = tc.get("index", 0)
                    if k not in tools_open:
                        if open_kind: ev("content_block_stop", {"index": idx})
                        idx += 1; open_kind = "tool"; tools_open[k] = idx
                        ev("content_block_start", {"index": idx, "content_block": {"type": "tool_use", "id": "toolu_" + uuid.uuid4().hex[:22],
                                                                                  "name": (tc.get("function") or {}).get("name", ""), "input": {}}})
                    args = (tc.get("function") or {}).get("arguments") or ""
                    if args: ev("content_block_delta", {"index": tools_open[k], "delta": {"type": "input_json_delta", "partial_json": args}})
                if ch.get("finish_reason") == "tool_calls" or tools_open: stop = "tool_use"
                if ch.get("finish_reason") == "length": stop = "max_tokens"
        except Exception as e:
            print("engine error", e, getattr(e, "read", lambda: b"")()[:300], flush=True)
            json.dump(req, open(os.path.join(__import__("tempfile").gettempdir(), "rivet_proxy_last.json"), "w"))
            if open_kind != "text":
                if open_kind: ev("content_block_stop", {"index": idx})
                idx += 1; open_kind = "text"; ev("content_block_start", {"index": idx, "content_block": {"type": "text", "text": ""}})
            ev("content_block_delta", {"index": idx, "delta": {"type": "text_delta", "text": f"\n[local model error: {e}]"}})
        if open_kind: ev("content_block_stop", {"index": idx})
        ev("message_delta", {"delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": out_tokens}})
        ev("message_stop", {})


if __name__ == "__main__":
    print(f"Claude Code -> Rivet proxy on http://127.0.0.1:{PORT} (model {MODEL})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
