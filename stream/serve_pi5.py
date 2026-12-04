"""Rivet's Pi 5 engine: mlx_lm's OpenAI server with experts streamed from SSD.
Listens on localhost:1235. Peak RAM ~5 GB, zero swap, zero SSD writes."""
import os, sys
for _m in ("torch", "torchvision", "PIL"): sys.modules.setdefault(_m, None)   # tokenizer never needs them: saves 120-190 MB
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx.core as mx
import importlib.util, mlx_lm
# patch mlx_lm.server so tool-call text streams out as it is generated ("tool_progress"), for live code
_p = os.path.join(os.path.dirname(mlx_lm.__file__), "server.py")
_src = open(_p).read()
_old = """                elif current_state == "tool":
                    tool_text += clean_text"""
_new = """                elif current_state == "tool":
                    tool_text += clean_text
                    if self.stream and clean_text:
                        self.wfile.write(("data: " + json.dumps({"tool_progress": clean_text}) + "\\n\\n").encode()); self.wfile.flush()"""
assert _old in _src, "mlx_lm server layout changed"
_spec = importlib.util.spec_from_loader("mlx_lm.server", loader=None, origin=_p)
S = importlib.util.module_from_spec(_spec); S.__file__ = _p; S.__package__ = "mlx_lm"
sys.modules["mlx_lm.server"] = S
exec(compile(_src.replace(_old, _new), _p, "exec"), S.__dict__)
from mlx_lm.utils import load as _load
from stream_pi5 import MODEL as _M, stream_experts
from pathlib import Path
MODEL = Path(os.environ.get("ES_MODEL", _M))
PORT = os.environ.get("ES_PORT", "1235")
CONC = os.environ.get("ES_CONC", "2")

CACHE_MB = int(os.environ.get("PI5_CACHE_MB", "2300"))
SKIP_TAU = float(os.environ.get("PI5_SKIP_TAU", "0.15"))

DRAFT = os.environ.get("ES_DRAFT", "")   # small same-family model for speculative decoding (lossless)
NDRAFT = os.environ.get("ES_NDRAFT", "4")

def load(path, **kw):
    if DRAFT and os.path.abspath(str(path)) == os.path.abspath(DRAFT):
        return _load(path, **kw)                 # the helper stays fully in RAM (small)
    if os.environ.get("ES_DENSE") == "1":            # small model (ESP32): fully in RAM, no streaming; still streams tool-call text live
        return _load(path, **kw)
    import czsb; czsb.enable()                   # lossless-compressed expert scales/biases (models with experts-sb.json); others unchanged
    base = os.environ.get("ES_BASE")             # shared parts live in another model's files (Pi 4 borrows Pi 5's)
    model, tok = _load(base or path, lazy=True, **kw)
    if os.environ.get("ES_ARENA") == "3":           # Jetson: arena3 (exact top experts, ~2x faster)
        import arena3
        arena3.arena_model(model, min(int(os.environ.get("ES_A3_MAX", "7600")), max(3000, CACHE_MB)), MODEL)
        return model, tok
    if os.environ.get("ES_ARENA") == "1":           # zero-copy expert arena: one GPU job per word (Gemma models)
        import arena
        try:
            arena.arena_model(model, max(1500, CACHE_MB - 2600), MODEL)   # leave room for the prompt-reading spike
            return model, tok
        except RuntimeError: pass
    st = stream_experts(model, CACHE_MB, MODEL)
    st.skip_tau = SKIP_TAU
    return model, tok

S.load = load

# 3 Dec: keep the system-prompt snapshot (Rivet's instructions + tool list, ~6-10k tokens) on disk, so an engine that was
# idle-unloaded doesn't re-read it from scratch (that was 30-50 s before the first word). Only the exact prefix is reused,
# so answers are unchanged. One small file per distinct system prompt (it changes when the date or tool set changes).
import json as _json, hashlib as _hl, time as _time, logging as _lg
from mlx_lm.models import cache as _C
PDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pcache", _hl.sha1(os.path.realpath(str(MODEL)).encode()).hexdigest()[:12])
PKEEP = 4                                         # newest snapshots kept per model
class DiskPromptCache(_C.LRUPromptCache):
    _seen = set()
    def fetch_nearest_cache(self, model, tokens):
        if os.environ.get("ES_PDISK", "1") == "1":
            try: self._from_disk(model, tokens)
            except Exception as e: _lg.warning(f"[pcache] load failed: {e}")
        return super().fetch_nearest_cache(model, tokens)
    def _from_disk(self, model, tokens):
        best, blen = None, 0
        for f in os.listdir(PDIR) if os.path.isdir(PDIR) else []:
            if not f.endswith(".tok.json"): continue
            h = f[:-9]
            if (model, h) in self._seen: continue
            try: tk = _json.load(open(os.path.join(PDIR, f)))
            except Exception: continue
            if len(tk) > blen and len(tk) < len(tokens) and tokens[:len(tk)] == tk: best, blen = (h, tk), len(tk)
        if not best: return
        h, tk = best; self._seen.add((model, h)); t0 = _time.time()
        c = _C.load_prompt_cache(os.path.join(PDIR, h + ".safetensors"))
        super().insert_cache(model, tk, c, cache_type="system")
        try: os.utime(os.path.join(PDIR, h + ".tok.json"))
        except Exception: pass
        _lg.info(f"[pcache] loaded system snapshot ({len(tk)} tokens) from disk in {_time.time()-t0:.2f}s")
    def insert_cache(self, model, tokens, prompt_cache, *, cache_type="assistant"):
        super().insert_cache(model, tokens, prompt_cache, cache_type=cache_type)
        if cache_type != "system" or os.environ.get("ES_PDISK", "1") != "1": return
        try:
            tk = list(tokens); h = _hl.sha1(_json.dumps(tk).encode()).hexdigest()[:20]
            self._seen.add((model, h))
            if os.path.exists(os.path.join(PDIR, h + ".tok.json")): return
            os.makedirs(PDIR, exist_ok=True); t0 = _time.time()
            _C.save_prompt_cache(os.path.join(PDIR, h + ".safetensors"), prompt_cache)
            _json.dump(tk, open(os.path.join(PDIR, h + ".tok.json"), "w"))     # written last: marks the snapshot complete
            old = sorted((f for f in os.listdir(PDIR) if f.endswith(".tok.json")), key=lambda f: os.path.getmtime(os.path.join(PDIR, f)))
            for f in old[:-PKEEP]:
                for x in (f, f[:-9] + ".safetensors"):
                    try: os.remove(os.path.join(PDIR, x))
                    except Exception: pass
            _lg.info(f"[pcache] saved system snapshot ({len(tk)} tokens) in {_time.time()-t0:.2f}s")
        except Exception as e: _lg.warning(f"[pcache] save failed: {e}")
S.LRUPromptCache = DiskPromptCache
mx.set_cache_limit(256 << 20)

# 4 Dec (the owner: "DONT GO INTO SWAP EVER"): the 16 Nov no-swap fix (tools/pin_weights.py) only patched LM Studio's engine. This engine
# had none, so macOS compressed/swapped an idle Jetson (5.2 of 5.9 GB compressed). Same cure: keep the recommended wired limit and run a
# tiny GPU task every second while idle (paused while a request is being answered), which keeps the weights wired and out of swap.
import threading as _kt
_kbusy, _klock = [0], _kt.Lock()
_orig_post = S.APIHandler.do_POST
def _counted_post(self, *a, **k):
    with _klock: _kbusy[0] += 1
    try: return _orig_post(self, *a, **k)
    finally:
        with _klock: _kbusy[0] -= 1
S.APIHandler.do_POST = _counted_post
def _keep_wired():
    try:
        rec = int(mx.device_info()["max_recommended_working_set_size"])
        _real = mx.set_wired_limit
        mx.set_wired_limit = lambda lim, _r=_real, _rec=rec: _r(max(int(lim), _rec))   # never let anything drop it to 0 at idle
        _real(rec)
    except Exception: pass
    while True:
        _time.sleep(1)
        try:
            if _kbusy[0] <= 0: mx.eval(mx.array(1.0) + 1)
        except Exception: pass
if os.environ.get("ES_PIN", "1") == "1": _kt.Thread(target=_keep_wired, daemon=True).start()
sys.argv = [sys.argv[0], "--model", str(MODEL), "--host", "127.0.0.1", "--port", PORT,
            "--prompt-cache-size", "6", "--prompt-cache-bytes", str(int(os.environ.get("ES_PCACHE_MB", "600")) << 20),
            "--prefill-step-size", "4096", "--max-tokens", "65536", "--decode-concurrency", CONC, "--prompt-concurrency", "1"]
if os.environ.get("ES_ARENA") in ("1", "3"):       # arena: smaller prompt chunks (smaller RAM spike), one reply at a time
    sys.argv = [("2048" if a == "4096" else a) for a in sys.argv]
    i = sys.argv.index("--decode-concurrency"); sys.argv[i + 1] = "1"
if DRAFT and os.path.isdir(DRAFT):
    sys.argv += ["--draft-model", DRAFT, "--num-draft-tokens", NDRAFT]
S.main()
