#!/usr/bin/env python3
"""Codex 'Rivet mode': make Codex (CLI and the ChatGPT app's Codex tab) use Rivet's local models by default.
  codex_mode.py on [model]   (model: jetson, pi-5, pi-4, pi-3, esp32; default jetson)
  codex_mode.py off          (puts your original model/provider back exactly)
  codex_mode.py status
Only the top-level `model` / `model_provider` lines are changed; the originals are saved first."""
import json, os, re, shutil, sys, time

CFG = os.path.expanduser("~/.codex/config.toml")
SAVE = os.path.expanduser("~/.codex/.rivet_mode_backup.json")
PROVIDER = '''
# ---- Rivet local models (used when Rivet mode is on) ----
[model_providers.rivet]
name = "Rivet (local, offline)"
base_url = "http://127.0.0.1:4490/v1"
wire_api = "responses"
'''
MODELS = ("jetson", "pi-5", "pi-4", "pi-3", "esp32")


def split(text):
    """top-level lines (before the first [table]) and the rest"""
    m = re.search(r"(?m)^\s*\[", text)
    return (text[:m.start()], text[m.start():]) if m else (text, "")


def get(top, key):
    m = re.search(rf'(?m)^\s*{key}\s*=\s*"([^"]*)"\s*$', top)
    return m.group(1) if m else None


def put(top, key, val):
    line = f'{key} = "{val}"'
    if re.search(rf"(?m)^\s*{key}\s*=", top): return re.sub(rf"(?m)^\s*{key}\s*=.*$", line, top, count=1)
    return line + "\n" + top


def drop(top, key): return re.sub(rf"(?m)^\s*{key}\s*=.*\n?", "", top, count=1)


def status():
    t = open(CFG).read(); top, _ = split(t)
    on = get(top, "model_provider") == "rivet"
    return {"on": on, "model": get(top, "model") if on else None}


def on(model="jetson"):
    if model not in MODELS: model = "jetson"
    t = open(CFG).read()
    shutil.copy(CFG, CFG + f".bak-{time.strftime('%Y%m%d-%H%M%S')}")
    top, rest = split(t)
    if get(top, "model_provider") != "rivet":                  # save the originals only when switching from normal
        json.dump({"model": get(top, "model"), "model_provider": get(top, "model_provider")}, open(SAVE, "w"))
    top = put(put(top, "model", model), "model_provider", "rivet")
    if "[model_providers.rivet]" not in rest: rest = rest.rstrip("\n") + "\n" + PROVIDER
    open(CFG, "w").write(top + rest)
    return status()


def off():
    t = open(CFG).read(); top, rest = split(t)
    if get(top, "model_provider") != "rivet": return status()
    shutil.copy(CFG, CFG + f".bak-{time.strftime('%Y%m%d-%H%M%S')}")
    orig = json.load(open(SAVE)) if os.path.exists(SAVE) else {"model": None, "model_provider": None}
    top = put(top, "model", orig["model"]) if orig.get("model") else drop(top, "model")
    top = put(top, "model_provider", orig["model_provider"]) if orig.get("model_provider") else drop(top, "model_provider")
    open(CFG, "w").write(top + rest)
    return status()


if __name__ == "__main__":
    a = sys.argv[1:] or ["status"]
    r = on(a[1] if len(a) > 1 else "jetson") if a[0] == "on" else off() if a[0] == "off" else status()
    print(json.dumps(r))
