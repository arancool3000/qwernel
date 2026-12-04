"""Rivet Live: realtime, fully local voice conversation.

ear (Apple on-device streaming STT + echo cancellation + pitch/loudness)
  -> turn-taking, barge-in, prosody summary, sparse varied backchannels
  -> brain (Pico = LFM2 8B fully in RAM, OpenAI chat API, streaming; was Pi 3 / gpt-oss until 4 Dec)
  -> Kokoro voice, sentence by sentence, voice/accent/speed switchable by the brain.
"""
import json, os, queue, random, re, subprocess, sys, tempfile, threading, time, urllib.request
import numpy as np, sounddevice as sd
from kokoro_onnx import Kokoro

HERE = os.path.dirname(os.path.abspath(__file__))
LV = os.path.expanduser("~/LocalVoice")
BRAIN = os.environ.get("LIVE_BRAIN", "http://127.0.0.1:1237/v1/chat/completions")
LOCALE = os.environ.get("LIVE_LOCALE", "en-GB")

VOICES = {  # name the brain can ask for -> (kokoro voice, kokoro lang)
    "american woman": ("af_heart", "en-us"), "american man": ("am_michael", "en-us"),
    "british woman": ("bf_emma", "en-gb"), "british man": ("bm_george", "en-gb"),
    "french": ("ff_siwis", "fr-fr"), "spanish": ("ef_dora", "es"), "italian": ("if_sara", "it"),
    "hindi": ("hf_alpha", "hi"), "japanese": ("jf_alpha", "ja"), "portuguese": ("pf_dora", "pt-br"),
    "chinese": ("zf_xiaobei", "cmn"),
}
state = {"voice": "american woman", "speed": 1.05, "pitch": float(os.environ.get("LIVE_PITCH", "1.0"))}
IPA_FIX = {"octopuses": "ˈɒktəpʊsɪz", "octopus": "ˈɒktəpʊs", "gif": "dʒˈɪf", "nginx": "ˈɛndʒɪn ˈɛks", "sql": "ˈsiːkwəl",
           "gui": "ɡˈuːi", "rivet": "ɹˈɪvɪt", "kokoro": "kəkˈɔːɹəʊ"}
_ipa_cache = {}
def say_as(text, lang):
    """phonemes for the whole text, with Kokoro's known mispronunciations swapped for correct IPA."""
    ph = tts.tokenizer.phonemize(text, lang)
    for w in set(re.findall(r"[A-Za-z]+", text.lower())) & set(IPA_FIX):
        k = (w, lang)
        if k not in _ipa_cache: _ipa_cache[k] = tts.tokenizer.phonemize(w, lang).strip(" .")
        if _ipa_cache[k]: ph = ph.replace(_ipa_cache[k], IPA_FIX[w])
    return ph

SYSTEM = ("You are Rivet Live, a voice companion, running fully on this Mac. This is a spoken, realtime conversation: "
          "reply in short natural spoken sentences (usually 1-3), no markdown, no lists, no emojis, no code blocks. "
          "Each user turn starts with a [voice: ...] note measured from the user's actual audio (pitch, loudness, pace, ending contour). "
          "Use it the way a person uses tone of voice: notice excitement, hesitation, tiredness, questions asked with rising pitch, and match the mood; "
          "never read the note back or mention it unless asked. "
          "You can change how YOU sound. Put a control tag at the very start of a reply, e.g. [voice=british man] or [speed=1.2] or both. "
          "Voices: " + ", ".join(VOICES) + ". Speed 0.7 (slow, calm) to 1.4 (fast, excited). [pitch=1.0] is your base voice, 0.85 deeper, 1.3 higher. Use this when asked for an accent or tone, "
          "or to fit the moment (slower and calmer when they're upset, quicker when he's hyped). ")

tts = Kokoro(os.path.join(LV, "kokoro-v1.0.onnx"), os.path.join(LV, "voices-v1.0.bin"))
SR = 24000

# ------------------------------------------------------------------ speaking
class Mouth:
    def __init__(self):
        self.q, self.stop, self.speaking, self.until = queue.Queue(), threading.Event(), False, 0.0
        threading.Thread(target=self._run, daemon=True).start()

    def say(self, text, voice=None, speed=None):
        self.q.put((text, voice or state["voice"], speed or state["speed"]))

    def clip(self, audio):
        self.q.put(audio)

    def cut(self):                                  # barge-in: stop now, drop the queue
        self.stop.set()
        while not self.q.empty():
            try: self.q.get_nowait()
            except queue.Empty: break
        sd.stop()

    def _run(self):
        while True:
            item = self.q.get()
            self.stop.clear()
            if isinstance(item, np.ndarray):
                audio = item
            else:
                text, voice, speed = item
                v, lang = VOICES.get(voice, VOICES["british woman"])
                pitch = state["pitch"]          # higher pitch: render slower, play faster -> same pace, higher voice
                try:
                    if lang.startswith("en"): audio, _ = tts.create(say_as(text, lang), voice=v, speed=float(speed) / pitch, lang=lang, is_phonemes=True)
                    else: audio, _ = tts.create(text, voice=v, speed=float(speed) / pitch, lang=lang)
                except Exception as e: print("[voice error]", e); continue
            if self.stop.is_set(): continue
            audio = np.concatenate([np.zeros(int(SR * 0.12), np.float32), np.asarray(audio, np.float32)])   # lead-in, so the first sound isn't clipped ("lon it")
            self.said = (getattr(self, "said", "") + " " + (item[0] if not isinstance(item, np.ndarray) else "")).lower()[-600:]
            self.speaking = True
            rate = int(SR * (state["pitch"] if not isinstance(item, np.ndarray) else 1.0))
            sd.play(audio, rate)
            end = time.time() + len(audio) / rate
            while time.time() < end and not self.stop.is_set(): time.sleep(0.02)
            self.speaking = False
            self.until = time.time()
            if self.q.empty():
                try: ear_cmd.write("reset\n"); ear_cmd.flush()     # drop whatever the mic caught of our own voice
                except Exception: pass

mouth = Mouth()

# ------------------------------------------------------------------ backchannels
# varied, sparse, picked by what the voice is doing. Never on a schedule, never twice in a row.
BC = {
    "neutral": ["mm-hm", "yeah", "right", "okay", "I see", "sure"],
    "excited": ["oh nice", "no way", "ooh", "oh wow", "ha!"],
    "low": ["mm", "oh no", "ah", "hmm"],
}
BC_AUDIO = {k: [(w, tts.create(w, voice=VOICES["british woman"][0], speed=1.0, lang="en-gb")[0] * 0.7) for w in ws] for k, ws in BC.items()}

class Backchannel:
    def __init__(self):
        self.last_t, self.last_w, self.turn_start, self.count = 0.0, None, 0.0, 0

    def new_turn(self):
        self.turn_start, self.count = time.time(), 0

    def maybe(self, pause_ms, mood, words):
        now = time.time()
        if mouth.speaking or words < 6: return
        if now - self.turn_start < 3.5 or now - self.last_t < 6 + 3 * self.count: return   # gets rarer as the turn goes on
        if not (280 <= pause_ms <= 650): return                                           # a breath, not the end of a turn
        if random.random() > 0.35: return                                                  # people often stay silent
        opts = [c for c in BC_AUDIO[mood] if c[0] != self.last_w]
        w, a = random.choice(opts)
        mouth.clip(a); self.last_t, self.last_w = now, w; self.count += 1

bc = Backchannel()

# ------------------------------------------------------------------ prosody
class Prosody:
    def __init__(self): self.reset()
    def reset(self): self.hz, self.db, self.t0 = [], [], time.time()
    def add(self, db, hz):
        self.db.append(db)
        if hz: self.hz.append(hz)
    def mood(self):
        if len(self.hz) < 10: return "neutral"
        p, d = np.array(self.hz[-60:]), np.array(self.db[-60:])
        base = np.median(self.hz) or 1
        st = 12 * np.log2(p / base); st = st[np.abs(st) < 7]
        if len(st) >= 8 and np.percentile(st, 85) - np.percentile(st, 15) > 6 and d.mean() > -38: return "excited"
        if p.mean() < base * 0.92 and d.mean() < -45: return "low"
        return "neutral"
    def note(self, words):
        if not self.hz: return "[voice: no clear pitch]"
        p, d = np.array(self.hz), np.array(self.db)
        loud = d[d > -60]
        dur = max(time.time() - self.t0, 0.5)
        tail = np.array(self.hz[-12:]) if len(self.hz) >= 12 else p
        head = p[: max(3, len(p) // 3)]
        contour = "rising at the end (question-like)" if tail.mean() > head.mean() * 1.12 else ("falling at the end" if tail.mean() < head.mean() * 0.9 else "level")
        st = 12 * np.log2(p / np.median(p))            # semitones from the speaker's own median pitch
        st = st[np.abs(st) < 7]                         # drop octave-jump glitches from the pitch tracker
        spread = (np.percentile(st, 85) - np.percentile(st, 15)) if len(st) >= 8 else 0
        expr = "very animated" if spread > 9 else ("expressive" if spread > 5.5 else ("normal intonation" if spread > 2.5 else "flat/monotone"))
        level = loud.mean() if len(loud) else -60
        vol = "loud" if level > -30 else ("quiet" if level < -45 else "normal volume")
        pace = len(words) / dur * 60
        speed = "fast" if pace > 190 else ("slow" if pace < 110 else "normal pace")
        return f"[voice: pitch ~{p.mean():.0f} Hz, {expr}, {contour}, {vol}, {speed} ({pace:.0f} wpm)]"

pros = Prosody()

# ------------------------------------------------------------------ brain
history = [{"role": "system", "content": SYSTEM}]
FINAL = "<|channel|>final<|message|>"
TAG = re.compile(r"^\s*\[(voice|speed|pitch)\s*=\s*([^\]]+)\]\s*", re.I)

def harmony(msgs):
    """gpt-oss prompt that skips the private thinking step: the reply starts straight in the spoken (final) channel."""
    p = ("<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nReasoning: low\n"
         "# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>")
    p += f"<|start|>developer<|message|># Instructions\n\n{SYSTEM}<|end|>"
    for m in msgs:
        if m["role"] == "user": p += f"<|start|>user<|message|>{m['content']}<|end|>"
        elif m["role"] == "assistant": p += f"<|start|>assistant<|channel|>final<|message|>{m['content']}<|end|>"
    return p + "<|start|>assistant<|channel|>final<|message|>"

def think(user_text, note, gen):
    history.append({"role": "user", "content": f"{note} {user_text}"})
    req = {"model": "default_model", "messages": [history[0]] + history[1:][-23:], "stream": True, "temperature": 0.7, "max_tokens": 300}
    try:
        r = urllib.request.urlopen(urllib.request.Request(BRAIN, json.dumps(req).encode(), {"Content-Type": "application/json"}), timeout=120)
    except Exception as e:
        print("[brain error]", e); return
    buf, full, tags_done = "", "", False
    for line in r:
        if gen != turn_gen[0]: r.close(); return            # he talked over us: drop the rest
        line = line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"): continue
        try: c = (json.loads(line[5:])["choices"][0].get("delta") or {}).get("content") or ""
        except Exception: continue
        c = re.sub(r"<\|[a-z_]+\|>", "", c)
        if not c: continue
        buf += c; full += c
        if not tags_done:
            while True:
                m = TAG.match(buf)
                if not m: break
                k, v = m.group(1).lower(), m.group(2).strip().lower()
                if k == "voice" and v in VOICES: state["voice"] = v
                if k == "speed":
                    try: state["speed"] = min(1.5, max(0.6, float(v)))
                    except ValueError: pass
                if k == "pitch":
                    try: state["pitch"] = min(1.35, max(0.8, float(v)))
                    except ValueError: pass
                buf = buf[m.end():]
            if buf.strip() and not buf.lstrip().startswith("["): tags_done = True
        while tags_done:                                    # speak each finished sentence right away
            m = re.search(r"(.+?[.!?…])(\s|$)", buf, re.S)
            if not m: break
            mouth.say(m.group(1).strip()); buf = buf[m.end():]
            print("Rivet:", m.group(1).strip(), flush=True)
    if buf.strip() and gen == turn_gen[0]:
        mouth.say(buf.strip()); print("Rivet:", buf.strip(), flush=True)
    history.append({"role": "assistant", "content": TAG.sub("", full).strip()})

turn_gen = [0]

# ------------------------------------------------------------------ doing things (mouse, apps, web, files)
ACTION = re.compile(r"\b(move|click|double.?click|scroll|drag|type|press|open|launch|close|quit|switch to|search( for| the web)?|look up|google|"
                    r"screenshot|what'?s on (my|the) screen|go to|play|pause|volume|mute|find (the|my) file|read (the|my) file|weather|news)\b", re.I)
def act(user_text, gen):
    """Hand an action to Rivet's full toolset (Mac control, web, files) and say the result."""
    mouth.say(random.choice(["On it.", "Sure, one sec.", "Okay, doing that now."]))
    body = {"model": os.environ.get("LIVE_ACTION_MODEL", "aran/jetson"), "think": "off", "perm": "bypass", "from_live": True,
            "tools": ["mac", "web", "files"],
            "messages": [{"role": "user", "content": user_text + "\n(Spoken request from Live voice mode: do it with your tools, then reply in one short spoken sentence, no markdown. If a tool result starts with Error, say honestly that it did not work. To see the screen use read_screen; click things with click_text; keys with hotkey.)"}]}
    final = ""
    try:
        r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:4480/chat", json.dumps(body).encode(),
                                   {"Content-Type": "application/json", "X-Rivet": "1"}), timeout=600)
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:"): continue
            try: ev = json.loads(line[5:])
            except Exception: continue
            if ev.get("tool"): print("Rivet tool:", ev["tool"], flush=True)
            if "text_replace" in ev and ev["text_replace"]: final = ev["text_replace"]
            if ev.get("error"): final = "Sorry, that didn't work: " + str(ev["error"])[:120]
    except Exception as e:
        final = "Sorry, I couldn't reach my tools."
        print("[action error]", e, flush=True)
    final = re.sub(r"[*_`#>]", "", final).strip() or "Done."
    print("Rivet:", final, flush=True)
    if gen == turn_gen[0]: mouth.say(final)
    history.append({"role": "user", "content": user_text}); history.append({"role": "assistant", "content": final})

# ------------------------------------------------------------------ ear loop
def main():
    fifo = tempfile.mktemp(prefix="rivet-ear-"); os.mkfifo(fifo)
    cmd_fifo = fifo + ".in"; os.mkfifo(cmd_fifo)
    subprocess.Popen(["open", "-g", "-n", "-a", os.path.join(HERE, "RivetEar.app"), "--stdout", fifo, "--stdin", cmd_fifo, "--args", LOCALE, "noaec"])
    global ear_cmd
    ear_cmd = open(cmd_fifo, "w")
    ear = open(fifo)
    partial, last_change, last_loud, voiced = "", time.time(), time.time(), False
    last_turn, turn_peak = "", -100.0
    print("Rivet Live: listening. Talk whenever you like (Ctrl+C to stop).", flush=True)
    END_MS = 900                                   # your words stopped changing this long = your turn is over
    for line in ear:
        try: ev = json.loads(line)
        except Exception: continue
        if "error" in ev: print("[ear]", ev["error"], flush=True); break
        now = time.time()
        if "db" in ev:
            if ev["db"] > -48:
                last_loud = now
                if voiced: pros.add(ev["db"], ev["hz"]); turn_peak = max(turn_peak, ev["db"])
            if voiced and partial.strip():
                quiet_ms = (now - last_change) * 1000
                bc.maybe((now - last_loud) * 1000, pros.mood(), len(partial.split()))
                if quiet_ms > END_MS and (now - last_loud) * 1000 > 350:
                    text, note = partial.strip(), pros.note(partial.split())
                    partial, voiced = "", False
                    if turn_peak < -40 or not pros.hz:          # no real voice behind it: the recogniser guessed at noise
                        turn_peak = -100.0; continue
                    turn_peak = -100.0; last_turn = text.lower()
                    print("You:", text, note, flush=True)
                    turn_gen[0] += 1
                    try: ear_cmd.write("reset\n"); ear_cmd.flush()
                    except Exception: pass
                    if ACTION.search(text): threading.Thread(target=act, args=(text, turn_gen[0]), daemon=True).start()
                    else: threading.Thread(target=think, args=(text, note, turn_gen[0]), daemon=True).start()
        elif "partial" in ev or "final" in ev:
            t = ev.get("partial") or ev.get("final") or ""
            if t and not voiced and t.lower() == last_turn: continue     # the recogniser re-sending the turn we already answered
            if t and (mouth.speaking or not mouth.q.empty() or now - mouth.until < 1.2):   # echo filter while Rivet talks
                said = set(re.findall(r"[a-z']+", getattr(mouth, "said", "")))
                w = re.findall(r"[a-z']+", t.lower())
                fresh = [x for x in w if x not in said]
                if len(fresh) < 3 or len(fresh) / max(len(w), 1) < 0.6: continue    # mostly Rivet's own words: ignore
            if t and t != partial:
                if not voiced: pros.reset(); bc.new_turn(); voiced = True
                partial, last_change = t, now
                if mouth.speaking and len(t.split()) >= 2:   # real barge-in, not a cough
                    mouth.cut(); turn_gen[0] += 1

if __name__ == "__main__":
    try: main()
    except KeyboardInterrupt: pass
    finally: subprocess.run(["pkill", "-f", "RivetEar.app/Contents/MacOS/ear"])
