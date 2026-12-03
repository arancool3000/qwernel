"""Rivet's local knowledge base: up to 10 GB of saved web pages the models can search offline.

- lookup(text): the best saved passages for a question (SQLite full-text search), used before every reply.
- queue(question, reason): remember something a model got wrong or didn't know.
- A background learner checks the queue every minute; whenever the Mac is online it searches the web,
  reads the top pages and saves them, so next time the answer is on disk.
"""
import os, re, sqlite3, sys, threading, time

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge")
DB = os.path.join(DIR, "kb.sqlite")
CAP_BYTES = 10 * 1024**3                       # the owner's limit: 10 GB
CHUNK = 1500
os.makedirs(DIR, exist_ok=True)
sys.path.insert(0, os.path.expanduser("~/Toolbox"))
_lock = threading.Lock()
STOP = set("the a an and or of to in on for is are was were be been it this that with as at by from what which who how why when where do does did can could would should i you me my your about tell give list every all any some more most not no yes please explain".split())


def _db():
    c = sqlite3.connect(DB, timeout=30)
    c.executescript("""
        CREATE TABLE IF NOT EXISTS queue(id INTEGER PRIMARY KEY, question TEXT UNIQUE, reason TEXT, added REAL, done REAL, tries INTEGER DEFAULT 0);
        CREATE VIRTUAL TABLE IF NOT EXISTS pages USING fts5(title, body, url UNINDEXED, topic UNINDEXED, added UNINDEXED);
    """)
    return c


def _terms(text):
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-\.]{1,}", text.lower())
    return [w.strip(".-") for w in words if w not in STOP and len(w.strip(".-")) > 1][:12]


def lookup(text, k=3, max_chars=2400):
    """Saved passages relevant to text, or '' (needs at least 2 of the question's key words to match)."""
    t = _terms(text)
    if len(t) < 1: return ""
    q = " OR ".join('"' + w.replace('"', "") + '"' for w in t)
    try:
        with _lock, _db() as c:
            rows = c.execute("SELECT title, body, url FROM pages WHERE pages MATCH ? ORDER BY bm25(pages) LIMIT 12", (q,)).fetchall()
    except Exception:
        return ""
    out, used = [], 0
    need = 2 if len(t) >= 2 else 1
    for title, body, url in rows:
        low = (title + " " + body).lower()
        if sum(w in low for w in t) < need: continue
        snip = body[:800]
        out.append(f"- {title} ({url}):\n  {snip}")
        used += len(snip)
        if len(out) >= k or used > max_chars: break
    return "\n".join(out)


# ---- offline Wikipedia (Kiwix .zim with its built-in full-text index): real facts, no internet needed
_ZIM = [None]
def _zim():
    import glob
    if _ZIM[0] is None:
        files = [f for f in sorted(glob.glob(os.path.join(DIR, "wiki", "*.zim"))) if not os.path.exists(f + ".aria2")]
        if not files: return None
        from libzim.reader import Archive
        _ZIM[0] = Archive(files[-1])
    return _ZIM[0]

def wiki(query, k=3, chars=1500):
    """Top offline-Wikipedia articles for a query, as plain text."""
    try:
        z = _zim()
        if not z: return ""
        import html as _h
        from libzim.search import Query, Searcher
        from libzim.suggestion import SuggestionSearcher
        paths = []
        # 1) article titles first (reliable for names: "Raspberry Pi", "Casio"), from the question with filler words removed
        core = " ".join(w for w in re.findall(r"[\w.+-]+", query) if w.lower() not in STOP and w.lower() not in ("specifications", "specs", "details", "information", "info", "history", "meaning"))
        words = core.split()
        for n in range(len(words), 0, -1):                 # "Raspberry Pi 5 specs" -> "Raspberry Pi 5" -> "Raspberry Pi"
            got = list(SuggestionSearcher(z).suggest(" ".join(words[:n])).getResults(0, k))
            if got: paths += got; break
        # 2) then full-text matches
        paths += list(Searcher(z).search(Query().set_query(query)).getResults(0, k))
        out = []
        seen = set()
        for path in list(dict.fromkeys(paths)):
            if len(out) >= k: break
            e = z.get_entry_by_path(path)
            if e.is_redirect: e = e.get_redirect_entry()
            if e.path in seen: continue
            seen.add(e.path)
            t = bytes(e.get_item().content).decode("utf-8", "replace")
            t = re.sub(r"(?is)<(script|style|table)[^>]*>.*?</\1>", " ", t)
            t = _h.unescape(re.sub(r"<[^>]+>", " ", t)); t = re.sub(r"\s+", " ", t).strip()
            out.append(f"- {e.title} (offline Wikipedia):\n  {t[:chars]}")
        return "\n".join(out)
    except Exception as ex:
        return ""

def search(query):
    """The knowledge_search tool: saved passages, or a clear 'nothing saved' (and queue it to learn later)."""
    w = wiki(query)
    r = lookup(query, k=4, max_chars=4000)
    if w or r: return ((w and "From offline Wikipedia:\n" + w + "\n\n") or "") + ((r and "From Rivet's saved knowledge:\n" + r) or "")
    queue(query, "searched, not saved yet")
    return "Nothing saved about this yet (queued to learn next time the Mac is online). Use web_search if you can, otherwise say you don't know."


def queue(question, reason=""):
    question = (question or "").strip()[:400]
    if len(question) < 6: return
    try:
        with _lock, _db() as c:
            c.execute("INSERT OR IGNORE INTO queue(question, reason, added) VALUES (?,?,?)", (question, reason, time.time()))
    except Exception:
        pass


def stats():
    try:
        with _lock, _db() as c:
            pending = c.execute("SELECT count(*) FROM queue WHERE done IS NULL").fetchone()[0]
            learned = c.execute("SELECT count(*) FROM queue WHERE done IS NOT NULL").fetchone()[0]
            chunks = c.execute("SELECT count(*) FROM pages").fetchone()[0]
        return {"pending": pending, "learned": learned, "passages": chunks, "mb": round(os.path.getsize(DB) / 2**20, 1)}
    except Exception:
        return {}


def _save(c, topic, title, url, text):
    text = re.sub(r"\s+\n", "\n", text).strip()
    for i in range(0, min(len(text), 60000), CHUNK):
        part = text[i:i + CHUNK].strip()
        if len(part) > 200: c.execute("INSERT INTO pages(title, body, url, topic, added) VALUES (?,?,?,?,?)", (title, part, url, topic, time.time()))


def _trim(c):
    while os.path.getsize(DB) > CAP_BYTES:              # over 10 GB: forget the oldest pages first
        c.execute("DELETE FROM pages WHERE rowid IN (SELECT rowid FROM pages ORDER BY added LIMIT 2000)")
        c.commit(); c.execute("VACUUM")


def learn_one(question):
    import web_tools as W
    res = W.web_search(question)
    if res == W.OFFLINE or res.startswith("Couldn't"): return False   # offline: try again later
    hits = re.findall(r"^- (.*)\n  (https?://\S+)\n  (.*)$", res, re.M)
    with _lock, _db() as c:
        for title, url, snip in hits:
            c.execute("INSERT INTO pages(title, body, url, topic, added) VALUES (?,?,?,?,?)", (title, snip, url, question, time.time()))
        for title, url, _ in hits[:3]:
            page = W.read_webpage(url)
            if page and page != W.OFFLINE: _save(c, question, title, url, page)
        _trim(c)
    return True


def _learner():
    while True:
        time.sleep(60)
        try:
            with _lock, _db() as c:
                rows = c.execute("SELECT id, question FROM queue WHERE done IS NULL AND tries < 20 ORDER BY added LIMIT 3").fetchall()
            for qid, question in rows:
                ok = learn_one(question)
                with _lock, _db() as c:
                    if ok: c.execute("UPDATE queue SET done=? WHERE id=?", (time.time(), qid))
                    else: c.execute("UPDATE queue SET tries=tries+1 WHERE id=?", (qid,))
                if not ok: break                       # offline: wait for the next round
        except Exception:
            pass


def start():
    threading.Thread(target=_learner, daemon=True).start()


# what counts as "the model didn't know" / "the user corrected it"
UNSURE = re.compile(r"\b(i (?:do not|don't) know|i'?m not (?:sure|certain)|i am not (?:sure|certain)|i (?:don't|do not) have (?:reliable |specific |enough )?(?:information|data|details)|not in my knowledge|can't verify|cannot verify|i'?m unsure)\b", re.I)
CORRECTION = re.compile(r"^\s*(no\b|nope\b|wrong\b|that'?s (?:wrong|not right|incorrect)|you(?:'re| are) wrong|not what i|incorrect\b|actually\b|it(?:'s| is) (?:actually|called))|\b(you are wrong|you're wrong|that is wrong|not even close|that's not it)\b", re.I)
