"""czsb: lossless on-disk compression of MoE expert scales/biases (bf16) for Rivet's streamed engines.

  build   : python3 czsb.py build SRC_MODEL_DIR OUT_DIR     -> OUT_DIR/experts-sb.lzfse + experts-sb.json (every block verified)
  testdir : python3 czsb.py testdir SRC_MODEL_DIR OUT_DIR   -> OUT_DIR gets APFS clones (0 bytes) of the shards with the scale/bias
            byte ranges hole-punched (they read back as zeros), plus small files copied. Proves the engine no longer needs them.
  apply   : python3 czsb.py apply MODEL_DIR    -> IN PLACE: verifies sidecar == shard bytes, then hole-punches them (frees the space)
  restore : python3 czsb.py restore MODEL_DIR  -> writes the bytes back (files bit-identical to before)
  runtime : import czsb; czsb.enable()   BEFORE stream_pi5.Store / arena3.Arena are created. A model dir that contains
            experts-sb.json is then read through the sidecar; any other model dir behaves exactly as before.
Uses only /usr/lib/libcompression.dylib (LZFSE), nothing to install."""
import os, sys, json, struct, ctypes, fcntl, time, glob
_lc = ctypes.CDLL("/usr/lib/libcompression.dylib")
for _f in (_lc.compression_decode_buffer, _lc.compression_encode_buffer):
    _f.restype = ctypes.c_size_t
    _f.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int]
LZFSE = 0x801
VBASE = 1 << 24                                  # "file descriptors" >= VBASE are sidecar tensors
PARTS = ("scales", "biases")
def is_exp(k): return (".experts.switch_glu." in k or ".mlp.experts." in k or ".switch_mlp." in k) and k.rsplit(".", 1)[-1] in PARTS

def headers(d):
    out = {}
    for fp in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with open(fp, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
        h.pop("__metadata__", None)
        for k, m in h.items(): out[k] = (fp, 8 + n + m["data_offsets"][0], m["data_offsets"][1] - m["data_offsets"][0], m["shape"])
    return out

def build(src, out):
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(out, exist_ok=True)
    H = {k: v for k, v in headers(src).items() if is_exp(k)}
    pool = ThreadPoolExecutor(8); meta = {}; pos = 0; raw = 0; t0 = time.time()
    def enc(b):
        o = ctypes.create_string_buffer(len(b) + 4096)
        n = _lc.compression_encode_buffer(ctypes.addressof(o), len(o), b, len(b), None, LZFSE)
        assert n > 0
        back = ctypes.create_string_buffer(len(b))
        assert _lc.compression_decode_buffer(ctypes.addressof(back), len(b), ctypes.addressof(o), n, None, LZFSE) == len(b) and back.raw == b, "verify failed"
        return o.raw[:n]
    with open(os.path.join(out, "experts-sb.lzfse"), "wb") as o:
        for k in sorted(H):
            fp, off, n, shape = H[k]; ne = shape[0]; st = n // ne
            with open(fp, "rb") as f: f.seek(off); data = f.read(n)
            blocks = list(pool.map(enc, [data[e * st:(e + 1) * st] for e in range(ne)]))
            offs = [pos]
            for b in blocks: o.write(b); pos += len(b); offs.append(pos)
            meta[k] = {"stride": st, "offs": offs}; raw += n
    json.dump({"algo": "lzfse", "tensors": meta}, open(os.path.join(out, "experts-sb.json"), "w"))
    print(f"[czsb] {len(meta)} tensors, {raw/2**30:.3f} GiB -> {pos/2**30:.3f} GiB (saves {(raw-pos)/2**30:.3f} GiB, {100*(1-pos/raw):.1f}%) in {time.time()-t0:.0f}s", flush=True)

def punch(fd, off, n, blk=4096):
    a = -(-off // blk) * blk; b = (off + n) // blk * blk
    if b > a: fcntl.fcntl(fd, 99, struct.pack("IIqq", 0, 0, a, b - a))      # F_PUNCHHOLE
    return max(0, b - a)

def testdir(src, out):
    import subprocess, shutil
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(src):
        s, d = os.path.join(src, f), os.path.join(out, f)
        if os.path.exists(d) or f.endswith(".orig") or f in ("dl.log", "urls.txt"): continue
        if f.endswith(".safetensors"): subprocess.run(["cp", "-c", s, d], check=True)      # APFS clone: no data copied
        elif os.path.isfile(s): shutil.copy(s, d)
    freed = 0; fds = {}
    for k, (fp, off, n, shape) in headers(out).items():
        if is_exp(k):
            if fp not in fds: fds[fp] = os.open(fp, os.O_RDWR)
            freed += punch(fds[fp], off, n)
    for fd in fds.values(): os.close(fd)
    print(f"[czsb] punched {freed/2**30:.3f} GiB of scale/bias ranges out of the clones in {out}", flush=True)


def _blocks(d):
    """yield (key, file, offset, nbytes, stride, offs) for every sidecar tensor of model dir d."""
    j = json.load(open(os.path.join(d, "experts-sb.json")))["tensors"]; H = headers(d)
    for k in sorted(j):
        if k in H: fp, off, n, shape = H[k]; yield k, fp, off, n, j[k]["stride"], j[k]["offs"]

def _dec(zfd, a, b, st):
    c = os.pread(zfd, b - a, a); o = ctypes.create_string_buffer(st)
    assert _lc.compression_decode_buffer(ctypes.addressof(o), st, c, b - a, None, LZFSE) == st
    return o.raw

def apply(d, _=None):
    """IN PLACE: for every expert scale/bias tensor, check the sidecar decodes to exactly the bytes in the shard, then free them."""
    zfd = os.open(os.path.join(d, "experts-sb.lzfse"), os.O_RDONLY); freed = 0
    for k, fp, off, n, st, offs in _blocks(d):
        fd = os.open(fp, os.O_RDWR)
        for e in range(n // st):
            assert os.pread(fd, st, off + e * st) == _dec(zfd, offs[e], offs[e + 1], st), f"sidecar does not match {k}[{e}] - nothing punched for it"
        freed += punch(fd, off, n); os.close(fd)
    print(f"[czsb] verified every block, freed {freed/2**30:.3f} GiB in {d}", flush=True)

def restore(d, _=None):
    """undo apply: write the original scale/bias bytes back into the shards (bit-identical files again)."""
    zfd = os.open(os.path.join(d, "experts-sb.lzfse"), os.O_RDONLY); w = 0
    for k, fp, off, n, st, offs in _blocks(d):
        fd = os.open(fp, os.O_RDWR)
        for e in range(n // st): w += os.pwrite(fd, _dec(zfd, offs[e], offs[e + 1], st), off + e * st)
        os.close(fd)
    print(f"[czsb] restored {w/2**30:.3f} GiB; experts-sb.* can now be deleted", flush=True)

class _CZ:
    def __init__(self, d):
        j = json.load(open(os.path.join(d, "experts-sb.json")))
        self.fd = os.open(os.path.join(d, "experts-sb.lzfse"), os.O_RDONLY); (fcntl.fcntl(self.fd, 48, 1) if os.environ.get("ES_PAGECACHE") != "1" else None)
        self.names = sorted(j["tensors"]); self.t = [j["tensors"][k] for k in self.names]
        self.id = {k: i for i, k in enumerate(self.names)}
    def read_into(self, tid, off, buf):
        t = self.t[tid]; st = t["stride"]
        if off % st or len(buf) != st:            # arena3's page-aligned background reads: [off, off+len) contains one whole expert
            e = -(-off // st); assert e * st + st <= off + len(buf), "sidecar tensors are read one whole expert at a time"
            buf = memoryview(buf)[e * st - off: e * st - off + st]
        else: e = off // st
        a, b = t["offs"][e], t["offs"][e + 1]
        c = _os.pread(self.fd, b - a, a)
        dst = (ctypes.c_char * st).from_buffer(buf)
        assert _lc.compression_decode_buffer(ctypes.addressof(dst), st, c, b - a, None, LZFSE) == st
        return st

_os = os; _cz = {}                                # VBASE-slot -> _CZ
class _OsShim:
    def __getattr__(self, n): return getattr(_os, n)
    def preadv(self, fd, bufs, off):
        if fd < VBASE: return _os.preadv(fd, bufs, off)
        return _cz[(fd - VBASE) >> 16].read_into((fd - VBASE) & 0xFFFF, off, bufs[0])
    def pread(self, fd, n, off):
        if fd < VBASE: return _os.pread(fd, n, off)
        b = bytearray(n); _cz[(fd - VBASE) >> 16].read_into((fd - VBASE) & 0xFFFF, off, memoryview(b)); return bytes(b)

def enable():
    """route expert scale/bias reads of any model dir holding experts-sb.json through the compressed sidecar."""
    import stream_pi5 as SP, arena3
    shim = _OsShim(); SP.os = shim; arena3.os = shim
    init0 = SP.Store.__init__
    def init(self, cache_mb, model_dir=None):
        init0(self, cache_mb, model_dir)
        if not os.path.exists(os.path.join(str(self.dir), "experts-sb.json")): return
        slot = len(_cz); cz = _cz[slot] = _CZ(str(self.dir)); n = 0
        for k, tid in cz.id.items():
            L = int(k.split(".layers.")[1].split(".")[0]); proj, part = k.split(".")[-2:]
            fd, base, stride, shape, dt = self.loc[(L, proj, part)]
            assert stride == cz.t[tid]["stride"]
            self.loc[(L, proj, part)] = (VBASE + (slot << 16) + tid, 0, stride, shape, dt); n += 1
        print(f"[czsb] {n} expert scale/bias tensors served from the compressed sidecar", flush=True)
    SP.Store.__init__ = init

if __name__ == "__main__":
    {"build": build, "testdir": testdir, "apply": apply, "restore": restore}[sys.argv[1]](os.path.expanduser(sys.argv[2]), os.path.expanduser(sys.argv[3]) if len(sys.argv) > 3 else None)
