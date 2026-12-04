"""Binary KV3 reader (v5; v4 buffers too). Stdlib + /opt/homebrew/bin/zstd. Local use only."""
import os; _R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
import struct, subprocess, sys

ZSTD = "/opt/homebrew/bin/zstd"

def lz4_block(src, out, n):
    """Append LZ4 block src to bytearray out (history = existing out) until n new bytes."""
    start = len(out); i = 0
    while i < len(src):
        t = src[i]; i += 1
        l = t >> 4
        if l == 15:
            while True:
                b = src[i]; i += 1; l += b
                if b != 255: break
        out += src[i:i + l]; i += l
        if i >= len(src): break
        off = src[i] | src[i + 1] << 8; i += 2
        m = t & 15
        if m == 15:
            while True:
                b = src[i]; i += 1; m += b
                if b != 255: break
        m += 4
        p = len(out) - off
        if off <= 0 or p < 0: raise ValueError("bad lz4 offset")
        if off >= m: out += out[p:p + m]
        else:
            for k in range(m): out.append(out[p + k])
    if len(out) - start != n: raise ValueError("lz4 size %d != %d" % (len(out) - start, n))
    return out[start:]

def _lz4_selftest():
    assert bytes(lz4_block(b"\x50hello", bytearray(), 5)) == b"hello"
    # "ab" literal then match off=2 len=6 -> "abababab" ; token 0x22
    assert bytes(lz4_block(b"\x22ab\x02\x00", bytearray(), 8)) == b"abababab"

def zstd(data):
    r = subprocess.run([ZSTD, "-dc", "-q"], input=bytes(data), capture_output=True)
    if r.returncode: raise ValueError("zstd failed")
    return r.stdout

def _dec(method, src, n):
    if method == 0: return bytes(src)
    if method == 1: return bytes(lz4_block(src, bytearray(), n))
    if method == 2:
        d = zstd(src)
        if len(d) != n: raise ValueError("zstd size")
        return d
    raise ValueError("compression %d" % method)

class _Lane:
    def __init__(s, b): s.b = b; s.o = 0
    def take(s, fmt):
        sz = struct.calcsize(fmt); v = struct.unpack_from("<" + fmt, s.b, s.o)[0]; s.o += sz; return v
    def arr(s, fmt, n):
        sz = struct.calcsize(fmt) * n; v = struct.unpack_from("<%d%s" % (n, fmt), s.b, s.o); s.o += sz; return v

def _lanes(buf, off, c1, c2, c4, c8):
    L = []
    for c, sz in ((c1, 1), (c2, 2), (c4, 4), (c8, 8)):
        if c > 0:
            off = (off + sz - 1) // sz * sz
            L.append(_Lane(buf[off:off + c * sz])); off += c * sz
        else: L.append(_Lane(b""))
    return L, off

def parse(blk):
    """blk: bytes of one KV3 block. Returns python dict/list tree (blobs as bytes)."""
    magic, = struct.unpack_from("<I", blk, 0)
    ver = magic & 0xFF
    if magic >> 8 != 0x4B5633 or ver not in (4, 5): raise ValueError("unsupported magic %08x" % magic)
    p = 20
    method, = struct.unpack_from("<I", blk, p); p += 4
    (dict_id, frame, c1, c4, c8, ntypes, _no, _na, usz, csz, nblocks, blobbytes, c2, bcsz) = \
        struct.unpack_from("<HHiiiiHHiiiiii", blk, p); p += 48
    u1, k1, u2, k2, b1, b2, b4, b8, _nn, nobj, _na2, _nae = struct.unpack_from("<12i", blk, p); p += 48
    if ver < 5: raise ValueError("v4 not implemented")
    d1 = _dec(method, blk[p:p + k1], u1); p += k1
    d2 = _dec(method, blk[p:p + k2], u2); p += k2
    L1, off = _lanes(d1, 0, c1, c2, c4, c8)
    cnt = L1[2].take("i") if c4 else 0
    # strings live in the rest of lane1 bytes
    sb = d1[off - 0:] if False else None
    strs_raw = L1[0].b[L1[0].o:]
    strings = []; q = 0
    for _ in range(cnt):
        e = strs_raw.index(0, q); strings.append(strs_raw[q:e].decode("utf-8", "replace")); q = e + 1
    L1[0].o = q
    objlens = struct.unpack_from("<%di" % nobj, d2, 0)
    L2, off2 = _lanes(d2, nobj * 4, b1, b2, b4, b8)
    types = d2[off2:off2 + ntypes]; off2 += ntypes
    blobs = []
    if nblocks:
        lens = struct.unpack_from("<%di" % nblocks, d2, off2); off2 += 4 * nblocks + 4
        rest = blk[p:p + csz - k1 - k2]
        if method == 2:
            allb = zstd(rest) if rest and rest[:4] == b"\x28\xb5\x2f\xfd" else b""
            q = 0
            for n in lens: blobs.append(allb[q:q + n]); q += n
        elif method == 1:
            rest = blk[p:]  # csz field undercounts for small lz4 blocks
            out = bytearray(); fr = d2[off2:]; fo = 0; q = 0
            for n in lens:
                got = 0
                while got < n:
                    cl, = struct.unpack_from("<H", fr, fo); fo += 2
                    st = len(out); lz4_block(rest[q:q + cl], out, min(frame, n - got)); q += cl; got += len(out) - st
                blobs.append(bytes(out[len(out) - n:]))
        else:
            q = 0
            for n in lens: blobs.append(rest[q:q + n]); q += n
    S = dict(types=types, ti=0, objl=objlens, oi=0, bl=blobs, bi=0, strings=strings)
    # lanes: [1,2,4,8]; main = L2, aux = L1
    def rtype():
        b = S["types"][S["ti"]]; S["ti"] += 1
        if b & 0x80: S["ti"] += 1
        if b & 0x40: S["ti"] += 1
        return b & 0x3F
    def gs(i): return strings[i] if 0 <= i < len(strings) else ""
    FM = {20: ("h", 1), 21: ("H", 1), 11: ("i", 2), 12: ("I", 2), 19: ("f", 2), 3: ("q", 3), 4: ("Q", 3), 5: ("d", 3), 22: ("b", 0), 23: ("B", 0)}
    def prim(t, lane):
        fmt, li = FM[t]
        return lane[li].take(fmt)
    def val(t, lane):
        if t == 1: return None
        if t == 2: return L2[0].take("B") != 0
        if t == 13: return True
        if t == 14: return False
        if t in (15,): return 0
        if t == 16: return 1
        if t == 17: return 0.0
        if t == 18: return 1.0
        if t == 26: return 0
        if t == 27: return 1
        if t in FM: return prim(t, lane)
        if t == 6: return gs(L2[2].take("i"))
        if t == 7:
            v = blobs[S["bi"]]; S["bi"] += 1; return v
        if t == 8:
            n = L2[2].take("i"); return [item(None) for _ in range(n)]
        if t in (10, 24, 25):
            n = L2[2].take("i") if t == 10 else L2[0].take("B")
            st = rtype(); ln = L1 if t == 25 else L2
            return [val(st, ln) for _ in range(n)]
        if t == 9:
            n = objlens[S["oi"]]; S["oi"] += 1
            d = {}
            for _ in range(n):
                tt = rtype(); k = gs(L2[2].take("i")); d[k] = val(tt, L2)
            return d
        raise ValueError("node type %d" % t)
    def item(_):
        return val(rtype(), L2)
    return val(rtype(), L2)

def read_resource(path):
    """Returns {fourcc: parsed tree} for every KV3 block in a compiled resource."""
    d = open(path, "rb").read()
    nb, = struct.unpack_from("<I", d, 12); res = {}
    for i in range(nb):
        o = 16 + 12 * i; cc = d[o:o + 4].decode(); rel, sz = struct.unpack_from("<II", d, o + 4)
        blk = d[o + 4 + rel:o + 4 + rel + sz]
        if blk[:4] in (b"\x05\x33\x56\x4b",):
            try: res[cc] = parse(blk)
            except Exception as e: res[cc] = "ERR %r" % e
    return res

if __name__ == "__main__":
    _lz4_selftest()
    r = read_resource(sys.argv[1] if len(sys.argv) > 1 else _R + "/data/valve/de_dust2_world_physics.vmdl_c")
    for k in ("CTRL", "DATA"):
        v = r.get(k); print(k, list(v) if isinstance(v, dict) else v)
