"""CS:GO .dem -> tick-exact JSON events. Stdlib only. Usage: demoevents.py in.dem [out.json]"""
import json, struct, sys

HDR = 1072  # 8+4+4+4*260+4+4+4+4
KEEP = {"player_death", "bomb_planted", "bomb_defused", "bomb_exploded", "round_start",
        "round_end", "round_freeze_end", "player_connect", "player_info", "bomb_begindefuse",
        "round_announce_warmup", "begin_new_match", "round_officially_ended"}


def varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1
        r |= (c & 0x7F) << s; s += 7
        if c < 0x80:
            return r, i


def pb(b):
    """Decode a protobuf message to list of (field, value) (len-delimited stay bytes)."""
    i, out = 0, []
    while i < len(b):
        k, i = varint(b, i); f, w = k >> 3, k & 7
        if w == 0: v, i = varint(b, i)
        elif w == 2:
            n, i = varint(b, i); v = b[i:i + n]; i += n
        elif w == 5: v = struct.unpack_from("<f", b, i)[0]; i += 4
        elif w == 1: v = struct.unpack_from("<Q", b, i)[0]; i += 8
        else: raise ValueError("wiretype %d" % w)
        out.append((f, v))
    return out


class Bits:
    def __init__(s, b): s.b, s.p = b, 0
    def read(s, n):
        v = int.from_bytes(s.b[s.p >> 3:(s.p + n + 7) >> 3 + 1], "little") if False else 0
        for k in range(n):
            byte = s.b[(s.p + k) >> 3]
            v |= ((byte >> ((s.p + k) & 7)) & 1) << k
        s.p += n
        return v
    def cstr(s):
        out = bytearray()
        while True:
            c = s.read(8)
            if c == 0: return out.decode("utf-8", "replace")
            out.append(c)


def parse_stringtables(data, users):
    """cmd 9 dump: uncompressed, no delta coding. Fills users[entity_index]=(name,userid)."""
    b = Bits(data)
    for _ in range(b.read(8)):
        name = b.cstr()
        for _ in range(b.read(16)):
            b.cstr()  # entry name
            if b.read(1):
                n = b.read(16)
                raw = bytes(b.read(8) for _ in range(n))
                if name == "userinfo" and n >= 148:
                    users.append((raw[16:144].split(b"\0")[0].decode("utf-8", "replace"),
                                  struct.unpack_from(">i", raw, 144)[0]))
        if b.read(1):  # client-side entries
            for _ in range(b.read(16)):
                b.cstr()
                if b.read(1):
                    n = b.read(16); b.p += 8 * n
        if name == "userinfo": return


def parse(path):
    d = open(path, "rb").read()
    if d[:8] != b"HL2DEMO\0": raise ValueError("not a demo")
    ver, net = struct.unpack_from("<ii", d, 8)
    hdr = {"demo_protocol": ver, "network_protocol": net,
           "map": d[536:796].split(b"\0")[0].decode(),
           "playback_time": struct.unpack_from("<f", d, 1056)[0],
           "playback_ticks": struct.unpack_from("<i", d, 1060)[0],
           "playback_frames": struct.unpack_from("<i", d, 1064)[0]}
    hdr["tickrate"] = round(hdr["playback_ticks"] / hdr["playback_time"], 2) if hdr["playback_time"] > 0 else 0  # unfinalized header (still recording) -> 0
    i, desc, events, users, rnd, truncated, last_tick = HDR, {}, [], [], 0, False, 0
    while i + 6 <= len(d):
        cmd, tick = struct.unpack_from("<Bi", d, i); i += 6  # cmd, tick, playerslot
        if cmd == 7: break
        if cmd in (1, 2):
            i += 152 + 8
            n = struct.unpack_from("<i", d, i)[0]; i += 4
            body = d[i:i + n]; i += n
            if len(body) < n: truncated = True; break
            if tick > last_tick: last_tick = tick
            j = 0
            while j < len(body):
                t, j = varint(body, j); sz, j = varint(body, j)
                m = body[j:j + sz]; j += sz
                if t == 30:
                    for f, v in pb(m):
                        if f == 1:
                            did, nm, keys = 0, "", []
                            for f2, v2 in pb(v):
                                if f2 == 1: did = v2
                                elif f2 == 2: nm = v2.decode()
                                elif f2 == 3:
                                    kk = dict(pb(v2)); keys.append((kk.get(2, b"").decode(), kk.get(1, 0)))
                            desc[did] = (nm, keys)
                elif t == 25:
                    ms = pb(m); eid = next((v for f, v in ms if f == 2), None)
                    if eid not in desc or desc[eid][0] not in KEEP: continue
                    nm, _ = desc[eid]; ev = {"event": nm, "tick": tick}
                    for f, v in ms:
                        if f == 3:
                            kk = dict(pb(v)); ty = kk.get(1, 0)
                            val = {1: lambda: kk.get(2, b"").decode("utf-8", "replace"), 2: lambda: kk.get(3),
                                   3: lambda: kk.get(4), 4: lambda: kk.get(5), 5: lambda: kk.get(6),
                                   6: lambda: bool(kk.get(7)), 7: lambda: kk.get(8)}[ty]()
                            ev[desc[eid][1][len([1 for k in ev if k not in ("event", "tick")])][0]] = val
                    events.append(ev)
        elif cmd in (3, 4 + 100): pass
        elif cmd == 4:
            n = struct.unpack_from("<i", d, i)[0]; i += 4 + n
        elif cmd == 5:
            n = struct.unpack_from("<i", d, i + 4)[0]; i += 8 + n
        elif cmd in (6, 8, 9):
            n = struct.unpack_from("<i", d, i)[0]; i += 4
            if cmd == 9 and not users:
                try: parse_stringtables(d[i:i + n], users)
                except Exception: pass
            i += n
        else: raise ValueError("bad cmd %d at %d" % (cmd, i))
    if i > len(d): truncated = True
    hdr["truncated"] = truncated; hdr["last_tick"] = last_tick
    # userid -> name: userinfo table, then player_connect/player_info events
    names = {uid: nm for nm, uid in users}
    for e in events:
        if e["event"] in ("player_connect", "player_info") and e.get("userid") is not None and e.get("name"):
            names.setdefault(e["userid"], e["name"])
    out, warm = [], False
    for e in events:
        n = e["event"]
        if n in ("round_announce_warmup", "begin_new_match"): continue
        if n in ("player_connect", "player_info", "round_officially_ended"): continue
        if n == "round_start": rnd += 1
        e["round"] = rnd
        for r in ("attacker", "userid", "assister"):
            if r in e and e[r]:
                e[r + "_name"] = names.get(e[r], "uid%s" % e[r])
        out.append(e)
    hdr["name_source"] = "userinfo/events" if names else "userid-fallback"
    return {"header": hdr, "events": out}


if __name__ == "__main__":
    r = parse(sys.argv[1])
    s = json.dumps(r, indent=1)
    if len(sys.argv) > 2: open(sys.argv[2], "w").write(s)
    else: print(s)
