#!/usr/bin/env python3
"""g.py [-w secs] 'cmd' ... : run console commands in the game and print what the console said.
The game execs cfg/cs2a_poll.cfg every 15 frames (alias loop from cs2a_boot.cfg); output is read from -condebug's console.log."""
import os, sys, time
G = os.path.expanduser("~/Library/Application Support/Steam/steamapps/common/Counter-Strike Global Offensive/csgo")
POLL = os.path.join(G, "cfg", "cs2a_poll.cfg"); LOG = os.path.join(G, "console.log")
def _put(text):
    tmp = POLL + ".tmp"
    with open(tmp, "w") as f: f.write(text)
    os.replace(tmp, POLL)
def send(cmds, wait=0.3, timeout=30):
    """Returns console text from send until `wait` seconds after the commands ran. Raises TimeoutError if the game never ran them."""
    mark = "CS2A_DONE_%d" % (time.time() * 1000)
    off = os.path.getsize(LOG) if os.path.exists(LOG) else 0
    _put("\n".join(cmds) + "\necho %s\n" % mark)
    t0 = time.time()
    try:
        while True:
            with open(LOG, "rb") as f:
                f.seek(off); txt = f.read().decode("utf-8", "replace")
            if mark in txt: break
            if time.time() - t0 > timeout: raise TimeoutError("game did not run: %r" % cmds)
            time.sleep(0.01)
    finally:
        _put("")  # clear at once so the next poll does not run the commands twice
    time.sleep(wait)
    with open(LOG, "rb") as f:
        f.seek(off); return f.read().decode("utf-8", "replace").replace(mark, "").rstrip() + "\n"
if __name__ == "__main__":
    a = sys.argv[1:]; w = 0.3
    if a and a[0] == "-w": w = float(a[1]); a = a[2:]
    sys.stdout.write(send(a, w))
