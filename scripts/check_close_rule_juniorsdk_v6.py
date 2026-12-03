#!/usr/bin/env python3
"""Offline close-rule self-check (v6) for JuniorAGI_SDK. Stdlib only.
Rate 0.05; close = sha256(prev || pack || text)[:16]. Binds 127.0.0.1 only (no server here).
Flags: mint, socket, layer_one, fetch, ue5_launch all False. Ports touched: none (n/a)."""
import hashlib, random, sys
RATE = 0.05
FLAGS = {"mint": False, "socket": False, "layer_one": False, "fetch": False, "ue5_launch": False}
HOST = "127.0.0.1"

def close(prev: bytes, pack: bytes, text: bytes) -> str:
    return hashlib.sha256(prev + pack + text).hexdigest()[:16]

def close_alt(prev: bytes, pack: bytes, text: bytes) -> str:
    h = hashlib.sha256(); h.update(prev); h.update(pack); h.update(text)
    return h.digest().hex()[:16]

def trit_pack(vals):
    out = bytearray()
    for i in range(0, len(vals), 5):
        g = vals[i:i+5]; n = 0
        for t in reversed(g): n = n * 3 + (t + 1)
        out.append(n)
    return bytes(out)

def selftest(n=500, seed=6):
    rng = random.Random(seed); prev = b"\x00" * 8
    for _ in range(n):
        vals = [rng.choice((-1, 0, 1)) for _ in range(rng.randint(1, 40))]
        pack = trit_pack(vals); text = bytes(rng.randrange(256) for _ in range(rng.randint(0, 32)))
        a, b = close(prev, pack, text), close_alt(prev, pack, text)
        assert a == b and len(a) == 16, "close rule mismatch"
        assert close(prev, pack, text + b"x") != a
        prev = bytes.fromhex(a)
    assert RATE == 0.05 and HOST == "127.0.0.1" and not any(FLAGS.values())
    return n

if __name__ == "__main__":
    print("OK close-rule engines agree over", selftest(), "cases; rate", RATE)
    sys.exit(0)
