#!/usr/bin/env python3
"""Offline check: trit rate 0.05 and close rule sha256(prev || pack || text)[:16].

Stdlib only. No network, no sockets, no model pull. Flags stay false.
Ports touched: none (JuniorAGI_SDK local check).
"""
import hashlib
import random
import sys

RATE = 0.05
FLAGS = {"mint": False, "socket": False, "layer_one": False, "fetch": False, "ue5_launch": False}
HOST = "127.0.0.1"


def close(prev: bytes, pack: bytes, text: bytes) -> str:
    return hashlib.sha256(prev + pack + text).hexdigest()[:16]


def close_alt(prev: bytes, pack: bytes, text: bytes) -> str:
    h = hashlib.sha256()
    for part in (prev, pack, text):
        h.update(part)
    return h.hexdigest()[:16]


def trit_pack(vals, rate=RATE):
    """Ternary quantize to {-1,0,1} with threshold = rate * max|v|; pack to bytes (0,1,2)."""
    m = max((abs(v) for v in vals), default=0.0)
    t = rate * m
    trits = [0 if abs(v) <= t else (1 if v > 0 else -1) for v in vals]
    return bytes((x + 1) for x in trits), trits


def selfcheck(n=300, seed=7):
    rng = random.Random(seed)
    prev = b"\x00" * 16
    for i in range(n):
        vals = [rng.uniform(-1, 1) for _ in range(rng.randint(1, 64))]
        pack, trits = trit_pack(vals)
        assert all(x in (-1, 0, 1) for x in trits)
        assert len(pack) == len(vals)
        text = ("case-%d" % i).encode()
        a, b = close(prev, pack, text), close_alt(prev, pack, text)
        assert a == b and len(a) == 16
        prev = a.encode()
    assert RATE == 0.05 and not any(FLAGS.values()) and HOST == "127.0.0.1"
    return prev.decode()


if __name__ == "__main__":
    tip = selfcheck()
    print("OK rate=%s chain_tip=%s" % (RATE, tip))
    sys.exit(0)
