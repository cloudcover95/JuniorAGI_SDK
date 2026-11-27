#!/usr/bin/env python3
"""Offline close-rule self-check for JuniorAGI_SDK (stdlib only, no network).

Close rule: sha256(prev || pack || text)[:16]. Trit rate: 0.05.
Two independent engines (one-shot vs incremental) must agree.
Flags: mint, socket, layer_one, fetch, ue5_launch all false. Host 127.0.0.1.
"""
import hashlib
import random
import sys

RATE = 0.05
FLAGS = {"mint": False, "socket": False, "layer_one": False, "fetch": False, "ue5_launch": False}
HOST = "127.0.0.1"


def close_oneshot(prev: bytes, pack: bytes, text: bytes) -> str:
    return hashlib.sha256(prev + pack + text).hexdigest()[:16]


def close_incremental(prev: bytes, pack: bytes, text: bytes) -> str:
    h = hashlib.sha256()
    for part in (prev, pack, text):
        for i in range(0, len(part), 7):
            h.update(part[i:i + 7])
    return h.hexdigest()[:16]


def selftest(n: int = 500) -> int:
    rng = random.Random(5)
    for _ in range(n):
        p, k, t = (bytes(rng.randrange(256) for _ in range(rng.randrange(0, 40))) for _ in range(3))
        if close_oneshot(p, k, t) != close_incremental(p, k, t):
            print("FAIL: engines disagree"); return 1
    if any(FLAGS.values()) or HOST != "127.0.0.1" or RATE != 0.05:
        print("FAIL: guard config"); return 1
    print("OK: %d cases, rate=%s, host=%s, flags all false" % (n, RATE, HOST))
    return 0


if __name__ == "__main__":
    sys.exit(selftest())
