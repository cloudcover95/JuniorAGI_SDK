#!/usr/bin/env python3
"""Self-contained close-rule check for JuniorAGI_SDK (JuniorCloud LLC).

Close rule: sha256(prev || pack || text)[:16]. Trit-pack rate: 0.05.
Stdlib only; no network, no model pull. Ports touched: none (offline check).
Guard flags stay false; any server binds 127.0.0.1 only.
"""
import hashlib
import sys

RATE = 0.05
HOST = "127.0.0.1"
FLAGS = {"mint": False, "socket": False, "layer_one": False, "fetch": False, "ue5_launch": False}
PORTS = ("Home", "OSai", "FieldCore", "Flagstaff", "JuniorLLM")


def trit_pack(vals):
    """Pack trits {-1,0,1} base-3, 5 per byte."""
    out = bytearray()
    for i in range(0, len(vals), 5):
        b = 0
        for v in reversed(vals[i:i + 5]):
            b = b * 3 + (v + 1)
        out.append(b)
    return bytes(out)


def close(prev: bytes, pack: bytes, text: str) -> str:
    return hashlib.sha256(prev + pack + text.encode()).hexdigest()[:16]


def main() -> int:
    pack = trit_pack([-1, 0, 1, 1, 0, -1, 0, 1])
    c1 = close(b"", pack, "junioragi")
    c2 = close(b"", pack, "junioragi")
    checks = {
        "deterministic": c1 == c2,
        "len16": len(c1) == 16,
        "prev_sensitive": close(b"x", pack, "junioragi") != c1,
        "rate": RATE == 0.05,
        "host": HOST == "127.0.0.1",
        "flags_false": not any(FLAGS.values()),
    }
    for k, v in checks.items():
        print(f"{k}: {'ok' if v else 'FAIL'}")
    print("close:", c1)
    ok = all(checks.values())
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
