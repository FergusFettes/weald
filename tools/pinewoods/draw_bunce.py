"""Keyed set-aside draw for a weald test on the Bunce 1971 British woodland survey, fixed before any data is fetched.
Set aside the third of sites (rounded up) whose sha256(KEY + ':' + site id) is lowest, ids as written in the 1971 site table.
Usage: python -I draw_bunce.py ids.txt (one id per line)."""
import hashlib, math, sys
KEY = "weald-bunce-woodland-setaside-2026-12-22"
ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
assert len(ids) == len(set(ids)), "duplicate ids"
n = math.ceil(len(ids) / 3)
h = sorted(ids, key=lambda w: hashlib.sha256(f"{KEY}:{w}".encode()).hexdigest())
print("set aside:", ", ".join(sorted(h[:n], key=lambda x: (len(x), x))))
print("open:", ", ".join(sorted(h[n:], key=lambda x: (len(x), x))))
