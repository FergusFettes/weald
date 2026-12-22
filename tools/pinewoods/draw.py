"""Keyed set-aside draw for the pinewoods test, fixed before any between-survey data is read.
Set aside the 9 woods whose sha256(KEY + ':' + wood id) is lowest. Usage: python -I draw.py ids.txt (SITEIDs of Scots_Pine_1971_Sites.csv, one per line); output in setaside.txt."""
import hashlib, sys
KEY = "weald-pinewoods-setaside-2026-12-22"
N = 9
ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
assert len(ids) == len(set(ids)), "duplicate ids"
h = sorted(ids, key=lambda w: hashlib.sha256(f"{KEY}:{w}".encode()).hexdigest())
print("set aside:", ", ".join(sorted(h[:N])))
print("modelled:", ", ".join(sorted(h[N:])))
