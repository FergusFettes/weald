"""Write open-only copies of every survey table: rows kept only if their wood id is on the 18-wood allowlist."""
import csv, glob, os
OPEN = {1, 2, 3, 5, 7, 8, 9, 10, 14, 16, 17, 18, 20, 22, 24, 25, 26, 27}
CLOSED = {4, 6, 11, 12, 13, 15, 19, 21, 23}
assert not OPEN & CLOSED and len(OPEN | CLOSED) == 27
R = os.path.join(os.environ["PINEWOODS_DIR"], "raw")
OUT = os.path.join(os.environ["PINEWOODS_DIR"], "open")
KEYS = ("Site_no", "SITE_NO", "SITE_NO_SP", "SITEID", "Site_No", "site")
for f in sorted(glob.glob(f"{R}/*/data/*_unzipped/data/*.csv")):
    with open(f, newline="", encoding="utf-8-sig") as fh, open(os.path.join(OUT, os.path.basename(f)), "w", newline="") as out:
        rd = csv.reader(fh); head = next(rd)
        k = [i for i, h in enumerate(head) if h in KEYS]
        assert len(k) == 1, (f, head)
        w = csv.writer(out); w.writerow(head); kept = dropped = 0
        for row in rd:
            v = row[k[0]].strip()
            f_ = float(v); assert f_ == int(f_), (f, v)
            sid = int(f_)
            if sid in OPEN:
                w.writerow(row); kept += 1
            else:
                assert sid in CLOSED, (f, sid); dropped += 1
    print(os.path.basename(f), "kept", kept, "dropped", dropped)
