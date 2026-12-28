"""Fetch the two pinewood surveys and keep only the 18 open woods. The archives stay in memory and each table is checked
against MANIFEST.txt, so no row of the nine set-aside woods is ever printed or written (seal.py's rule and its allowlist).

uv run python tools/pinewoods/fetch_open.py <folder for the open tables, outside the repository>"""

import csv
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
CLOSED = {int(x) for x in (HERE / "setaside.txt").read_text().splitlines()[0].split(":")[1].split(",")}
OPEN = {int(x) for x in (HERE / "setaside.txt").read_text().splitlines()[1].split(":")[1].split(",")}
KEYS = ("Site_no", "SITE_NO", "SITE_NO_SP", "SITEID", "Site_No", "site")  # seal.py's
SETS = ("56a48373-771c-4d4a-8b5a-45ef496c6e55", "5e268e86-4a4f-4112-bf2d-c3b0179c915c")


def main(out):
    assert not OPEN & CLOSED and OPEN | CLOSED == set(range(1, 28)) and len(CLOSED) == 9
    out.mkdir(parents=True, exist_ok=True)
    known = {ln.split()[0] for ln in (HERE / "MANIFEST.txt").read_text().splitlines() if ln.endswith(".csv")}
    for s in SETS:
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(f"https://data-package.ceh.ac.uk/data/{s}.zip", timeout=120).read()))
        for name in sorted(n for n in z.namelist() if n.endswith(".csv")):
            raw = z.read(name)
            assert hashlib.sha256(raw).hexdigest() in known, f"{name} is not the table of MANIFEST.txt"
            rd = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
            head = next(rd)
            k = [i for i, h in enumerate(head) if h in KEYS]
            assert len(k) == 1, name
            rows, dropped = [], 0
            for i, r in enumerate(rd):
                v = float(r[k[0]])
                if v not in OPEN:
                    assert v in CLOSED, f"{name}: row {i} has no known wood"  # the row itself is not shown
                    dropped += 1
                else:
                    rows.append(r)
            with open(out / Path(name).name, "w", newline="") as f:
                csv.writer(f).writerows([head, *rows])
            print(Path(name).name, "kept", len(rows), "dropped", dropped)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
