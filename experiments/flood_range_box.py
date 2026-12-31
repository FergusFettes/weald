"""Building #11. A whole box of sun_boxes.py with every kind's flood limit times a number, at wold's own flood days (flood_range.yaml).

WOLD_RAW_PATH set; uv run --with-editable WOLD python experiments/flood_range_box.py run TIMES STORE LINES OUT.jsonl SITE sun low SEED --bog-water on [--years N]
uv run python experiments/flood_range_box.py read OUT.jsonl ..."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))


def run():
    import sun_boxes
    import wold

    from weald.bench import common

    times, plain = float(sys.argv.pop(2)), common.make

    def make(*a, **k):
        r = plain(*a, **k)
        r.params = r.params | {"flood_lim": r.params["flood_lim"] * times}
        return r

    common.make = make
    print(wold.__file__, "flood limits times", times)
    sun_boxes.main()


def read(files):
    """Each OUT is named SITE-TIMES-SEED.jsonl."""
    got = {tuple(Path(f).stem.split("-")): json.loads(open(f).readlines()[-1])["at"]["200"] for f in files}
    for (site, times, seed), z in sorted(got.items()):
        if times == "1":
            continue
        base = got[site, "1", seed]
        print(site, "times", times, "seed", seed, "same digits:", z == base)
        for zone in ("riverbank", "floodplain"):
            a, b = (np.array(list(v[zone]["trunk"].values())) for v in (base, z))
            names = list(base[zone]["trunk"])
            sa, sb = 100 * a / a.sum(), 100 * b / b.sum()
            print(f"  {zone}, {z[zone]['ha']:.0f} ha: apart {np.abs(sa - sb).sum() / 2:.1f}; trunk {a.sum():.1f} to {b.sum():.1f}; " + ", ".join(f"{names[i]} {sa[i]:.1f} to {sb[i]:.1f}" for i in np.argsort(-sa) if max(sa[i], sb[i]) >= 0.5))


if __name__ == "__main__":
    run() if sys.argv[1] == "run" else read(sys.argv[2:])
