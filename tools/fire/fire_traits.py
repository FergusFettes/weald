"""Fire traits by leaf type: SPITFIRE's scorch-height factor F and bark thickness = bark_slope dbh + bark_0 (cm),
Thonicke et al. 2010 Table 1 (boreal needleleaf, temperate broadleaf) as palimpsest's models/burnt.py gives them; the
paper itself not read here, so every value is prior until a per-species bark source replaces it. Run once to add them
to british15.yaml and riparian.yaml; the other builders import fire_traits.

uv run python tools/fire/fire_traits.py
"""

from pathlib import Path

SRC = "Thonicke et al. 2010 Table 1 via palimpsest models/burnt.py; not read by weald"
PFT = {"needle": (0.11, 0.0292, 0.2632), "broad": (0.094, 0.0347, 0.1086)}
UNITS = {"fire_f": "m (kW/m)^-0.667", "bark_slope": "cm/cm", "bark_0": "cm"}
NEEDLE = {"pine", "juniper", "yew"}
NEEDLE_GENERA = {"Abies", "Larix", "Picea", "Pinus", "Taxus", "Juniperus"}


def fire_traits(needle: bool):
    kind = "needle" if needle else "broad"
    return {k: (v, f"prior: {kind} PFT value; {SRC}", "prior") for k, v in zip(UNITS, PFT[kind])}


def main():
    data = Path(__file__).resolve().parents[2] / "src/weald/taxa/data"
    p = data / "british15.yaml"
    out, cur = [], None
    names = ("birch pine hazel oak elm alder lime ash beech willow juniper aspen yew holly rowan").split()

    def block(name):
        return [s for k, (v, src, m) in fire_traits(name in NEEDLE).items()
                for s in (f"      {k}:", f"        value: {v}", f"        unit: '{UNITS[k]}'", f"        src: '{src}'",
                          f"        method: {m}")]
    for ln in p.read_text().split("\n"):
        if ln.startswith("  ") and not ln.startswith("   ") and ln.rstrip().endswith(":") and ln.strip()[:-1] in names:
            if cur:
                out.extend(block(cur))
            cur = ln.strip()[:-1]
        out.append(ln)
    while out and out[-1] == "":
        out.pop()
    out.extend(block(cur))
    p.write_text("\n".join(out) + "\n")
    r = data / "riparian.yaml"
    add = "".join(f"      {k}: {{value: {v}, unit: '{UNITS[k]}', src: '{src}', method: {m}}}\n"
                  for k, (v, src, m) in fire_traits(False).items())
    r.write_text(r.read_text().rstrip("\n") + "\n" + add)


if __name__ == "__main__":
    main()
