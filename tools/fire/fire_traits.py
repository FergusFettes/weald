"""Fire traits by leaf type: SPITFIRE's scorch-height factor F and bark thickness = bark_slope dbh + bark_0 (cm),
Thonicke et al. 2010 (Biogeosciences 7:1991-2011) Table 1, boreal needleleaved evergreen (BNE) and temperate
broadleaved summergreen (TBS) rows, read at source (#110). F is after Hely et al. 2003 (BNE) / Dickinson &
Johnson 2001 (TBS) there; bark is after Reinhardt, Keane & Brown 1997 (FOFEM) there. Every kind borrows its
row: no per-kind scorch factor or bark measurement is in weald. Run once to add them to british15.yaml and
riparian.yaml; the other builders import fire_traits.

uv run python tools/fire/fire_traits.py
"""

from pathlib import Path

TH = "Thonicke et al. 2010 (Biogeosciences 7:1991-2011) Table 1"
PFT = {"needle": (0.11, 0.0292, 0.2632), "broad": (0.094, 0.0347, 0.1086)}
ROW = {"needle": ("boreal needleleaved evergreen (BNE)", "F after Hely et al. 2003 there"),
       "broad": ("temperate broadleaved summergreen (TBS)", "F after Dickinson & Johnson 2001 there")}
UNITS = {"fire_f": "m (kW/m)^-0.667", "bark_slope": "cm/cm", "bark_0": "cm"}
NEEDLE = {"pine", "juniper", "yew"}
NEEDLE_GENERA = {"Abies", "Larix", "Picea", "Pinus", "Taxus", "Juniperus"}


def fire_traits(needle: bool):
    kind = "needle" if needle else "broad"
    row, f_ref = ROW[kind]
    src = {"fire_f": f"borrowed: {TH}, {row} row, {f_ref}; read at source; no per-kind scorch factor",
           "bark_slope": f"borrowed: {TH}, {row.split('(')[1].rstrip(')')} row, bark after Reinhardt, Keane & Brown 1997 (FOFEM) there; read at source; not measured for this kind",
           "bark_0": f"borrowed: {TH}, {row.split('(')[1].rstrip(')')} row, bark after Reinhardt, Keane & Brown 1997 (FOFEM) there; read at source; not measured for this kind"}
    return {k: (v, src[k], "prior") for k, v in zip(UNITS, PFT[kind])}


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
