"""Building. See esc_rannoch.yaml for the terrain archive and paired revisions."""
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from picture import (
    CROP,
    REP,
    SITES,
    Ground,
    SyntheticGround,
    boxes,
    make,
    rates,
    read,
    recipe,
    taxa,
)

# OS Terrain 50 NN55 and NN54, north first. From the south shore onto the ridge.
with ZipFile(sys.argv[1]) as archive:
    with ZipFile(BytesIO(archive.read("data/nn/nn55_OST50GRID_20260529.zip"))) as tile:
        dem = np.loadtxt(tile.open("NN55.asc"), skiprows=5)
    with ZipFile(BytesIO(archive.read("data/nn/nn54_OST50GRID_20260529.zip"))) as tile:
        south = np.loadtxt(tile.open("NN54.asc"), skiprows=5)
# Half-km means, 253000–253500 E, 748500–757000 N.
z = np.vstack((dem[60:], south[:30]))[:, 60:70].reshape(17, 10, 10).mean((1, 2))
base, wind, _ = SITES["rannoch"]
sites = [base | {"t_mean": base["t_mean"] - 0.006 * (h - 200)} for h in z]
# Prior sensitivity gradient through picture's open hill score at 400 m.
dams = 16 + (z - 400) / 100
if "--windier" in sys.argv:
    if "--limits" in sys.argv:
        raise SystemExit("--limits already checks wind shifts from the original gradient")
    dams += 2 * rates.ESC_HALF[1]  # One column of Bulletin 124 Fig. 11.
print("height, assumed DAMS", np.column_stack((z, dams)).round(2), flush=True)
lib = taxa()
kinds = lib.names
crop = rates.counted_crop(kinds, lib.arrays(("seed_m2",))["seed_m2"])
CROP.update(zip(kinds, crop))
print(kinds, crop, flush=True)
for seed in (1, 2, 3):
    ground = Ground(SyntheticGround.sites(sites, patches=1, cell_m=500.0), kinds,
                    wind | {"dams": dams[:, None]}, seed, keep=[1])
    cfg, name = boxes(young_end="low", seedling_end="hill", bog="none", drought_slopes=ground.pet_form,
                      edges="wrapped", light_even=True, seed_rain=0.0, observe="stand", changes={"slots": 3072, "leaf_stem": "off"} | rates.old_oak("low", kinds))  # oak and birch's leaf as the stored runs had it
    print(name, flush=True)
    run = make(recipe(REP), ground, lib=lib, chunk=1, **cfg)
    if "--limits" in sys.argv:
        from esc_limits import report

        report(ground, run.model.params0, cfg["esc_floor"], globals().get("omitted", ()))
        break
    state, peak = run.init_state(0), 0
    for year in range(100):
        state, raw, area = run.run(range(year, year + 1), state=state, seed=seed)
        peak = max(peak, (np.asarray(state["n"]) > 0).sum(-1).max())
    look = read(run, state, raw, area, 100)
    tall = ((look["h"] >= 5) & (look["stems"] > 0)).reshape(len(z), -1).any(1)
    ba = look["ba"].sum((0, 1, 2))
    assert np.isfinite(ba).all() and ba.sum() > 0
    assert peak < cfg["slots"], peak
    print(seed, "peak slots", peak, "tall", z[tall].round(1).tolist(), "total", ba.sum() / len(z),
          "shares", (100 * ba / ba.sum()).round(4).tolist(), flush=True)
