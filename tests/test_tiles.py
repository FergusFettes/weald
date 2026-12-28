"""TileGround reads a wold-tiles/2 store: boxes across block edges, wetness versions, tile vs mosaic."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")
from weald.bench.common import runner  # noqa: E402
from weald.ground.contract import Ownership, check_ground  # noqa: E402
from weald.ground.tiles import TileGround  # noqa: E402

CLASSES = [dict(name="water", wetness=1.0, treeless=True, flood_days=365.0, soil_depth=None, scour=0.0),
           dict(name="floodplain", wetness=0.4, treeless=False, flood_days=10.0, soil_depth=1.5, scour=0.002),
           dict(name="slope", wetness=0.05, treeless=False, flood_days=0.0, soil_depth=None, scour=0.0)]
REAL = Path(os.environ.get("WOLD_GB", "WOLD_GB-is-not-set"))


def store(tmp: Path, ny=6, nx=8, block=4):
    """A 1 km store whose value fields encode the cell, so a misplaced block shows."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float32)
    frac = rng.dirichlet([1, 2, 3], (ny, nx)).astype(np.float32)
    frac[0, 0] = [1, 0, 0]
    tas = 3 + 0.1 * xx[..., None] + 6 * np.sin(np.arange(12) / 12 * 2 * np.pi - 2)[None, None]
    f = {"elevation": 10 * yy + xx, "land_fraction": np.where((yy == 0) & (xx == 0), 0.0, 1.0),
         "soil_depth": np.full((ny, nx), 1.0), "base_status": np.full((ny, nx), 0.5),
         "tas": tas, "pr": np.full((ny, nx, 12), 60.0), "pet": np.clip(tas * 10, 0, None),
         "site_fraction[class]": frac, "soil_depth[class]": np.full((ny, nx, 3), 1.0),
         "base_status[class]": np.full((ny, nx, 3), 0.5), "wetness[class]": rng.uniform(0, 1, (ny, nx, 3)),
         "wetness_rescaled[class]": rng.uniform(0, 0.2, (ny, nx, 3))}
    groups = {"static": ["elevation", "land_fraction", "soil_depth", "base_status"], "climate": ["tas", "pr", "pet"],
              "habitat": ["site_fraction[class]", "soil_depth[class]", "base_status[class]", "wetness[class]",
                          "wetness_rescaled[class]"]}
    root = tmp / "open"
    blocks, gb = [], {}
    for g, names in groups.items():
        bands = [(n, None) if f[n].ndim == 2 else (n, i) for n in names for i in (range(f[n].shape[-1]) if f[n].ndim == 3 else [None])]
        gb[g] = [{"field": n, "index": i} for n, i in bands]
        cube = np.stack([f[n] if i is None else f[n][..., i] for n, i in bands]).astype(np.float32)
        (root / g).mkdir(parents=True, exist_ok=True)
        for r in range(0, ny, block):
            for c in range(0, nx, block):
                path = f"{g}/{r // block:04d}_{c // block:04d}.tif"
                a = cube[:, r:r + block, c:c + block]
                tifffile.imwrite(root / path, a, compression="zlib", photometric="minisblack", planarconfig="separate")
                blocks.append({"group": g, "path": path, "row": r // block, "col": c // block,
                               "bounds": [c * 1000.0, (ny - r - a.shape[1]) * 1000.0, (c + a.shape[2]) * 1000.0, (ny - r) * 1000.0]})
    fields = {n: {"status": "present", **({"confidence": "prior"} if "[class]" in n else {})} for n in f}
    m = {"format": "wold-tiles/2", "res": 1000.0, "bounds": [0, 0, nx * 1000.0, ny * 1000.0], "shape": [ny, nx],
         "lattice": {"y0": 5, "x0": 7, "NY": 100, "NX": 100}, "fields": fields, "groups": gb, "classes": CLASSES,
         "blocks": blocks}
    (root / "manifest.json").write_text(json.dumps(m))
    return tmp, f


def test_box_across_block_edges(tmp_path):
    root, f = store(tmp_path)
    g = TileGround(root, (2000, 1000, 7000, 5000), wetness="cell")
    assert g.grid.shape == (4, 5) and (g.grid.y0, g.grid.x0) == (5 + 1, 7 + 2)
    assert {"water_depth", "gleyed"} <= g.used["stand_ins"].keys()
    assert np.array_equal(g.f["elevation"], f["elevation"][1:5, 2:7])
    assert np.allclose(g.per["wetness"][..., 1:], f["wetness[class]"][1:5, 2:7, 1:])


@pytest.mark.parametrize("wetness", ["class", "cell", "rescaled"])
@pytest.mark.parametrize("habitats", ["mosaic", "tile"])
def test_modes_run(tmp_path, wetness, habitats):
    root, _ = store(tmp_path)
    g = TileGround(root, (0, 0, 8000, 6000), wetness=wetness, habitats=habitats)
    check_ground(g, Ownership(), range(0, 2))
    assert np.allclose(g.frac.sum(-1), 1) and g.frac[0, 0, 0] == 1
    st, raw, _ = runner("bins", g, seed_rain=1.0).run(range(20))
    assert np.isfinite(raw).all() and raw[..., 0].sum() > 0


def test_tile_keeps_land_area_and_means(tmp_path):
    root, f = store(tmp_path)
    m, t = (TileGround(root, (0, 0, 8000, 6000), wetness="cell", habitats=h) for h in ("mosaic", "tile"))
    assert np.allclose(t.frac[..., 1], m.frac[..., 1:].sum(-1))
    w = m.frac[..., 1:] / np.maximum(m.frac[..., 1:].sum(-1, keepdims=True), 1e-12)
    assert np.allclose(t.per["wetness"][..., 1], (w * m.per["wetness"][..., 1:]).sum(-1))


def test_missing_field_needs_a_fallback(tmp_path):
    root, _ = store(tmp_path)
    mf = root / "open/manifest.json"
    m = json.loads(mf.read_text())
    m["fields"]["base_status"]["status"] = "missing"
    mf.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="fallback"):
        TileGround(root, (0, 0, 8000, 6000))
    g = TileGround(root, (0, 0, 8000, 6000), fallbacks={"base_status": 0.5})
    assert g.used["fallbacks"] == {"base_status": 0.5}


def test_a_missing_class_field_falls_back_for_every_class(tmp_path):
    root, _ = store(tmp_path)
    mf = root / "open/manifest.json"
    m = json.loads(mf.read_text())
    m["groups"]["habitat"] = [{**b, "field": "unread"} if b["field"] == "base_status[class]" else b for b in m["groups"]["habitat"]]
    del m["fields"]["base_status[class]"]
    mf.write_text(json.dumps(m))
    g = TileGround(root, (0, 0, 8000, 6000), fallbacks={"base_status[class]": 0.5})
    assert g.per["base_status"].shape == g.frac.shape
    st, raw, _ = runner("bins", g, seed_rain=1.0).run(range(2))
    assert np.isfinite(raw).all()


@pytest.mark.skipif(not (REAL / "open/manifest.json").exists(), reason="no national wold store")
def test_real_store_box():
    g = TileGround(REAL, (480000, 418000, 490000, 428000), wetness="cell")
    check_ground(g, Ownership(), range(0, 2))
    assert all(np.isfinite(v).all() for v in g.forcing(range(1)).values())
