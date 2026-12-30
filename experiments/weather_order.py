"""Building #30. uv run python experiments/weather_order.py pilot | grow | tell weather.csv"""

import os
import sys
from pathlib import Path
from time import perf_counter

import jax.numpy as jnp
import numpy as np
import pandas as pd

from weald.bench.common import boxes_runner
from weald.core.model import RAW
from weald.ground.contract import DEFAULT_CLASSES, Grid
from weald.ground.synthetic import SyntheticGround, monthly_tas
from weald.processes import rates, water
from weald.run.boxes import HASH
from weald.taxa.library import load

SITES = ("mesic", "dry", "cold")
ARMS = ("ordered", "years", "months", "mean")
SEEDS = range(1, 7)


def weather(seed, years):
    """Year x treatment x month x (temperature anomaly, rainfall multiplier)."""
    rng = np.random.default_rng([30, seed])
    # Prior: five-year regimes plus independent year and month departures.
    z = sum(
        rng.normal(size=(years // span, months, 2)).repeat(span, axis=0)
        for span, months in [(5, 1), (1, 1), (1, 12)]
    )
    z[..., 0] -= z[..., 0].mean(0)
    rain = np.exp(0.2 * z[..., 1])
    z[..., 1] = rain / rain.mean(0)
    months = np.stack([rng.permutation(col) for col in z.transpose(1, 0, 2)], axis=1)
    return np.stack(
        [z, rng.permutation(z), months, np.broadcast_to(z.mean(0), z.shape)], axis=1
    )


class Ground(SyntheticGround):
    def _climate(self, year):
        t = monthly_tas(self.t_mean, self.t_amp)
        rain = self.precip[..., None] / 12
        if year >= 0:
            dt, scale = self.draws[year, self.arm].transpose(2, 0, 1)
            t += dt[:, None]
            rain = rain * scale[:, None]
        return (
            t,
            np.broadcast_to(rain, t.shape),
            water.thornthwaite(t, np.full(self.grid.shape, self.lat)),
        )

    def forcing(self, years):
        f = super().forcing(years)
        one = np.ones_like(f["gdd5"])
        return f | dict(
            gyc_share=one, dams=one * 12, seed_in=one[..., None] * self.arrivals
        )


def watch_growth(model):
    """Use the diagnostic 'could' column for survivor BA gain before slot reuse."""
    phase = model.phase_a

    def measured(state, f, p, *args, **kw):
        after, seeds, floor, drv, deaths, area = phase(state, f, p, *args, **kw)

        def ba(st):
            h, _, pe, _ = model._elements(st, p)
            return rates.basal_area(h, pe)

        gain = model._per_taxon(after, after["n"] * (ba(after) - ba(state)))
        return after, seeds, floor, drv, deaths | {"could": gain}, area

    model.phase_a = measured


def grow(pilot):
    start = perf_counter()
    patches, years = (1, 50) if pilot else (8, 500)
    lib = load("british15")
    site, incoming, arm = np.indices((3, 2, 4)).reshape(3, -1)
    moist = next(c for c in DEFAULT_CLASSES if c.name == "moist")
    g = Ground(
        Grid(len(site), patches, 30.0),
        classes=(moist,),
        t_mean=np.array([9.0, 11.0, 5.5])[site, None],
        precip=np.array([850.0, 500.0, 900.0])[site, None],
        soil_depth=1.0,
        t_amp=6.0,
    )
    g.arm = arm
    g.arrivals = np.broadcast_to(
        incoming[:, None, None] * rates.SEED_HALF, (*g.grid.shape, len(lib.names))
    )
    g.draws = weather(1, years)
    # Only storm_spread changed since 25ba8cbe. We set it to zero below.
    assert HASH == "e27d3e5a"
    r = boxes_runner(
        g,
        lib,
        young_end="high",
        seedling_end="lowland",
        bog="none",
        drought_slopes=g.pet_form,
        climate="yearly",
        seed_rain=0.0,
        chunk=50,
        light_even=True,
        compact=False,
        changes=dict(slots=3072, dispersal="none", disturbance="none", storm_spread=0.0),
    )
    r.gcell = jnp.broadcast_to(r.gcell[:1], r.gcell.shape)
    watch_growth(r.model)
    frames = []
    for seed in SEEDS[:1] if pilot else SEEDS:
        g.draws = weather(seed, years)
        st = r.init_state()
        for name in lib.names:
            count = 1 if name in ("oak", "beech", "pine", "lime", "birch") else 10
            st, added = r.plant(st, name, count, height=5.0, dbh=6.0, seed=seed)
            assert (added.sum(-1) == count).all()
        continuous = True
        for year in range(0, years, 50):
            st, raw, area = r.run(range(year, year + 50), seed=seed, state=st)
            assert np.isfinite(raw).all() and np.allclose(area, 900)
            stems, ba, rec, gain = [
                raw[..., 0, :, RAW.index(k)]
                for k in ("stems", "ba", "recruits", "could")
            ]
            continuous = continuous & (stems > 0).all(0)
            peak = stems.sum(-1).max()
            assert peak < r.cfg.slots
            print(
                seed,
                year + 50,
                round(perf_counter() - start, 2),
                peak,
                gain.sum(),
                flush=True,
            )
            if pilot:
                print(gain.sum((0, 2, 3)), rec.sum((0, 2, 3)))
            for i in range(len(site)):
                frames.append(
                    pd.DataFrame(
                        dict(
                            seed=seed,
                            year=year + 50,
                            site=SITES[site[i]],
                            incoming=incoming[i],
                            arm=ARMS[arm[i]],
                            species=lib.names,
                            stems=stems[-1, i].mean(0) / 0.09,
                            ba=ba[-1, i].mean(0) / 0.09,
                            continuous=continuous[i].mean(0),
                            occupied=(stems[-1, i] > 0).mean(0),
                            recruits=rec[:, i].mean((0, 1)) / 0.09,
                            growth=gain[:, i].mean((0, 1)) / 0.09,
                        )
                    )
                )
    if not pilot:
        pd.concat(frames).to_csv(
            Path(os.getenv("SWARM_JOB_SUMMARY", ".")) / "weather.csv", index=False
        )


def scores(data):
    keys = ["site", "incoming", "seed", "arm"]
    rates_by_kind = data.groupby([*keys, "species"])[["growth", "recruits"]].mean()
    end = (
        data[data.year == 500]
        .set_index([*keys, "species"])[["stems", "ba", "continuous", "occupied"]]
        .join(rates_by_kind)
    )
    total = end.groupby(level=keys).sum()
    share = end.ba / end.groupby(level=keys).ba.transform("sum")
    end["share"] = share.fillna(0)
    total["shannon"] = (
        -(share * np.log(share.where(share > 0))).groupby(level=keys).sum()
    )
    total["effective"] = np.exp(total.shannon).where(total.ba > 0, 0)
    species = end.index.get_level_values("species")
    total["late"] = (
        100
        * end.share.where(species.isin(["beech", "lime", "yew"]), 0)
        .groupby(level=keys)
        .sum()
    )
    rare = end[species.isin(["oak", "beech", "pine", "lime", "birch"])]
    total["rare"] = rare.occupied.groupby(level=keys).sum()
    total["unbroken"] = rare.continuous.groupby(level=keys).sum()
    return total, end


def tell(path):
    total, end = scores(pd.read_csv(path))
    end.to_csv("species.csv", float_format="%.8g")
    total.to_csv("stands.csv", float_format="%.8g")
    for arm, ref in [
        ("mean", "ordered"),
        ("years", "ordered"),
        ("months", "years"),
        ("mean", "months"),
    ]:
        base = total.xs(ref, level="arm")
        delta = total.xs(arm, level="arm") - base
        delta["pct"] = 100 * delta.growth / base.growth
        print(arm, "minus", ref)
        print(
            delta.groupby(level=["site", "incoming"])
            .agg(["mean", "min", "max"])
            .round(3)
            .T.to_string()
        )
    rescue = end.xs(1, level="incoming") - end.xs(0, level="incoming")
    print("With outside seed minus without")
    print(
        rescue.groupby(level=["site", "arm", "species"])[["occupied", "recruits"]]
        .agg(["mean", "min", "max"])
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    if sys.argv[1] == "tell":
        tell(sys.argv[2])
    elif sys.argv[1] in ("pilot", "grow"):
        grow(sys.argv[1] == "pilot")
    else:
        raise SystemExit("pilot | grow | tell weather.csv")
