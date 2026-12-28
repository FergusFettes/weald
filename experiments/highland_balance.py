"""Building, issue 2. Account for each year's stem and trunk changes on the whole start."""

import json
import sys

import jax
import numpy as np
from highland_pine import one

from weald.core.model import RAW
from weald.processes import rates


def audit(r, st, seed, read, arm, end):
    if arm.split("+")[0] != "whole" or "wide" in arm:
        raise ValueError("balance assumes the 16 ha whole start")
    m = r.model
    advance, observe = m.phase_a, m.observe

    def size(state, p):
        h, n, q, _ = m._elements(state, p)
        return rates.basal_area(h, q)

    def trace(state, f, p, *args, **kwargs):
        after, seeds, floor, drv, deaths, area = advance(state, f, p, *args, **kwargs)
        # Individuals keep their slots through phase A. Count survivors before
        # phase B can fill a vacated slot with a different tree.
        old = size(state, p)
        gain = after["n"] * (size(after, p) - old)
        loss = (state["n"] - after["n"]) * old
        return (
            after,
            seeds,
            floor,
            drv,
            deaths
            | {"gain": m._per_taxon(state, gain), "loss": m._per_taxon(state, loss)},
            area,
        )

    def record(state, p, rec, deaths, area, **kwargs):
        # Reuse three observation columns so the scan and patch weighting stay unchanged.
        kwargs["seeds"], kwargs["could"] = deaths["gain"], deaths["loss"]
        h, n, q, _ = m._elements(state, p)
        # The open woods counted trunks from 5 cm. Keep all sizes for the balance.
        kwargs["due"] = m._per_taxon(
            state, n * rates.basal_area(h, q) * (rates.stem_dbh(h, q) >= 5)
        )
        return observe(state, p, rec, deaths, area, **kwargs)

    m.phase_a, m.observe = trace, record
    p = m.live(r.params)

    def initial(x):
        return (
            np.asarray(m._per_taxon(st, x) * m.speaks(st["frac"])[..., None])
            .reshape(-1, m.T)
            .sum(0)
            / 16
        )

    n, ba = initial(st["n"]), initial(st["n"] * size(st, p))
    _, raw, _ = r.run(range(max(read)), state=st, seed=seed)
    stands = np.asarray(raw).reshape(max(read), -1, m.T, len(RAW))
    assert stands.shape[1] == 16 and m.cfg.representation == "individuals"
    slots = stands[..., RAW.index("stems")].sum(-1) * m.cfg.patch_m2 / 10000
    data = dict(zip(RAW, (stands.sum(1) / 16).transpose(2, 0, 1)))
    np.testing.assert_allclose(
        np.diff(data["stems"], axis=0, prepend=n[None]),
        data["recruits"] - data["deaths"],
        atol=1e-7,
    )
    data["gain"], data["loss"] = data.pop("seeds"), data.pop("could")
    data["entry_area"] = (
        np.diff(data["ba"], axis=0, prepend=ba[None]) - data["gain"] + data["loss"]
    )
    assert m.cfg.growth_state == "diameter" and m.cfg.sapling_dbh_sd == 0
    np.testing.assert_allclose(
        data["entry_area"],
        data["recruits"] * np.pi * (rates.D_REC / 200) ** 2,
        atol=1e-7,
    )
    start = 0
    for year in read:
        fields = {
            k: data[k][start:year].sum(0)
            for k in (
                "recruits",
                "deaths",
                "age",
                "slow",
                "felled",
                "gain",
                "loss",
                "entry_area",
            )
        }
        fields.update(stems=data["stems"][year - 1], ba=data["ba"][year - 1])
        fields["ba5"] = data["due"][year - 1]
        assert np.all(fields["ba5"] <= fields["ba"] + 1e-7)
        rows = {
            k: {a: round(float(v[i]), 5) for a, v in fields.items()}
            for i, k in enumerate(r.lib.names)
            if n[i] or data["stems"][:, i].any()
        }
        print(
            json.dumps(
                dict(
                    arm=arm,
                    end=end,
                    seed=seed,
                    year=year,
                    peak=round(slots[start:year].max()),
                    rows=rows,
                )
            ),
            flush=True,
        )
        start = year


if __name__ == "__main__":
    print(jax.devices(), file=sys.stderr)
    for arm in sys.argv[1].split(","):
        for end in sys.argv[2].split(","):
            for seed in sys.argv[3].split(","):
                one(arm, end, int(seed), audit=audit)
