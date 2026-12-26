"""Mixing read from wold_national's mix file: share of the leading kind (of basal area) and kinds at 5 % or more, in a
stand, in a habitat (a cell's stands of one class), in a km2; and whether a km2's habitats have different leaders.
Habitats: class, and sweet or sour where stands differ in soil food. args: mix.npz [more ...]; prints one JSON line each."""
import json, sys
import numpy as np


def mix(ba):  # (..., T) -> leader share, kinds over 5 %, for wooded units (basal area over 1 m2 a ha is left to the caller)
    tot = ba.sum(-1)
    sh = ba / np.where(tot > 0, tot, 1.0)[..., None]
    return sh.max(-1), (sh >= 0.05).sum(-1), tot


for path in sys.argv[1:]:
    z = np.load(path)
    ba, fr, food, land, cls, treeless, taxa = z["ba"], z["frac"], z["food"], z["land"], list(z["classes"]), z["treeless"], list(z["taxa"])
    c = float(z["cell_m"])
    area = fr * c * c  # m2 of ground each stand stands for
    wooded = (ba.sum(-1) / np.maximum(area, 1e-9) * 1e4 >= 1.0) & land[..., None] & ~treeless  # over 1 m2 a ha of trunk
    out = {"file": path, "cell_m": c}
    lead, kinds, _ = mix(ba)
    out["stand"] = {"leader_share": round(float(np.median(lead[wooded])), 3), "kinds_5pct": round(float(kinds[wooded].mean()), 2),
                    "share_over_90pct_one_kind": round(float((lead[wooded] > 0.9).mean()), 3), "n": int(wooded.sum())}
    # a habitat: the stands of one class in a cell, sweet and sour apart where food differs
    hab_key = np.array([f"{n}" for n in cls])
    sweet = np.where(np.isfinite(food), food > np.nanmedian(food[np.isfinite(food)]) if np.isfinite(food).any() else False, False)
    k = int(round(1000 / c)) if c < 1000 else 1  # cells a side of a km2
    NY, NX = land.shape[0] // k * k, land.shape[1] // k * k
    def km(x):  # sum over km2 blocks: (NY, NX, ...) -> (NY/k, NX/k, ...)
        x = x[:NY, :NX]
        return x.reshape(NY // k, k, NX // k, k, *x.shape[2:]).sum((1, 3))
    habs = sorted(set(zip(cls, [False] * len(cls)))) + sorted(set(zip(cls, [True] * len(cls))))
    hb = {}
    for name in sorted(set(cls)):
        for sw in (False, True):
            m = (np.array(cls) == name)[None, None, :] & (sweet == sw) & wooded
            if not m.any():
                continue
            hb[(name, sw)] = km((ba * m[..., None]))  # (km, km, T)
    hl, hk = [], []
    for v in hb.values():
        l_, k_, t_ = mix(v)
        on = t_ > 0
        hl += list(l_[on]); hk += list(k_[on])
    out["habitat"] = {"leader_share": round(float(np.median(hl)), 3), "kinds_5pct": round(float(np.mean(hk)), 2), "n": len(hl)}
    kb = km(ba * wooded[..., None])
    l_, k_, t_ = mix(kb)
    on = t_ > 0
    out["km2"] = {"leader_share": round(float(np.median(l_[on])), 3), "kinds_5pct": round(float(k_[on].mean()), 2),
                  "share_over_90pct_one_kind": round(float((l_[on] > 0.9).mean()), 3), "n": int(on.sum())}
    # do a km2's habitats have different leaders?
    leaders = np.stack([np.where(v.sum(-1) > 0, v.argmax(-1), -1) for v in hb.values()], -1) if hb else np.zeros((1, 1, 0), int)
    n_lead = np.array([[len(set(x[x >= 0])) for x in row] for row in leaders])
    n_hab = (leaders >= 0).sum(-1)
    two = n_hab >= 2
    out["km2_habitats_differ"] = {"share_with_two_or_more_leaders": round(float((n_lead[two] >= 2).mean()), 3) if two.any() else None, "km2_with_two_habitats": int(two.sum())}
    lead_kind = np.array(taxa)[kb.argmax(-1)[on]]
    out["km2_leaders"] = {t: int((lead_kind == t).sum()) for t in sorted(set(lead_kind))}
    print(json.dumps(out), flush=True)
