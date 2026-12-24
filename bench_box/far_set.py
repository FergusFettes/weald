"""Far-tail rule (tree-round/12-far-tail-rule.md): front speed of one taxon alone on a flat synthetic strip with seed
entering along its first row, for a given recruits-per-far-seed q. Modes:
  speed <taxon> <q> [L W years]               one speed, m/yr
  set <mode> <targets.json> [L W years]       bisect log q so the mode's median log(sim / target) is 0
targets.json: {taxon: continental speed m/yr} (only the mode's taxa with >= 8 sites)."""
import json, sys, time
import numpy as np
from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.run.national import TRAVEL, National
from weald.taxa.library import load


class Strip:
    """SyntheticGround with seed_add (from National) and 1 seed/m2/yr entering along row 0."""

    def __init__(self, L, W, T):
        self.g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 800}] * L, patches=W, cell_m=1000.0)
        self.T, self.seed_add, self.seed_near = T, None, None

    def __getattr__(self, k):
        return getattr(self.g, k)

    def forcing(self, years):
        f = self.g.forcing(years)
        s = np.zeros((len(years),) + self.g.grid.shape + (self.T,), np.float32)
        s[:, 0] = 1.0
        if self.seed_add is not None:
            s += self.seed_add
        near = {} if self.seed_near is None else {"seed_near": np.broadcast_to(self.seed_near, s.shape).copy()}
        return f | {"seed_in": s} | near


def speed(taxon, q, L=900, W=20, years=3000, period=100, kw=None):
    lib = load("british15").subset([taxon])
    mode = TRAVEL.get(taxon, "wind")

    def make(b):
        r = runner("bins", Strip(L, W, 1), lib=lib, seed_rain=0.0, **(kw or {"n_bins": 10, "dtype": "float32", "dispersal": "two_dt", "support_m": 12000.0, "disperse_method": "fft"}))
        r.chunk, r.hold, r.frames = period, True, True
        return r

    nat = National(make, L, W, L, W, np.ones((L, W), bool), far="logsech" if q > 0 else False, far_q={mode: q} if q > 0 else None)
    fronts = []

    def on_frame(y, fr):
        rows = np.nonzero((fr["ca"][..., 0] / 1e6 > 0.05).any(1))[0]
        fronts.append((int(y), int(rows.max()) if len(rows) else -1))

    nat.run(range(0, years), period, on_frame)
    y, f = np.array(fronts, float).T
    use = (y >= 500) & (f < L - 1)
    if use.sum() < 3:
        use = f < L - 1
    if use.sum() < 2:
        return float("inf"), fronts  # crossed the strip within the first centuries
    return float(np.polyfit(y[use], f[use], 1)[0] * 1000.0), fronts  # m/yr


def set_q(mode, targets, L=900, W=20, years=3000, lo=-12.0, hi=0.0, steps=10):
    taxa = [t for t in targets if TRAVEL.get(t, "wind") == mode]
    log = []

    def score(lq):
        r = {t: speed(t, 10**lq, L, W, years)[0] for t in taxa}
        m = float(np.median([np.log(max(r[t], 1e-3) / targets[t]) for t in taxa]))
        log.append(dict(log10q=lq, median_log_ratio=m, speeds=r))
        print(json.dumps(log[-1]), flush=True)
        return m

    a, b = score(lo), score(hi)
    if a > 0 or b < 0:
        return dict(mode=mode, failed="no q in range brackets the target", log=log)
    for _ in range(steps):
        mid = (lo + hi) / 2
        if score(mid) < 0:
            lo = mid
        else:
            hi = mid
    return dict(mode=mode, log10q=(lo + hi) / 2, log=log)


if __name__ == "__main__":
    t0 = time.time()
    if sys.argv[1] == "speed":
        extra = [int(x) for x in sys.argv[4:]]
        v, fr = speed(sys.argv[2], float(sys.argv[3]), *extra)
        print(json.dumps(dict(taxon=sys.argv[2], q=float(sys.argv[3]), m_per_yr=round(v, 1), fronts=fr[::5], s=round(time.time() - t0))))
    else:
        extra = [int(x) for x in sys.argv[4:]]
        print(json.dumps(set_q(sys.argv[2], json.loads(open(sys.argv[3]).read()), *extra) | dict(s=round(time.time() - t0))))
