"""Building. Inspect the ESC multiplier before any trees grow on the Rannoch strip."""
import numpy as np

from weald.processes import rates

direct = {"oak", "ash", "elm", "alder", "lime"}
loans = {"hazel", "holly", "yew"}


def report(ground, p, floor, omitted):
    assert not floor
    f = ground.forcing(range(100))
    for key in ("gdd5", "dams"):
        assert np.all(f[key] == f[key][0])
    heat, wind = (f[k][0].reshape(-1, 1) for k in ("gdd5", "dams"))
    warm = np.asarray(rates.esc_ramp(heat, p["esc_w_vs"], p["esc_w_u"], True, floor))
    exposed = np.asarray(rates.esc_ramp(wind, p["esc_d_vs"], p["esc_d_u"], False, floor))
    both = np.asarray(rates.esc_share(heat, wind, p, floor))
    probe = np.asarray(rates.esc_share(600, 18, p, floor))
    # Compare each arm with the two separate ramps, including the old
    # full share for exactly the names withheld by esc_loans.
    mask = np.array([name in omitted for name in ground.kinds])
    np.testing.assert_allclose(both, np.where(mask, 1, np.minimum(warm, exposed)))
    np.testing.assert_array_equal(probe == 1, mask)
    new = np.array([name in direct | loans for name in ground.kinds])
    assert np.all(warm[:, new] <= exposed[:, new])
    # Shift all scores by half and then a whole column of Fig. 11.
    if not omitted:
        for step in (rates.ESC_HALF[1], 2 * rates.ESC_HALF[1]):
            higher = rates.esc_ramp(wind + step, p["esc_d_vs"], p["esc_d_u"], False, floor)
            hits = (np.asarray(higher < warm) & new).sum(0)
            print("Strict wind limits at DAMS +", step,
                  {k: int(n) for k, n in zip(ground.kinds, hits) if n})
    print("AT5", heat.ravel().round(1))
    print("kind, share at 600/18, warmth limit, wind limit, tie, zero share, mean share")
    for i, kind in enumerate(ground.kinds):
        if kind in omitted:
            print(kind, "omitted", probe[i])
            continue
        a, b, c = warm[:, i], exposed[:, i], both[:, i]
        print(kind, round(float(probe[i]), 4), sum(a < b), sum(a > b), sum(a == b),
              sum(c == 0), round(float(c.mean()), 4))
