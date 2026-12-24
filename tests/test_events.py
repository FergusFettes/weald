import numpy as np

from weald.run.events import bng_square, square_events


def test_bng_squares():
    assert bng_square(400_000, 100_000) == "SU"
    assert bng_square(530_000, 180_000) == "TQ"
    assert bng_square(325_000, 675_000) == "NT"
    assert bng_square(-1, 0) is None


def test_arrive_gone_return():
    ca = lambda v: np.full((200, 100, 1), v)  # noqa: E731
    frames = [(300, ca(0.0)), (200, ca(0.5)), (100, ca(0.0)), (0, ca(0.5))]
    rows = square_events(frames, ["oak"], west=0.0, north=200_000.0)
    kinds = [(r["bp"], r["kind"]) for r in rows]
    assert kinds == [(200, "Tree arrives")] * 2 + [(100, "Tree gone")] * 2 + [(0, "Tree returns")] * 2


def test_squares_follow_the_national_grid():
    ca = np.zeros((150, 150, 1))
    ca[:, 40:, 0] = 0.5  # east of 0 km E on a grid starting 40 km west of it
    rows = square_events([(0, ca)], ["oak"], west=-40_000.0, north=150_000.0)
    assert {r["text"].split(" first holds ")[1][:2] for r in rows} == {"SV", "SW", "SQ", "SR"}
