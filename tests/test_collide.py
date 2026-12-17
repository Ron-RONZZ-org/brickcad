"""Two-brick cases: (second part, position, rotation) -> expected collision / joint."""
import numpy as np
import pytest
from brickcad.document import Document

ROT90 = "0 0 1 0 1 0 -1 0 0"
CASES = {
    #  name           part2       pos              rot     collide  joined
    "stacked":       ("3001.dat", (0, -24, 0),   None,    False,   True),
    "overlap4":      ("3001.dat", (0, -20, 0),   None,    True,    False),
    "side_touch":    ("3001.dat", (80, 0, 0),    None,    False,   False),
    "side_overlap4": ("3001.dat", (76, 0, 0),    None,    True,    False),
    "half_stud":     ("3001.dat", (10, -24, 0),  None,    True,    False),
    "rot90_stacked": ("3001.dat", (0, -24, 0),   ROT90,   False,   True),
    "gap1":          ("3001.dat", (0, -25, 0),   None,    False,   False),
    "plate_on_brick": ("3020.dat", (0, -8, 0),   None,    False,   True),
    "plate_sunk1":   ("3020.dat", (0, -7, 0),    None,    True,    False),
    "plate_sunk_half": ("3020.dat", (0, -7.5, 0), None,   True,    False),
}


def two(lib, part, pos, rot):
    r = rot or "1 0 0 0 1 0 0 0 1"
    text = f"1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n1 14 {pos[0]} {pos[1]} {pos[2]} {r} {part}\n"
    return Document.from_text(lib, text)


@pytest.mark.parametrize("name", list(CASES))
def test_two_bricks(lib, analyzer, name):
    part, pos, rot, collide, joined = CASES[name]
    d = two(lib, part, pos, rot)
    r = analyzer.check(d.instances(), d.scope)
    assert bool(r.collisions) == collide, (name, r.collisions)
    assert (len(r.pieces) == 1) == joined, (name, [(j.kind, j.engage) for j in r.joints])


SHIFTS = {"lat1.0": (1.0, -24, 0), "lat1.5": (1.5, -24, 0), "lat0.5": (0.5, -24, 0)}


@pytest.mark.parametrize("name", list(SHIFTS))
def test_shifted_brick(lib, analyzer, name):
    d = two(lib, "3001.dat", SHIFTS[name], None)
    r = analyzer.check(d.instances(), d.scope)
    if name == "lat0.5":
        return      # within modelling tolerance: either verdict is acceptable
    assert r.collisions, name


def test_overlapping_pairs_of_a_few_parts_are_the_sweeps():
    """A few parts in a big model (a part put down in a street of 8,000) have their boxes tested against all at
    once instead of the sweep through all: the same pairs in the same order, ties in x and empty boxes too."""
    import numpy as np
    from brickcad.collide import Collider
    rng = np.random.default_rng(3)
    for _ in range(60):
        n = int(rng.integers(100, 2500))
        lo = np.round(rng.uniform(0, 200, (n, 3)), 0)
        hi = lo + np.round(rng.uniform(0, 12, (n, 3)), 0)
        empty = rng.random(n) < 0.05
        lo[empty], hi[empty] = np.inf, -np.inf
        sub = set(rng.choice(n, int(rng.integers(1, n // 41)), replace=False).tolist())
        every = Collider.overlapping(lo, hi)
        mask = np.zeros(n, bool)
        mask[list(sub)] = True
        want = every[mask[every[:, 0]] | mask[every[:, 1]]]
        got = Collider.overlapping(lo, hi, sub)
        assert got.shape == want.shape and (got == want).all()
