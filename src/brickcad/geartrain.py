"""Gear trains to order: a ratio, and whether the last shaft is to lie on the first one's line and turn the
same way - the layouts of LEGO gears that give it and fit holes one stud apart.

A pair of gears on parallel axles turns its second shaft teeth1 / teeth2 times as fast, the other way round;
their axles are 1.25 LDU per tooth of the two together apart (8 and 24 teeth: 40 LDU, two studs). Gears on one
shaft between two pairs turn together (a compound train). Holes in beams and Technic bricks are a stud apart,
so a pair is buildable where its distance is that of two holes: straight (2 studs for 8 + 24) or on a diagonal
(16 + 20 teeth want 45 LDU; 2 studs along and 1 up is 44.7). A worm takes one turn per tooth of its gear, on
crossing axles.

Back on the first axle's line (a clock's hour hand round its minute hand) the last wheel cannot be a gear on
an axle of its own: it turns ON the first axle, and it has to be something a hand or a hub can be fixed to -
a turntable's top, or the old differential housing with a gear locked in its other end. And the first axle
runs through the whole stack: no gear on a shaft in between may reach it."""
from __future__ import annotations

import itertools
import math
from fractions import Fraction

TEETH = (8, 12, 16, 20, 24, 28, 36, 40)
PART = {8: "3647", 12: "32270", 16: "94925", 20: "32269", 24: "3648b", 28: "46372", 36: "32498", 40: "3649"}
BEVEL = (12, 20, 28, 36)                # double-bevel gears: they run as spur gears too
WORM = "4716"
LOOSE, TIGHT = 0.6, 0.45                # LDU a pair may stand further apart / closer than its teeth want
MAX_REACH = 6                           # studs: no pair of holes further apart than this is looked at
AXLE_CLEAR = 6.0                        # LDU a gear's tips must stay from the line of an axle that runs past it
# wheels that turn on an axle running through them and can carry something: teeth -> (part, how)
HUBS = {
    60: ("18938", "the top of the 60-tooth turntable (its base 18939 fixed to the frame): the first axle runs "
                  "through its open middle, and the pin holes on its face take what it should carry"),
    28: ("99010", "the top of the 28-tooth turntable (its base 99009 fixed to the frame): the first axle runs "
                  "through its open middle, and its pin holes take what it should carry"),
    24: ("6573", "the 24-tooth end of the old differential housing, which turns freely on the first axle: what "
                 "it should carry gets a 16-tooth gear fixed in it, in mesh with the housing's other end"),
    16: ("6573", "the 16-tooth end of the old differential housing, which turns freely on the first axle: what "
                 "it should carry gets a gear fixed in it, in mesh with the housing's 24-tooth end"),
}


def _offsets(a: int, b: int) -> list[tuple]:
    """Where the second axle can go from the first, in whole studs, for gears of a and b teeth:
    [(dx, dy, error in LDU)], dx >= dy >= 0, the best fit first."""
    d = 1.25 * (a + b)
    out = []
    for dx in range(0, MAX_REACH + 1):
        for dy in range(0, dx + 1):
            if dx == 0:
                continue
            e = 20.0 * math.hypot(dx, dy) - d
            if -TIGHT <= e <= LOOSE:
                out.append((dx, dy, round(e, 2)))
    return sorted(out, key=lambda o: (o[1] != 0, abs(o[2])))


def _in_bricks(d: float) -> list:
    """The same distance between two holes of Technic bricks built up with studs: along in studs, up in
    plates (a brick is three: the hole rows of two bricks, one on the other, are three plates apart; with two
    plates between them five - 40 LDU, what a worm and a 24-tooth gear want). [[along, up], ...], the
    straight ones first; none where no stack gives it (a worm and a 16-tooth gear: 30 LDU)."""
    out = []
    for dx in range(0, MAX_REACH + 1):
        for dy in range(0, 19):
            if (dx, dy) == (0, 0) or (dx == 0 and dy < 3):
                continue
            e = math.hypot(20.0 * dx, 8.0 * dy) - d
            if -TIGHT <= e <= LOOSE:
                out.append((dx != 0 and dy != 0, abs(round(e, 2)), [dx, dy]))
    return [o[2] for o in sorted(out)[:3]]


def _variants(dx, dy):
    return {(sx * x, sy * y) for x, y in ((dx, dy), (dy, dx)) for sx in (1, -1) for sy in (1, -1)}


def _tip(teeth: int) -> float:
    return 1.25 * teeth + 2.4


def _close(order: list[tuple]):
    """One choice of offset per pair, turned and mirrored as needed, that brings the last axle back onto the
    first - with no gear on a shaft in between reaching the first axle, which runs past them all (the gear
    that meshes with the wheel on that axle is clear of it by its own mesh): [(dx, dy)] or None."""
    n = len(order)
    opts = [sorted({v for dx, dy, _ in _offsets(a, b) for v in _variants(dx, dy)}) for a, b in order]
    reach = [max((math.hypot(*v) for v in o), default=0.0) for o in opts]
    tail = [sum(reach[i:]) for i in range(n + 1)]

    def clear(i, x, y):
        """Shaft i (the driven gear of pair i, the driver of pair i + 1) at (x, y) studs from the first axle."""
        if i == n - 1:
            return True                         # the last shaft is the first axle's own line
        d = 20.0 * math.hypot(x, y)
        gears = ([order[i][1]] if i > 0 else []) + ([order[i + 1][0]] if i + 1 < n - 1 else [])
        return all(d >= _tip(t) + AXLE_CLEAR for t in gears)

    def go(i, x, y, path):
        if i == n:
            return path if (x, y) == (0, 0) else None
        if math.hypot(x, y) > tail[i] + 1e-9:
            return None
        for v in opts[i]:
            if i == 0 and (v[0] < 0 or v[1] < 0 or v[1] > v[0]):
                continue                        # the first pair fixes how the whole lies
            nx, ny = x + v[0], y + v[1]
            if not clear(i, nx, ny):
                continue
            got = go(i + 1, nx, ny, path + [v])
            if got is not None:
                return got
        return None
    return go(0, 0, 0, [])


def _chains(want: Fraction, step: list, n_max: int, cap: int = 4000) -> list:
    """Every way of writing `want` as a product of at most n_max of the ratios in `step` (in rising order: the
    order of the pairs does not matter to the ratio)."""
    lo_, hi_ = min(step), max(step)
    found = []

    def go(left: Fraction, chain: list, n: int):
        if len(found) > cap:
            return
        if left == 1 and chain:
            found.append(list(chain))
        if n == 0:
            return
        for r in step:
            if chain and r < chain[-1]:
                continue
            rest = left / r
            if not (lo_ ** (n - 1) <= rest <= hi_ ** (n - 1)):
                continue
            chain.append(r)
            go(rest, chain, n - 1)
            chain.pop()
    if want == 1 and n_max >= 0:
        found.append([])
    go(want, [], n_max)
    return found


def _stage(a: int, b: int, v, hub=None) -> dict:
    e = round(20.0 * math.hypot(*v) - 1.25 * (a + b), 2)
    st = dict(driver_teeth=a, driven_teeth=b, turns=str(Fraction(a, b)), axles_apart_ldu=1.25 * (a + b),
              second_axle_from_first_studs=[v[0], v[1]], parts=[PART[a], hub[0] if hub else PART[b]])
    br = _in_bricks(1.25 * (a + b))
    if br:
        st["in_stacked_bricks"] = br
    if abs(e) > 0.05:
        st["off_by_ldu"] = e
        st["fit"] = "on a diagonal, %.2f LDU %s than the teeth want: it runs" % (abs(e), "tighter" if e < 0 else "looser")
    if hub is None and (a in BEVEL) != (b in BEVEL):
        st["mixed"] = "a spur gear with a double-bevel one: they mesh on parallel axles"
    if hub is not None:
        st["driven_wheel"] = hub[1]
    return st


def plan(ratio: float, same_axis: bool = False, same_direction: bool | None = None, max_stages: int = 4,
         limit: int = 8, worm: bool = True) -> dict:
    """Trains of at most `max_stages` pairs whose first shaft turns `ratio` times for one turn of the last
    (12: a reduction of twelve to one; 0.2: a step up of five)."""
    if not ratio or ratio <= 0:
        return dict(error="ratio is the turns of the first shaft for one turn of the last: a positive number")
    want = Fraction(ratio).limit_denominator(1000)
    max_stages = max(1, min(int(max_stages), 5))
    pairs = [(a, b) for a in TEETH for b in TEETH if _offsets(a, b)]
    step = sorted({Fraction(b, a) for a, b in pairs})
    by_ratio = {}
    for a, b in pairs:
        by_ratio.setdefault(Fraction(b, a), []).append((a, b))
    rows, seen = [], set()

    def add(order, path, hub=None):
        n = len(order)
        same = n % 2 == 0
        stages = []
        for i, (a, b) in enumerate(order):
            v = path[i] if path is not None else _offsets(a, b)[0][:2]
            stages.append(_stage(a, b, v, hub if (hub is not None and i == n - 1) else None))
        diag = sum(1 for st in stages if st["second_axle_from_first_studs"][1] != 0)
        row = dict(pairs=n, axle_lines=n if same_axis else n + 1,
                   last_turns=("the same way as the first" if same else "the other way"), stages=stages)
        if same_axis:
            row["through_axle"] = ("the first axle runs on through the whole stack to the last wheel: every gear on "
                                   "a shaft in between stays clear of it here (checked), and the shafts in between "
                                   "must end short of the last wheel's own layer")
        rows.append((n, diag, sum(a + b for a, b in order), row))

    if not same_axis:
        for chain in _chains(want, step, max_stages):
            n = len(chain)
            if n == 0 or (same_direction is not None and (n % 2 == 0) != bool(same_direction)):
                continue
            choices = [sorted(by_ratio[r], key=lambda p: (p[0] + p[1], p[0]))[:3] for r in chain]
            for combo in itertools.islice(itertools.product(*choices), 40):
                key = tuple(sorted(combo))
                if key in seen:
                    continue
                seen.add(key)
                add(list(combo), None)
    else:
        # the last wheel first: something that turns on the first axle and can carry a hand or a hub
        for teeth_h, hub in sorted(HUBS.items(), key=lambda kv: -kv[0]):
            for a_h in TEETH:
                if not _offsets(a_h, teeth_h):
                    continue
                rest = want / Fraction(teeth_h, a_h)
                for chain in _chains(rest, step, max_stages - 1):
                    n = len(chain) + 1
                    if n < 2 or (same_direction is not None and (n % 2 == 0) != bool(same_direction)):
                        continue
                    choices = [sorted(by_ratio[r], key=lambda p: (p[0] + p[1], p[0]))[:3] for r in chain]
                    for combo in itertools.islice(itertools.product(*choices), 30):
                        key = (tuple(sorted(combo)), a_h, teeth_h)
                        if key in seen:
                            continue
                        seen.add(key)
                        # (which pair comes first matters to how they lie, not to the ratio: try the orders)
                        for perm in itertools.islice(itertools.permutations(combo), 24):
                            order = list(perm) + [(a_h, teeth_h)]
                            path = _close(order)
                            if path is not None:
                                add(order, path, hub)
                                break
    rows.sort(key=lambda r: r[:3])
    rows = [r[3] for r in rows]
    out = dict(ratio=str(want), means=f"{float(want):g} turns of the first shaft for one of the last",
               trains=rows[:limit])
    if len(rows) > limit:
        out["more"] = len(rows) - limit
    if worm and not same_axis:
        ws = []
        for t in (8, 16, 24, 40):
            rest = want / t
            if rest == 1:
                ws.append(dict(worm=WORM, gear_teeth=t, gear=PART[t], pairs_after=0))
            else:
                for a, b in pairs:
                    if Fraction(b, a) == rest:
                        ws.append(dict(worm=WORM, gear_teeth=t, gear=PART[t], then=dict(driver_teeth=a, driven_teeth=b,
                                                                                       parts=[PART[a], PART[b]])))
                        break
        for w_ in ws:
            # where the gear's axle lies from the worm's: across both, the worm's pitch radius (10) and the
            # gear's apart
            d_ = 10.0 + 1.25 * w_["gear_teeth"]
            w_["axles_apart_ldu"] = d_
            if abs(d_ / 20.0 - round(d_ / 20.0)) < 1e-9:
                w_["gear_axle_from_worm_axle_studs"] = int(round(d_ / 20.0))
            else:
                w_["gear_axle_from_worm_axle_studs"] = None
                w_["fit"] = (f"{d_:g} LDU is no whole number of studs: this pair needs a hole half a stud off "
                             f"(a beam with offset holes), or take a gear whose distance fits")
            br_ = [o for o in _in_bricks(d_) if o[0] == 0 or o[1] == 0]
            w_["in_stacked_bricks"] = br_ or None
        ws.sort(key=lambda w_: "then" in w_)                 # the worm and its gear alone, where that is enough
        if ws:
            out["with_a_worm"] = dict(
                what="a worm on the first shaft takes one turn per tooth of its gear, on an axle crossing its own at "
                     "right angles, and holds the load: nothing turns it back. The gear's axle passes the worm's "
                     "`axles_apart_ldu` away, across both axes (a worm lying level: straight above or below it, or "
                     "level beside it), over the middle of the worm's length: `gear_axle_from_worm_axle_studs` in "
                     "holes a stud apart, `in_stacked_bricks` [studs along, plates up] between the holes of "
                     "Technic bricks built up with studs (a brick is three plates: [0, 5] is a brick and two "
                     "plates from hole row to hole row)",
                trains=ws[:4])
    if not rows:
        out["none"] = (f"no train of up to {max_stages} pairs of the gears {list(TEETH)} gives exactly this" +
                       (f" ending on a wheel that turns on the first axle (teeth {sorted(HUBS)}) with every gear in "
                        f"between clear of that axle" if same_axis else "") +
                       (" turning " + ("the same" if same_direction else "the other") + " way" if same_direction is not None else "") +
                       ": more pairs (max_stages), or a ratio near it")
    out["how_to_read"] = ("each stage: a gear of `driver_teeth` on one shaft turns one of `driven_teeth` on the next, "
                          "whose axle is `second_axle_from_first_studs` [along, up] from it in the plane of the gears "
                          "(any of the four ways round" + (", these chosen so that the last comes back onto the first" if same_axis else "") +
                          "); the driven gear of one stage and the driver of the next sit on one shaft. Pairs that fit "
                          "no two holes a whole number of studs apart (8 and 16 teeth want a stud and a half) are left "
                          "out. `in_stacked_bricks`: the same distance between the holes of Technic bricks built up "
                          "with studs, as [studs along, plates up] (a brick is three plates). gear_places() then "
                          "finds the holes in your model.")
    return out
