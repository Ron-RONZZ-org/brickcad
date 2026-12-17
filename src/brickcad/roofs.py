"""roof(): roofs of slope bricks laid course on course over a rectangle of cells - gable roofs of five pitches or a
list of them, hip roofs and pyramids - with their gables filled, and left open where something comes through:
a chimney (built up through the roof), a dormer (built in the roof, its own small roof running back into it), or
a hole for something of one's own.

A course of slopes stands only on the row of studs at the back of the course below it. Where an opening takes
out the slopes under a course, that course is laid in lengths that reach over the opening to the studs either
side of it; behind a dormer it stands on a brick laid across the dormer's two cheeks.
(round 35: "no option for smaller slopes, masonry gables or a chimney opening - I removed and re-placed 70
slopes and the gable bricks myself" - the seaside town's restaurant; "removed and re-laid slopes by hand for
the dormers" - its bookshop)
"""
from __future__ import annotations

import math

import numpy as np

from .walls import BRICK_1XN, PLATE_1XN, PLATE_2XN, TEXTURES, _seq

SLOPE45 = {4: "3037", 3: "3038", 2: "3039", 1: "3040b"}       # roof slopes, two cells deep, N along the eave
RIDGE45 = {4: "3041", 3: "3042", 2: "3043", 1: "3044b"}       # double slopes for the ridge, two cells across
# roof slopes by pitch: how many cells deep a course is (the last of them the row of studs the next course stands
# on, so it steps depth - 1 cells in), how many plates up it rises, and the parts by their length along the eave
PITCH = {18: dict(depth=4, rise=3, parts={2: "30363", 1: "60477"}),
         33: dict(depth=3, rise=3, parts={4: "3297", 3: "4161", 2: "3298", 1: "4286"}),
         45: dict(depth=2, rise=3, parts=SLOPE45),
         65: dict(depth=2, rise=6, parts={2: "3678b", 1: "60481a"}),
         75: dict(depth=2, rise=9, parts={2: "3684a", 1: "4460b"})}
# double slopes closing a ridge whose two top rows of studs lie side by side, and how many plates high they stand
RIDGES = {45: (RIDGE45, 3), 33: ({4: "3299", 2: "3300"}, 14 / 8)}
# dormer windows: frame -> (width, height in bricks, its glass); "auto" takes the one as wide as the cheeks leave
WINDOWS = {"60592": (2, 2, "60601"), "60593": (2, 3, "60602"), "60594": (4, 3, "60603")}
AUTO_WINDOW = {2: "60592", 4: "60594"}
POT = "3062b"                                                  # a chimney pot: a 1 x 1 round brick


def runs(n: int, lens: list, below: set, start: int = 0, held=None) -> list | None:
    """n cells in a row filled with pieces of the given lengths: as few as can be, no joint over a joint of the row
    below (`below`: positions counted from `start`), and - `held(u)` given - each piece over at least one cell
    where it has something under it (a piece with none costs as much as fifty more). [(offset, length), ...] or
    None when it cannot be."""
    best = [(0.0, None)] + [(1e18, None)] * n
    for j in range(1, n + 1):
        for L in lens:
            if L > j or best[j - L][0] >= 1e17:
                continue
            cost = best[j - L][0] + 1.0 + (5.0 if j - L > 0 and (start + j - L) in below else 0.0)
            if held is not None and not any(held(start + q) for q in range(j - L, j)):
                cost += 50.0
            if cost < best[j][0] - 1e-9:
                best[j] = (cost, L)
    if best[n][0] >= 1e17:
        return None
    seq, j = [], n
    while j > 0:
        L = best[j][1]
        seq.append((j - L, L))
        j -= L
    return seq[::-1]


def _segs(lo: int, hi: int, gone) -> list:
    """The runs of positions from lo to hi (both in) that are not in `gone`: [(first, last), ...]."""
    out = []
    for u in range(lo, hi + 1):
        if u in gone:
            continue
        if out and out[-1][1] == u - 1:
            out[-1][1] = u
        else:
            out.append([u, u])
    return [tuple(x) for x in out]


def _lay(n_u, lens, below, U0, gone, held):
    """A course's run from U0, n_u long, laid in the given lengths round the positions `gone` (an opening):
    [(first position, length), ...], or None when a stretch cannot be filled."""
    if not gone:
        seq = runs(n_u, lens, below, U0, held)
        return None if seq is None else [(U0 + off, L) for off, L in seq]
    out = []
    for s0, s1 in _segs(U0, U0 + n_u - 1, gone):
        seq = runs(s1 - s0 + 1, lens, below, s0, held)
        if seq is None:
            return None
        out += [(s0 + off, L) for off, L in seq]
    return out


def _txt(seq, U0, n_u) -> str:
    """A run as its lengths, a gap as _N: "4 4 _2 3"."""
    parts, pos = [], U0
    for u_, L in seq:
        if u_ > pos:
            parts.append(f"_{u_ - pos}")
        parts.append(str(L))
        pos = u_ + L
    if pos < U0 + n_u:
        parts.append(f"_{U0 + n_u - pos}")
    return " ".join(parts)


class _Ctx:
    """The colour catalogue, asked which lengths of a table of parts come in a colour (no longer than `longest`
    where that is given)."""

    def __init__(self, cat, longest=0):
        self.cat, self.longest = cat, int(longest or 0)

    def has(self, part, c) -> bool:
        return bool(self.cat.colours_of(part).get(c))

    def _short(self, ls):
        if self.longest and ls:
            return [L for L in ls if L <= self.longest] or ls[-1:]
        return ls

    def made(self, tab, c) -> list:
        """The lengths of `tab` made in colour c, longest first (none: [])."""
        return self._short(self.made_any(tab, c))

    def made_any(self, tab, c) -> list:
        """The same, whatever `longest` is (for walls and the bricks under things)."""
        return sorted((L for L, p in tab.items() if self.has(p, c)), reverse=True)

    def lens(self, tab, c) -> list:
        """The lengths made in c - or, none being made, all of them."""
        return self.made(tab, c) or self._short(sorted(tab, reverse=True))


class _Ax:
    """A roof's own terms: u runs along its ridge, v across it; the turns that lay a slope's low edge toward -v
    (t_low) and +v (t_high), a ridge piece or a brick along u (t_ridge), a plate across (t_flat), a brick along v
    (t_gable)."""

    def __init__(self, along_x: bool):
        self.along_x = along_x
        self.t_low, self.t_high, self.t_ridge, self.t_flat, self.t_gable = \
            (0, 180, 0, 90, 90) if along_x else (90, 270, 90, 0, 0)

    def cell(self, u, v):
        return [u, v] if self.along_x else [v, u]

    def face(self, side):
        return ("-" if side == 0 else "+") + ("z" if self.along_x else "x")


def skeleton(a0: int, b0: int, level, pitches: list):
    """The courses of a gable roof across rows a0..b0: [{level, pitch, depth, rise, a, b, A, B}, ...] - side 0's
    slopes on rows a..A (low edge at a, studs on A), side 1's on B..b - then (the ridge's level, its rows hA, hB)
    and the courses laid steeper than asked."""
    cs, a, b, lv, c, steeper = [], a0, b0, level, 0, []
    while b - a + 1 >= 4:
        asked = pitches[min(c, len(pitches) - 1)]
        p_ = asked
        # a course must leave its two sides apart: where this pitch is too deep for what is left across, a
        # steeper one (18 -> 33 -> 45)
        while 2 * PITCH[p_]["depth"] > b - a + 1:
            p_ = 33 if p_ == 18 else 45
        if p_ != asked:
            steeper.append(c)
        d_, rise = PITCH[p_]["depth"], PITCH[p_]["rise"]
        cs.append(dict(level=lv, pitch=p_, depth=d_, rise=rise, a=a, b=b, A=a + d_ - 1, B=b - d_ + 1))
        lv, a, b = lv + rise, a + d_ - 1, b - d_ + 1
        c += 1
    return cs, (lv, a, b), steeper


def _held_fn(prev, extra):
    if prev is None:
        return None
    return lambda u: u in prev or (extra is not None and u in extra)


def gable_pieces(ctx, ax, col, cs, top, U0, n_u, todo, *, cut=None, held_extra=None, gable=None, marks=None):
    """The slopes of a gable roof's courses `cs` (from skeleton) and its ridge, and the bricks of its gables,
    appended to todo as (part, colour, cell, level, turn). cut: {(course, side): positions left out, "ridge": ...};
    held_extra: {(course, side): positions where something else holds the course}; gable: {color, tab, lens, tex,
    ends, v0, v1, left_open} or None; marks: where each gable brick went. Returns {rows, ridge, top, lens_used,
    unheld (indices into todo of pieces with nothing under them)} or {error}."""
    cut, held_extra = cut or {}, held_extra or {}
    rows_, lens_used, unheld = [], {}, []
    below, present = [set(), set()], [None, None]
    last_p = None
    for c, k in enumerate(cs):
        p_, rise, lv, a, b, A, B = (k["pitch"], k["rise"], k["level"], k["a"], k["b"], k["A"], k["B"])
        tab = PITCH[p_]["parts"]
        lens = ctx.lens(tab, col)
        lens_used[p_] = lens
        txt, now = [], [set(), set()]
        for side, (anchor, turn) in enumerate(((a, ax.t_low), (B, ax.t_high))):
            held = _held_fn(present[side], held_extra.get((c, side)))
            seq = _lay(n_u, lens, below[side], U0, cut.get((c, side)), held)
            if seq is None:
                return dict(error=f"no {p_}-degree slope of a length that fits comes in this colour")
            for u_, L in seq:
                if held is not None and not any(held(x) for x in range(u_, u_ + L)):
                    unheld.append(len(todo))
                todo.append((tab[L], col, ax.cell(u_, anchor), lv, turn))
                now[side].update(range(u_, u_ + L))
            below[side] = {u_ for u_, L in seq} | {u_ + L for u_, L in seq}
            txt.append(_txt(seq, U0, n_u))
        present = now
        rows_.append(dict(level=lv, pitch=p_, rows_across=[a, A, B, b], slopes=txt[0] if txt[0] == txt[1] else txt))
        if gable is not None:
            g0, g1 = max(A + 1, gable["v0"]), min(B - 1, gable["v1"])
            if g1 >= g0:
                for k_ in range(rise // 3):                      # (a 65- or 75-degree course: two or three bricks)
                    L_ = lv + 3 * k_
                    for uu in gable["ends"]:
                        shut = {vv for vv in range(g0, g1 + 1) if gable["left_open"](uu, vv, L_)}
                        for s0_, s1_ in _segs(g0, g1, shut):
                            n_ = s1_ - s0_ + 1
                            if gable["tex"]:
                                seq_ = _seq(n_, gable["lens"], s0_, set(), None, False, plain_cost=0.6,
                                            textured=gable["tex"])
                            else:
                                seq_ = runs(n_, gable["lens"], set(), s0_)
                            for off, L in (seq_ or []):
                                if marks is not None:
                                    marks.append((len(todo), uu, L_, s0_ + off, s0_ + off + L - 1))
                                todo.append((gable["tab"][L], gable["color"], ax.cell(uu, s0_ + off), L_, ax.t_gable))
        last_p = p_
    lv, hA, hB = top
    ridge_kind, ridge_top = None, 0
    gone_r = cut.get("ridge")
    held_r = (lambda u: u in present[0] or u in present[1]) if present[0] is not None else None
    if hB - hA == 1:
        # the two sides have met: a row of double slopes on the two top rows - of the last course's pitch where
        # there is one (33 or 45), else 33's over 18, 45's over 65 and 75
        rp = 33 if last_p in (18, 33) else 45
        order = [rp] + [q for q in (45, 33) if q != rp]
        seq, rtab, rh = None, None, 0
        for q in order:
            rtab, rh = RIDGES[q]
            rl = ctx.made(rtab, col)
            seq = _lay(n_u, rl, below[0] | below[1], U0, gone_r, held_r) if rl else None
            if seq is not None:
                rp = q
                break
        segs = _segs(U0, U0 + n_u - 1, gone_r or ())
        if seq is not None:
            for u_, L in seq:
                if held_r is not None and not any(held_r(x) for x in range(u_, u_ + L)):
                    unheld.append(len(todo))
                todo.append((rtab[L], col, ax.cell(u_, hA), lv, ax.t_ridge))
            ridge_kind = "pointed: a row of double slopes" + ("" if rp == last_p else f" ({rp} degrees)")
            rows_.append(dict(level=lv, rows_across=[hA, hB], ridge=_txt(seq, U0, n_u)))
            ridge_top = rh
        elif ctx.has("85984", col) and (all((s1 - s0 + 1) % 2 == 0 for s0, s1 in segs) or ctx.has("54200", col)):
            # no double slope was ever made in this colour: two rows of low 1 x 2 slopes, back to back
            for row, turn in ((hA, ax.t_low), (hB, ax.t_high)):
                for s0, s1 in segs:
                    u = s0
                    while u <= s1:
                        w = 2 if s1 - u + 1 >= 2 else 1
                        todo.append(("85984" if w == 2 else "54200", col, ax.cell(u, row), lv, turn))
                        u += w
            ridge_kind = "low: two rows of 1 x 2 slopes back to back (no double ridge slope comes in this colour)"
            rows_.append(dict(level=lv, rows_across=[hA, hB], ridge="1 x 2 slopes, two rows"))
            ridge_top = 2
        else:
            plates = {4: "3020", 3: "3021", 2: "3022"}
            okp = [L for L, p_ in plates.items() if ctx.has(p_, col)] or list(plates)
            for s0, s1 in segs:
                for off, L in (runs(s1 - s0 + 1, sorted(okp, reverse=True), set(), s0) or []):
                    todo.append((plates[L], col, ax.cell(s0 + off, hA), lv, ax.t_ridge))
            ridge_kind = "flat: 2 x N plates along the top (no ridge slope comes in this colour)"
            rows_.append(dict(level=lv, rows_across=[hA, hB], ridge="plates"))
            ridge_top = 1
    else:
        # three cells left (an odd number across): closed flat, with plates laid across
        for s0, s1 in _segs(U0, U0 + n_u - 1, gone_r or ()):
            u = s0
            while u <= s1:
                w = 2 if s1 - u + 1 >= 2 else 1
                todo.append(("3021" if w == 2 else "3623", col, ax.cell(u, hA), lv, ax.t_flat))
                u += w
        ridge_kind = ("flat, three studs wide: the roof spans an odd number of cells - one cell more or less "
                      "across (or other eaves) ends it in a point")
        rows_.append(dict(level=lv, rows_across=[hA, hA + 1, hB], ridge="plates 2 x 3 across"))
        ridge_top = 1
    t_ = lv + ridge_top
    t_ = int(t_) if float(t_).is_integer() else round(float(t_), 2)
    return dict(rows=rows_, ridge=ridge_kind, top=t_, ridge_top=ridge_top, lens_used=lens_used, unheld=unheld)


def _profile(cs, top, ridge_top, r0, r1):
    """How high the roof stands over rows r0..r1 (across it): the top of the highest course or ridge there, or None
    where the roof does not reach."""
    t = None
    for k in cs:
        for lo, hi in ((k["a"], k["A"]), (k["B"], k["b"])):
            if lo <= r1 and r0 <= hi:
                t = max(t if t is not None else -1e9, k["level"] + k["rise"])
    lv, hA, hB = top
    if hA <= r1 and r0 <= hB:
        t = max(t if t is not None else -1e9, lv + ridge_top)
    return t


def _box(spec, what):
    """[[i0, k0], [i1, k1]] from spec["cells"], ordered: (i0, i1, k0, k1)."""
    try:
        (a, b), (c, d) = [[int(v) for v in c_] for c_ in spec["cells"]]
    except Exception:
        raise KeyError(f'{what}: "cells": [[i0, k0], [i1, k1]] - the box of cells it takes')
    return min(a, c), max(a, c), min(b, d), max(b, d)


def _cover(W, D):
    """Plates covering W cells along i by D along k: [(part, [di, dk], turn)]."""
    lo, hi = min(W, D), max(W, D)
    turn = 0 if W >= D else 90
    if lo == 1 and hi in PLATE_1XN:
        return [(PLATE_1XN[hi], [0, 0], turn)]
    if lo == 2 and hi in PLATE_2XN:
        return [(PLATE_2XN[hi], [0, 0], turn)]
    out = []
    for k in range(D):
        for off, L in runs(W, sorted(PLATE_1XN, reverse=True), set(), 0) or []:
            out.append((PLATE_1XN[L], [off, k], 0))
    return out


def build(s, M, color, cells, level, eaves=1, gables=0, ridge="", gable_color="", pitch=45, step=0, model="",
          dry_run=False, hip=False, gable_leave=None, longest=0, gable_bricks="plain", openings=None, chimneys=None,
          dormers=None) -> dict:
    """The work of the roof tool (mcp_server.roof), as a dict. M: the mcp_server module (its grid placement and
    the colour catalogue)."""
    if not cells or len(cells) != 2 or any(len(c) != 2 for c in cells):
        return dict(error="cells=[[i0, k0], [i1, k1]] is needed")
    try:
        col = s._color(color)
        gcol = s._color(gable_color) if gable_color else None
    except Exception as e:
        return dict(error=f"unknown colour: {e}")
    if eaves not in (0, 1) or gables not in (0, 1):
        return dict(error="eaves and gables are 0 or 1")
    try:
        pitches = [int(round(float(x))) for x in (pitch if isinstance(pitch, (list, tuple)) else [pitch])]
    except (TypeError, ValueError):
        pitches = []
    if not pitches or any(x not in PITCH for x in pitches):
        return dict(error=f"pitch is one of {sorted(PITCH)} degrees, or a list of them from the eaves up")
    try:
        longest = int(longest or 0)
    except (TypeError, ValueError):
        longest = -1
    if longest < 0:
        return dict(error="longest=N: no slope, ridge piece or gable brick longer than N studs (0: any)")
    if gable_bricks not in ("plain", *TEXTURES):
        return dict(error='gable_bricks is "plain", "masonry" (bricks with a masonry face where the colour has '
                          'them) or "logs"')
    (i0, k0), (i1, k1) = [[int(v) for v in c] for c in cells]
    i0, i1, k0, k1 = min(i0, i1), max(i0, i1), min(k0, k1), max(k0, k1)
    if ridge not in ("", "x", "z"):
        return dict(error='ridge is "x" or "z"')
    along_x = (ridge == "x") if ridge else (i1 - i0) >= (k1 - k0)
    ax = _Ax(along_x)
    # in the roof's own terms: u runs along the ridge, v across it
    (u0, u1), (v0, v1) = ((i0, i1), (k0, k1)) if along_x else ((k0, k1), (i0, i1))
    a0, b0 = v0 - eaves, v1 + eaves
    if b0 - a0 + 1 < 4:
        return dict(error="too narrow: a gable roof of these slopes needs at least four cells across, eaves included")
    if "cat" not in M._S:
        M._S["cat"] = M.Catalog(s.lib)
    ctx = _Ctx(M._S["cat"], longest)
    U0, n_u = u0 - gables, (u1 + gables) - (u0 - gables) + 1
    todo, notes = [], []                          # (part, colour, cell, level, turn) - or (part, colour, index): there
    gable_marks = []                              # (index in todo, end, level) of each gable brick
    leave_ = []
    for g_ in (gable_leave or []):
        try:
            (gi0, gk0), (gi1, gk1) = [[int(v) for v in c_] for c_ in g_["cells"]]
            lb, lt = [int(v) for v in g_["levels"]]
        except Exception:
            return dict(error='gable_leave=[{"cells": [[i0, k0], [i1, k1]], "levels": [bottom, top]}]: the box of '
                              'a gable to leave open')
        leave_.append((min(gi0, gi1), max(gi0, gi1), min(gk0, gk1), max(gk0, gk1), min(lb, lt), max(lb, lt)))
    if hip and (openings or chimneys or dormers):
        return dict(error="openings, chimneys and dormers are laid in gable roofs (hip=False)")
    if hip:
        r = _hip(ctx, ax, col, color, gcol, todo, U0, n_u, a0, b0, level, pitches, notes)
        if r.get("error"):
            return r
        rows_, ridge_kind, top, lens_used, steeper, unheld = (r["rows"], r["ridge"], r["top"], r["lens_used"],
                                                              r["steeper"], [])
    else:
        cs, top3, steeper = skeleton(a0, b0, level, pitches)
        if not cs:
            return dict(error="too narrow: a gable roof of these slopes needs at least four cells across, eaves "
                              "included")
        cut, held_extra, holes = {}, {}, []       # holes: (u_lo, u_hi, v_lo, v_hi) left open in the gables too

        def cut_rows(us, r0, r1):
            for c, k in enumerate(cs):
                for side, (lo, hi) in enumerate(((k["a"], k["A"]), (k["B"], k["b"]))):
                    if lo <= r1 and r0 <= hi:
                        cut.setdefault((c, side), set()).update(us)
            if top3[1] <= r1 and r0 <= top3[2]:
                cut.setdefault("ridge", set()).update(us)

        def uv_box(spec, what):
            bi0, bi1, bk0, bk1 = _box(spec, what)
            return ((bi0, bi1), (bk0, bk1)) if along_x else ((bk0, bk1), (bi0, bi1))

        # ---- openings and chimneys: the courses whose rows they meet are left out over their width
        ops, chs = [], []
        try:
            for o_ in (openings or []):
                (hu0, hu1), (hv0, hv1) = uv_box(o_, "an opening")
                ops.append((hu0, hu1, hv0, hv1))
            for c_ in (chimneys or []):
                (hu0, hu1), (hv0, hv1) = uv_box(c_, "a chimney")
                chs.append(((hu0, hu1, hv0, hv1), c_))
        except KeyError as e:
            return dict(error=str(e).strip("'\""))
        for hu0, hu1, hv0, hv1 in ops + [b_ for b_, _ in chs]:
            cut_rows(set(range(hu0, hu1 + 1)), hv0, hv1)
            holes.append((hu0, hu1, hv0, hv1))
        # ---- dormers: where each stands, how high its walls go, which course of the roof runs on behind it
        dorm = []
        for n_d, d_ in enumerate(dormers or []):
            try:
                (du0, du1), (dv0, dv1) = uv_box(d_, "a dormer")
            except KeyError as e:
                return dict(error=str(e).strip("'\""))
            w = du1 - du0 + 1
            if w < 4:
                return dict(error=f"dormer {n_d}: at least four cells wide - its two cheeks and a window of two "
                                  "between them, under its own roof")
            if du0 <= u0 or du1 >= u1:
                return dict(error=f"dormer {n_d}: it stands between the gable ends - its cells along the ridge from "
                                  f"{u0 + 1} to {u1 - 1}")
            side = 0 if dv0 + dv1 < a0 + b0 else 1
            F = dv0 if side == 0 else dv1
            studs = [c for c, k in enumerate(cs) if (k["A"] if side == 0 else k["B"]) == F]
            wall_row = v0 if side == 0 else v1
            if studs:
                c_f = studs[0]
                L_f = cs[c_f]["level"] + cs[c_f]["rise"]
            elif F == wall_row:
                c_f, L_f = -1, level
            else:
                rows_ok = sorted({k["A"] if side == 0 else k["B"] for k in cs[:-1]} | {wall_row})
                return dict(error=f"dormer {n_d}: its front (the row of its cells nearest the eaves, "
                                  f"{'k' if along_x else 'i'}={F}) stands on a row of the roof's studs or on the "
                                  f"wall's top: {'k' if along_x else 'i'}= one of {rows_ok}")
            win = d_.get("window", "auto")
            if win == "auto":
                win = AUTO_WINDOW.get(w - 2)
                if win is None:
                    return dict(error=f"dormer {n_d}: no window comes {w - 2} studs wide for between its cheeks: "
                                      f"make it {sorted(k_ + 2 for k_ in AUTO_WINDOW)} cells wide, or give window= "
                                      f"one of {sorted(WINDOWS)} or \"\" (none)")
            elif win and str(win).replace(".dat", "") not in WINDOWS:
                return dict(error=f"dormer {n_d}: window is \"auto\", \"\" (none) or one of {sorted(WINDOWS)}")
            win = str(win).replace(".dat", "") if win else ""
            ww, wh, glass = WINDOWS[win] if win else (0, 0, None)
            if ww > w - 2:
                return dict(error=f"dormer {n_d}: window {win} is {ww} studs wide; between the cheeks there are {w - 2}")
            fixed = d_.get("courses")
            n0 = int(fixed) if fixed else max(wh, 2)
            if n0 < max(wh, 1):
                return dict(error=f"dormer {n_d}: courses={n0} is lower than its window ({wh} bricks)")
            c_r = None
            for n_ in ([n0] if fixed else range(n0, n0 + 4)):
                L_d = L_f + 3 * n_
                c_r = next((c for c in range(c_f + 1, len(cs)) if cs[c]["level"] == L_d + 3), None)
                if c_r is not None:
                    break
            if c_r is None:
                return dict(error=f"dormer {n_d}: no course of the roof runs on at level {L_f + 3 * n0 + 3} behind "
                                  f"a dormer {n0} bricks high standing at level {L_f} - the roof is too low there "
                                  "(a dormer lower down, a lower window, or courses=)")
            hrow = cs[c_r]["a"] if side == 0 else cs[c_r]["b"]
            for c in range(c_f + 1, c_r):
                cut.setdefault((c, side), set()).update(range(du0, du1 + 1))
            held_extra.setdefault((c_r, side), set()).update(range(du0, du1 + 1))
            try:
                dcol = s._color(d_.get("color") or gable_color or color)
                rcol = s._color(d_.get("roof_color") or color)
                wcol = s._color(d_.get("window_color") or "White")
            except Exception as e:
                return dict(error=f"dormer {n_d}: unknown colour: {e}")
            try:
                dp = int(round(float(d_.get("pitch", 45))))
            except (TypeError, ValueError):
                dp = 0
            if dp not in PITCH:
                return dict(error=f"dormer {n_d}: pitch is one of {sorted(PITCH)}")
            dorm.append(dict(n=n_d, side=side, du0=du0, du1=du1, F=F, hrow=hrow, c_f=c_f, c_r=c_r, L_f=L_f, L_d=L_d,
                             courses=n_, win=win, ww=ww, wh=wh, glass=glass, dcol=dcol, rcol=rcol, wcol=wcol, dp=dp,
                             bricks=d_.get("bricks", "plain")))
        # ---- the main roof
        gable = None
        if gcol is not None:
            tex = TEXTURES.get(gable_bricks) if gable_bricks != "plain" else None
            if tex:
                tl = {L: p for L, p in tex.items() if ctx.has(p, gcol)}
                gtab = {**{L: p for L, p in BRICK_1XN.items() if L in (1, 3)}, **tl}
                glens = ctx._short(sorted(gtab, reverse=True))
                if not tl:
                    notes.append(f"no {gable_bricks} brick comes in {gable_color}: the gables were laid plain")
            else:
                gtab = BRICK_1XN
                glens = ctx.made(BRICK_1XN, gcol) or ctx._short(sorted(BRICK_1XN, reverse=True))
                tl = {}

            def left_open(uu, vv, L_):
                c_ = ax.cell(uu, vv)
                if any(a_ <= c_[0] <= b_ and c2 <= c_[1] <= d2 and L_ >= lo_ and L_ + 3 <= hi_
                       for a_, b_, c2, d2, lo_, hi_ in leave_):
                    return True
                return any(hu0 <= uu <= hu1 and hv0 <= vv <= hv1 for hu0, hu1, hv0, hv1 in holes)

            gable = dict(color=gcol, tab=gtab, lens=glens, tex=set(tl) if tl else None,
                         ends=(u0, u1) if u1 > u0 else (u0,), v0=v0, v1=v1, left_open=left_open)
        r = gable_pieces(ctx, ax, col, cs, top3, U0, n_u, todo, cut=cut, held_extra=held_extra, gable=gable,
                         marks=gable_marks)
        if r.get("error"):
            return r
        rows_, ridge_kind, top, lens_used, unheld = r["rows"], r["ridge"], r["top"], r["lens_used"], r["unheld"]
        # ---- the dormers: cheeks, front and window, the brick the roof behind stands on, and their own roofs
        for d in dorm:
            start = len(todo)
            side, du0, du1, F, hrow = d["side"], d["du0"], d["du1"], d["F"], d["hrow"]
            dcol, L_f, L_d = d["dcol"], d["L_f"], d["L_d"]
            tex = TEXTURES.get(d["bricks"]) if d["bricks"] != "plain" else None
            tl = {L: p for L, p in (tex or {}).items() if ctx.has(p, dcol)}
            wtab = {**BRICK_1XN, **tl}
            wl = sorted(set(ctx.made_any(BRICK_1XN, dcol) or BRICK_1XN) | set(tl), reverse=True)

            def lay(n_, s0_, below_):
                if tl:
                    return _seq(n_, wl, s0_, below_, None, False, plain_cost=0.6, textured=set(tl))
                return runs(n_, wl, below_, s0_)

            r_lo, r_hi = (F, hrow) if side == 0 else (hrow, F)
            below_c = {du0: set(), du1: set()}
            below_f = set()
            win_at = du0 + 1 + ((du1 - du0 - 1) - d["ww"]) // 2
            for k_ in range(d["courses"]):
                L_ = L_f + 3 * k_
                for uu in (du0, du1):                    # the cheeks, from the front back under the header
                    seq_ = lay(r_hi - r_lo + 1, r_lo, below_c[uu]) or []
                    for off, L in seq_:
                        todo.append((wtab[L], dcol, ax.cell(uu, r_lo + off), L_, ax.t_gable))
                    below_c[uu] = {r_lo + off for off, L in seq_} | {r_lo + off + L for off, L in seq_}
                gone = set(range(win_at, win_at + d["ww"])) if k_ < d["wh"] else set()
                jn = set()
                for s0_, s1_ in _segs(du0 + 1, du1 - 1, gone):   # the front, round the window
                    seq_ = lay(s1_ - s0_ + 1, s0_, below_f) or []
                    for off, L in seq_:
                        todo.append((wtab[L], dcol, ax.cell(s0_ + off, F), L_, ax.t_ridge))
                    jn |= {s0_ + off for off, L in seq_} | {s0_ + off + L for off, L in seq_}
                below_f = jn
            win_i = None
            if d["win"]:
                win_i = len(todo)
                todo.append((d["win"], d["wcol"], ax.cell(win_at, F), L_f, ax.t_low if side == 0 else ax.t_high))
                gc_ = s._color("Trans_Clear")
                todo.append((d["glass"], gc_, win_i))               # where the frame is
            head_i = len(todo)
            hl = ctx.made_any(BRICK_1XN, dcol) or sorted(BRICK_1XN, reverse=True)
            for off, L in runs(du1 - du0 + 1, hl, set(), du0) or []:
                todo.append((BRICK_1XN[L], dcol, ax.cell(du0 + off, hrow), L_d, ax.t_ridge))
            head_n = len(todo) - head_i
            # its own roof: the ridge square to the main one, from a cell over the front back to the header
            dax = _Ax(not along_x)
            if side == 0:
                dU0, dn = F - 1, (hrow - 1) - (F - 1) + 1
            else:
                dU0, dn = hrow + 1, (F + 1) - (hrow + 1) + 1
            dcs, dtop3, _ = skeleton(du0, du1, L_d, [d["dp"]])
            dg = dict(color=dcol, tab=wtab, lens=wl, tex=set(tl) or None, ends=(F,), v0=du0, v1=du1,
                      left_open=lambda uu, vv, L_: False)
            roof_i = len(todo)
            rr = gable_pieces(ctx, dax, d["rcol"], dcs, dtop3, dU0, dn, todo, gable=dg)
            if rr.get("error"):
                return dict(error=f"dormer {d['n']}'s roof: {rr['error']}")
            d.update(ids_at=(start, len(todo)), win_i=win_i, head_at=(head_i, head_n), roof_at=roof_i, top=rr["top"],
                     roof_ridge=rr["ridge"], cells=[ax.cell(du0, r_lo), ax.cell(du1, r_hi)])
        # ---- the chimneys: a stack from `from` up through the opening, a cap, pots
        chim = []
        for (hu0, hu1, hv0, hv1), c_ in chs:
            start = len(todo)
            try:
                ccol = s._color(c_.get("color") or "Dark_Bluish_Grey")
                capc = s._color(c_.get("cap_color") or c_.get("color") or "Dark_Bluish_Grey")
                potc = s._color(c_.get("pot_color") or "Reddish_Brown")
                frm = float(c_.get("from", level))
                above = float(c_.get("above", 6))
                pots = int(c_.get("pots", 1 if min(hu1 - hu0, hv1 - hv0) == 0 and max(hu1 - hu0, hv1 - hv0) == 0
                                  else 2))
            except Exception as e:
                return dict(error=f"chimney: {e}")
            frm = int(frm) if frm.is_integer() else frm
            prof = _profile(cs, top3, r["ridge_top"], hv0, hv1)
            n_c = max(1, int(math.ceil(((prof if prof is not None else frm) + above - frm) / 3 - 1e-9)))
            bi0, bi1, bk0, bk1 = _box(c_, "a chimney")
            W, D = bi1 - bi0 + 1, bk1 - bk0 + 1
            tex = TEXTURES.get(c_.get("bricks", "plain")) if c_.get("bricks", "plain") != "plain" else None
            tl = {L: p for L, p in (tex or {}).items() if ctx.has(p, ccol)}
            ctab = {**BRICK_1XN, **tl}
            cl = sorted(set(ctx.made_any(BRICK_1XN, ccol) or BRICK_1XN) | set(tl), reverse=True)
            for kc in range(n_c):
                L_ = frm + 3 * kc
                lines_ = ([(bk, bi0, W, 0) for bk in range(bk0, bk1 + 1)] if kc % 2 == 0 else
                          [(bi, bk0, D, 90) for bi in range(bi0, bi1 + 1)])
                for fixed_, s0_, n_, turn in lines_:
                    seq_ = (_seq(n_, cl, s0_, set(), None, False, plain_cost=0.6, textured=set(tl)) if tl
                            else runs(n_, cl, set(), s0_)) or []
                    for off, L in seq_:
                        todo.append((ctab[L], ccol, [s0_ + off, fixed_] if turn == 0 else [fixed_, s0_ + off], L_,
                                     turn))
            T = frm + 3 * n_c
            for part, (di, dk), turn in _cover(W, D):
                todo.append((part, capc, [bi0 + di, bk0 + dk], T, turn))
            pots = max(0, min(pots, max(W, D)))
            if W >= D:
                pc = [[bi0 + (W - pots) // 2 + j, bk0 + (D - 1) // 2] for j in range(pots)]
            else:
                pc = [[bi0 + (W - 1) // 2, bk0 + (D - pots) // 2 + j] for j in range(pots)]
            for p_ in pc:
                todo.append((POT, potc, p_, T + 1, 0))
            chim.append(dict(at=(start, len(todo)), cells=[[bi0, bk0], [bi1, bk1]], frm=frm, top=T + 1 + 3 * bool(pc),
                             roof_there=prof, courses=n_c))
    by_part = {}
    for name, *_ in todo:
        by_part[name] = by_part.get(name, 0) + 1
    out = dict(parts=len(todo), by_part=by_part, ridge=ridge_kind, ridge_runs_along="x" if along_x else "z",
               top_level=top, courses=rows_)
    short = {str(q): sorted(L) for q, L in lens_used.items()
             if any(x not in L for x in PITCH[q]["parts"] if not longest or x <= longest)}
    if short:
        out["slope_lengths_in_this_colour"] = short if len(short) > 1 or len(lens_used) > 1 else next(iter(short.values()))
    if len(pitches) > 1 or pitches != [45]:
        out["pitches"] = [r_["pitch"] for r_ in rows_ if "pitch" in r_]
    if notes:
        out["note"] = "; ".join(notes)
    if steeper:
        out["steeper_near_the_ridge"] = (f"courses {', '.join(str(x + 1) for x in steeper)} were laid steeper than "
                                         "asked: what was left across was too narrow for a course of that pitch "
                                         "(18 degrees needs 8 cells, 33 needs 6, 45 needs 4)")
    poses = []
    for item in todo:
        if len(item) == 3:                                   # placed exactly as another (a window's glass)
            name, cl, ref = item
            poses.append((name, cl, poses[ref][2].copy()))
            continue
        name, cl, cel, lv, turn = item
        g = M._grid(name, str(cl), cel, lv, turn, 0, model, True, probe=False)
        if g.get("error"):
            return dict(error=f"{name}: {g['error']}")
        m_ = np.eye(4)
        m_[:3, :3], m_[:3, 3] = g["R"], g["at"]
        poses.append((name, cl, m_))
    rev0 = s.rev
    s._snapshot()
    ids = [s._add_raw(name + ".dat", cl, m_, model or None, step or None) for name, cl, m_ in poses]
    out["ids"] = ids                    # every one: a script steps them (first and last of 366 lost 270)
    if gable_marks:
        # (the town square's clock: "no way to address them, so I filled the gables myself" - round 32)
        g_out = {}
        for k_, uu, L_, v_a, v_b in gable_marks:
            key_ = f"{'i' if along_x else 'k'}={uu}"
            g_out.setdefault(key_, {}).setdefault(L_, []).append(
                dict(id=ids[k_], part=todo[k_][0], cells=[ax.cell(uu, v_a), ax.cell(uu, v_b)]))
        out["gables"] = {e_: [dict(level=L_, bricks=rows[L_]) for L_ in sorted(rows)] for e_, rows in g_out.items()}
        if leave_:
            out["gables_left_open"] = [dict(cells=[[a_, c2], [b_, d2]], levels=[lo_, hi_])
                                       for a_, b_, c2, d2, lo_, hi_ in leave_]
    if not hip:
        if ops:
            out["openings"] = [dict(cells=[ax.cell(hu0, hv0), ax.cell(hu1, hv1)], roof_there=_profile(
                cs, top3, r["ridge_top"], hv0, hv1)) for hu0, hu1, hv0, hv1 in ops]
        if chim:
            out["chimneys"] = [dict(cells=c_["cells"], **{"from": c_["frm"]}, courses=c_["courses"],
                                    roof_there=c_["roof_there"], top_level=c_["top"],
                                    ids=ids[c_["at"][0]:c_["at"][1]]) for c_ in chim]
        if dorm:
            out["dormers"] = [dict(cells=d["cells"], faces=ax.face(d["side"]), stands_at=d["L_f"],
                                   on=("the wall's top" if d["c_f"] < 0 else f"the studs of course {d['c_f'] + 1}"),
                                   walls_top=d["L_d"], courses=d["courses"], top_level=d["top"], window=d["win"] or None,
                                   window_id=ids[d["win_i"]] if d["win_i"] is not None else None,
                                   glass_id=ids[d["win_i"] + 1] if d["win_i"] is not None else None,
                                   roof_behind_stands_on=ids[d["head_at"][0]:d["head_at"][0] + d["head_at"][1]],
                                   roof_behind_from_level=d["L_d"] + 3, its_roof=d["roof_ridge"],
                                   ids=ids[d["ids_at"][0]:d["ids_at"][1]]) for d in dorm]
            # (a dormitory's builder put glass into every dormer window and heard "filled already": round 35)
            out["dormers_what"] = "each with its window frame and the glass in it (window_id, glass_id): nothing to add"
    if unheld and not dry_run:
        # (by what is in the model now, not by the roof's own plan alone: a slope a row of bricks laid under it
        # beforehand holds is held - a campus tower's builder laid the row and still heard "unheld", round 35)
        mine_ = set(ids)
        still_ = []
        for k_ in unheld:
            try:
                j_ = s.verdict([ids[k_]], model or None).get("joined") or {}
            except Exception:
                j_ = {}
            if not any(str(o_).split(".")[0] not in mine_ for o_ in j_):
                still_.append(k_)
        unheld = still_
    if unheld:
        out["unheld"] = dict(parts=[dict(part=todo[k_][0], cell=todo[k_][2], level=todo[k_][3]) for k_ in unheld],
                             **({} if dry_run else {"ids": [ids[k_] for k_ in unheld]}),
                             what="slopes over an opening with nothing under them - it is wider than a slope can "
                                  "reach across from the studs either side (make it narrower, or longest= larger)")
    chk = s.check(model or None)
    mine = set(ids)
    cols_ = [c_ for c_ in chk.get("collisions", []) if c_["a"].split(".")[0] in mine or c_["b"].split(".")[0] in mine]
    out["pieces"] = chk.get("pieces")
    out["collisions"] = [dict(a=c_["a"], b=c_["b"], depth=c_.get("depth")) for c_ in cols_[:20]]
    if not hip and (chim or dorm):
        # a stack or a dormer joined to nothing: in a piece of its own, apart from the model's main one
        loose = [{str(x).split(" ")[0].split(".")[0] for x in p_} for p_ in (chk.get("loose") or [])]
        for what_, rows_d, key_ in (("chimneys", chim, "at"), ("dormers", dorm, "ids_at")):
            for e_, d_ in zip(out.get(what_, []), rows_d):
                own = set(ids[d_[key_][0]:d_[key_][1]])
                if any(own & p_ for p_ in loose):
                    e_["joined_to_nothing"] = (
                        "it stands on nothing where it starts (level " + str(e_.get("from", e_.get("stands_at"))) +
                        "): stand it on a wall, an attic floor or the ground (from=)" if what_ == "chimneys" else
                        "it is not joined to the roof or the walls")
    if dry_run:
        # (laid on trial and taken back, so that what it would run into is said: a farm's dry run came back
        # clean, and the gable bricks went 8 LDU into the hayloft's frame when the roof was laid)
        if s.rev != rev0:
            s.undo()
            if s._redo:
                s._redo.pop()
        out.pop("ids", None)
        nm_of = {i_: poses[k_][0] for k_, i_ in enumerate(ids)}
        out["would_collide"] = [
            dict(roof_part=nm_of.get(c_["a"].split(".")[0]) or nm_of.get(c_["b"].split(".")[0]),
                 with_=c_["b"] if c_["a"].split(".")[0] in mine else c_["a"], depth=c_.get("depth"))
            for c_ in out.pop("collisions")]
        for w_ in out["would_collide"]:
            w_["with"] = w_.pop("with_")
        out["dry_run"] = ("nothing was placed: the roof was laid on trial, what it would run into looked for "
                          "(`would_collide`), and taken back")
    out["rev"] = s.rev
    return out


# a hip roof's corner pieces by pitch: double convex slopes as deep as the pitch's slopes, high at their -x +z
# corner (their two slopes face +x and -z at turn 0, as 3045's does); 18-degree slopes have none
HIP_CORNER = {33: "3675", 45: "3045", 65: "78886", 75: "3685"}
SPIRE75 = "3688"                                    # 75-degree 2 x 2 x 2 quadruple convex: a point, sloped four ways


def _hip(ctx, ax, col, color, gcol, todo, U0, n_u, a0, b0, level, pitches, notes) -> dict:
    """A hip roof: slopes on all four sides, each course its slopes' depth less one in all round, a double convex
    corner piece at each corner (3045 at 45 degrees, 3675 at 33, 3685 at 75, 78886 at 65); it ends in a ridge
    capped at both ends with 1 x 2 triple slopes (3048b), or on a square in a point (a pyramid; after 75-degree
    courses on 2 x 2, the quadruple slope 3688). A course too deep for what is left is laid at 45 degrees."""
    if any(p_ not in HIP_CORNER for p_ in pitches):
        return dict(error="a hip roof is laid in 45-degree slopes (pitch=45) - or 33, 65 or 75, or a list of them "
                          "from the eaves up: 18-degree slopes have no corner piece")
    for part in [HIP_CORNER[p_] for p_ in sorted(set(pitches))] + ["3048b"]:
        if not ctx.has(part, col):
            # (with the pitches whose corners are made in it: a tower's builder dry-ran 75 and 45 in turn for a
            # spire in Sand_Green after 65 was refused - round 35)
            ok_ = [p_ for p_ in sorted(HIP_CORNER) if ctx.has(HIP_CORNER[p_], col)] if part != "3048b" else []
            return dict(error=f"a hip roof needs {part} ({'its ridge ends' if part == '3048b' else 'its corners'}), "
                              f"which was not made in {color}" +
                              (f" - in {color} the corners of pitch {', '.join(map(str, ok_))} are made"
                               if ok_ else (f" - no hip corner is made in {color}" if part != "3048b" else "")))
    cell = ax.cell
    # which way each piece looks, by its turn: a slope's low edge -z at 0, -x at 90, +z at 180, +x at 270;
    # a corner's two slopes +x and -z at 0 (then turned with it); 3048b's end slope as a slope's low edge
    face = {(-1, 0): 90, (1, 0): 270, (0, -1): 0, (0, 1): 180}           # (dx, dz) -> turn
    d_of = (lambda du, dv: (du, dv)) if ax.along_x else (lambda du, dv: (dv, du))
    corner_turn = {((1, 0), (0, -1)): 0, ((-1, 0), (0, -1)): 90, ((-1, 0), (0, 1)): 180, ((1, 0), (0, 1)): 270}
    ul, uh, a, b = U0, U0 + n_u - 1, a0, b0
    lv = level
    rows_, lens_used, steeper = [], {}, []
    below_ = [set(), set(), set(), set()]
    c, last_p = 0, 45
    while b - a + 1 >= 4 and uh - ul + 1 >= 4:
        asked = pitches[min(c, len(pitches) - 1)]
        p_ = asked if 2 * PITCH[asked]["depth"] <= min(b - a + 1, uh - ul + 1) else 45
        if p_ != asked:
            steeper.append(c)
        d_, rise, tab = PITCH[p_]["depth"], PITCH[p_]["rise"], PITCH[p_]["parts"]
        lens = ctx.lens(tab, col)
        lens_used[p_] = lens
        for du, dv, cu, cv in ((-1, -1, ul, a), (-1, 1, ul, b - d_ + 1), (1, -1, uh - d_ + 1, a),
                               (1, 1, uh - d_ + 1, b - d_ + 1)):
            ex, ez = d_of(du, 0), d_of(0, dv)
            t_ = corner_turn[(ex, ez) if ex[0] != 0 else (ez, ex)]
            todo.append((HIP_CORNER[p_], col, cell(cu, cv), lv, t_))
        txt = []
        for side, (n_, st_, anchor, along_u, dvec) in enumerate((
                (uh - ul + 1 - 2 * d_, ul + d_, a, True, (0, -1)),
                (uh - ul + 1 - 2 * d_, ul + d_, b - d_ + 1, True, (0, 1)),
                (b - a + 1 - 2 * d_, a + d_, ul, False, (-1, 0)),
                (b - a + 1 - 2 * d_, a + d_, uh - d_ + 1, False, (1, 0)))):
            if n_ <= 0:
                continue
            seq = runs(n_, lens, below_[side], st_)
            if seq is None:
                return dict(error=f"no {p_}-degree slope of a length that fits comes in this colour")
            t_ = face[d_of(*dvec)]
            for off, L in seq:
                todo.append((tab[L], col, cell(st_ + off, anchor) if along_u else cell(anchor, st_ + off), lv, t_))
            below_[side] = {st_ + off for off, L in seq} | {st_ + off + L for off, L in seq}
            txt.append(" ".join(str(L) for _, L in seq))
        rows_.append(dict(level=lv, pitch=p_, rows_across=[a, b], along=[ul, uh], sides=txt))
        lv += rise
        ul, uh, a, b = ul + d_ - 1, uh - d_ + 1, a + d_ - 1, b - d_ + 1
        c += 1
        last_p = p_
    if c == 0:
        return dict(error="too small: a hip roof needs at least four cells each way, eaves included")
    if last_p == 75 and b - a == 1 and uh - ul == 1 and ctx.has(SPIRE75, col):
        todo.append((SPIRE75, col, cell(ul, a), lv, 0))
        ridge_kind = "a point: a 75-degree quadruple slope (3688)"
        rows_.append(dict(level=lv, rows_across=[a, b], along=[ul, uh], ridge=ridge_kind))
        ridge_top = 6
    elif b - a == 1 and uh - ul >= 1:
        # the last course: a ridge of double slopes along the middle, capped at each end with a triple slope
        todo.append(("3048b", col, cell(ul, a), lv, face[d_of(-1, 0)]))
        todo.append(("3048b", col, cell(uh, a), lv, face[d_of(1, 0)]))
        mid_ = uh - ul - 1
        ridge_kind = "a point: two triple slopes back to back (a pyramid)"
        if mid_ > 0:
            # between the caps: double slopes of 45 degrees - or, not made in the colour, of 33, or plates
            plates_ = {4: "3020", 3: "3021", 2: "3022"}
            seq, rtab = None, None
            for rtab, what_ in ((RIDGE45, "a ridge of double slopes, a triple slope at each end"),
                                (RIDGES[33][0], "a ridge of 33-degree double slopes (no 45-degree one is made "
                                                "in this colour), a triple slope at each end"),
                                (plates_, "a flat ridge of 2 x N plates (no double slope is made in this "
                                          "colour), a triple slope at each end")):
                rl = ctx.made(rtab, col)
                seq = runs(mid_, rl, set(), ul + 1) if rl else None
                if seq is not None:
                    break
            if seq is None:
                return dict(error=f"nothing to close the ridge comes in {color} in a length that fits")
            for off, L in seq:
                todo.append((rtab[L], col, cell(ul + 1 + off, a), lv, ax.t_ridge))
            ridge_kind = what_
        rows_.append(dict(level=lv, rows_across=[a, b], along=[ul, uh], ridge=ridge_kind))
        ridge_top = 3
    else:
        # three cells left one way or both: closed flat with plates
        for uu in range(ul, uh + 1, 2):
            w_ = 2 if uh - uu >= 1 else 1
            todo.append(("3021" if (w_ == 2 and b - a == 2) else ("3623" if w_ == 1 else "3021"), col,
                         cell(uu, a), lv, ax.t_flat))
        ridge_kind = "flat on top: three cells were left across - a cell more or less makes a ridge"
        rows_.append(dict(level=lv, rows_across=[a, b], along=[ul, uh], ridge="plates"))
        ridge_top = 1
    top = lv + ridge_top
    top = int(top) if float(top).is_integer() else round(float(top), 2)
    if gcol is not None:
        notes.append("a hip roof has no gables: gable_color was not used")
    return dict(rows=rows_, ridge=ridge_kind, top=top, lens_used=lens_used, steeper=steeper)
