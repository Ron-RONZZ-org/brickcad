"""cladding(): tiles and plates fixed to the face of a wall on their side (SNOT - studs not on top), in bands along
its courses or as a flush panel - what the official modular buildings do with 100 to 300 of their parts (sills,
string courses, a frieze of round plates, a smooth rendered storey, window surrounds), and what the designs made
here hardly did (sideways 0.4 to 1.8 % of their parts against the modulars' 3.6 to 19.5 %).

How a band is held. Studs on the side of the bricks of one course: the wall's own 1 x N bricks there give way to
bricks with studs on one side, facing out (87087, 11211, 30414 - "anchors"), a brick of another length is split
into them, a brick half in the band split at the band's end (the half outside stays a plain brick of the wall's
kind). A side stud stands 10 LDU under the top of its brick, so the band's row covers the top 20 LDU of its course
and the course's lowest 4 LDU show under it; each part of the band lies with its underside on the face over the
studs, its top looking out, 8 LDU out (depth=2: a plate under it, 16 LDU out). Courses a band is laid on every
course stand as rows with a 4 LDU reveal between them - boards, a rusticated base.

How a panel is held (rows > 1). Rows of 20 LDU up from the row of an anchored course: plates against the face,
tiles over them, the long plates of one layer across those of the other so the two layers hold as one, and every
course whose row meets a row of the panel's (every fifth one in plain bricks, 120 LDU = 6 rows) anchored too. A
cell of the panel with no wall behind it - a window, a door, an opening - is left open, so the panel frames it.

The face: the wall's line of cells (one row thick - the row on the face's side of a thicker wall) and the side
the parts go on, "-z", "+z", "-x" or "+x" - as wall(cells=..., snot=[{"face": ...}]) has them. Everything is
worked out in the model's own grid (place_on_grid's cells and levels) and laid as one change (one undo)."""
from __future__ import annotations

import collections
import random

import numpy as np

from .ldraw import norm_name
from .scene import PLATES, TILES, _BAND_WIDTHS, _area, _cat, _colour_name, _made, _part_counts, _pick, _report, \
    _slab_layout, _weights

ANCHOR = {1: "87087", 2: "11211", 4: "30414"}           # 1 x N bricks with studs on one long side (local -z)
SIDE_LEN = {v: k for k, v in ANCHOR.items()}
PLAIN = {1: "3005", 2: "3004", 3: "3622", 4: "3010", 6: "3009", 8: "3008"}
# the 1 x N bricks of a wall a band may take the place of, by number: their length and the family the pieces of
# one split go on in outside the band
WALL_BRICKS = {"3005": (1, "plain"), "3004": (2, "plain"), "3622": (3, "plain"), "3010": (4, "plain"),
               "3009": (6, "plain"), "3008": (8, "plain"), "6111": (10, "plain"), "6112": (12, "plain"),
               "2465": (16, "plain"), "3065": (2, "plain"), "3066": (4, "plain"), "3067": (6, "plain"),
               "98283": (2, "masonry"), "15533": (4, "masonry"), "30136": (2, "logs"), "30137": (4, "logs")}
FAMILY = {"plain": PLAIN, "masonry": {2: "98283", 4: "15533", 1: "3005"}, "logs": {2: "30136", 4: "30137", 1: "3005"}}
# the 2 x N bricks of a wall two thick (wall(thick=2)), by number: their length. A band takes the face's row of one
# as of a 1 x N brick, and a plain 1 x N brick goes in the row behind - as wall(snot=) lays a wall two thick (a
# bank's frieze, two thick, could not be clad: round 33's D #3)
WALL_BRICKS2 = {"3003": 2, "3002": 3, "3001": 4, "2456": 6, "44237": 6, "3007": 8, "3006": 10}
# what a band is made of: a part by its length (cells along the wall)
BAND = {"tile": {1: "3070b", 2: "3069b", 3: "63864", 4: "2431", 6: "6636", 8: "4162"},
        "plate": {1: "3024", 2: "3023b", 3: "3623", 4: "3710", 6: "3666", 8: "3460"},
        "round": {1: "4073"},                  # Plate 1 x 1 Round: a frieze of dots, rivets, lamps
        "round_tile": {1: "98138"},            # Tile 1 x 1 Round
        "grille": {2: "2412b", 1: "3070b"}}    # Tile 1 x 2 Grille (an odd cell a 1 x 1 tile)
UNDER = BAND["plate"]                          # depth=2: the plates under a band
_UP = np.array([0.0, -1.0, 0.0])               # LDraw: up is -y


class Face:
    """A wall's face in the model's grid: the line of cells (along x or z), the cells from t0 to t1, the plane and
    which way is out."""

    def __init__(self, cells, face):
        (i0, k0), (i1, k1) = [[int(v) for v in c] for c in cells]
        f = str(face).strip().lower()
        if f not in ("-z", "+z", "-x", "+x"):
            raise ValueError('face is "-z", "+z", "-x" or "+x": the side of the wall the parts go on')
        self.face = f
        if f in ("-z", "+z"):
            self.ax, self.t0, self.t1 = "x", min(i0, i1), max(i0, i1)
            self.row = min(k0, k1) if f == "-z" else max(k0, k1)
            self.n = np.array([0.0, 0.0, -1.0 if f == "-z" else 1.0])
            self.a = np.array([1.0, 0.0, 0.0])
            self.plane = 20.0 * self.row + (0.0 if f == "-z" else 20.0)
            self.thick = abs(k1 - k0) + 1
        else:
            self.ax, self.t0, self.t1 = "z", min(k0, k1), max(k0, k1)
            self.row = min(i0, i1) if f == "-x" else max(i0, i1)
            self.n = np.array([-1.0 if f == "-x" else 1.0, 0.0, 0.0])
            self.a = np.array([0.0, 0.0, 1.0])
            self.plane = 20.0 * self.row + (0.0 if f == "-x" else 20.0)
            self.thick = abs(i1 - i0) + 1

    def point(self, t: float, h: float, out: float = 0.0) -> np.ndarray:
        """The point t cells along the line (from cell 0's start), h LDU above level 0, `out` LDU off the face."""
        p = np.zeros(3)
        if self.ax == "x":
            p[0], p[2] = 20.0 * t, self.plane
        else:
            p[2], p[0] = 20.0 * t, self.plane
        p[1] = -h
        return p + self.n * out

    def cell(self, t: int) -> list[int]:
        return [t, self.row] if self.ax == "x" else [self.row, t]

    def brick_rot(self) -> np.ndarray:
        """A 1 x N brick along the line, its studs on the side (local -z) looking out."""
        R = np.zeros((3, 3))
        R[:, 1] = [0.0, 1.0, 0.0]
        R[:, 2] = -self.n
        R[:, 0] = np.cross(R[:, 1], R[:, 2])
        return R

    def lying_rot(self, long_up: bool) -> np.ndarray:
        """A plate or tile on its back against the face, its top looking out: its long side (local x) along the
        line, or up the wall."""
        R = np.zeros((3, 3))
        R[:, 1] = -self.n                                    # local -y (its top) out
        R[:, 0] = _UP if long_up else self.a
        R[:, 2] = np.cross(R[:, 0], R[:, 1])
        return R


def _split(n: int, lens) -> list[int]:
    """n cells in pieces of the given lengths, longest first ([] if they cannot)."""
    lens = sorted(lens, reverse=True)
    best = {0: []}
    for x in range(1, n + 1):
        for ln in lens:
            if ln <= x and (x - ln) in best:
                cand = best[x - ln] + [ln]
                if x not in best or len(cand) < len(best[x]):
                    best[x] = cand
    return sorted(best.get(n, []), reverse=True)


def _studs_between(s, F: Face, parts, L: int) -> set:
    """Where a stud standing between two cells of the line (a 30044 window's one stud, the jumper's over it) comes up
    under the course at level L: {t} - a seam between cells t-1 and t there runs into it (a brick across takes it
    in its hollow underside)."""
    from .session import _what
    scope = s.doc().scope
    out = set()
    for r, num, lo, hi in parts:
        if abs(-lo[1] - 8.0 * L) > 6.0:                # (its top, its studs on it, at the course's bottom)
            continue
        R_, P_ = np.asarray(r.m, float)[:3, :3], np.asarray(r.m, float)[:3, 3]
        for c_ in s.an.cdb.of(r.name, scope) or []:
            if not c_.male or _what(c_) != "stud":
                continue
            if float((R_ @ np.asarray(c_.axis, float))[1]) > -0.9:
                continue
            b_ = R_ @ (np.asarray(c_.origin, float) + np.asarray(c_.axis, float) * c_.s0) + P_
            if abs(-float(b_[1]) - 8.0 * L) > 0.4:
                continue
            u = float(b_[0] if F.ax == "x" else b_[2]) / 20.0
            w = float(b_[2] if F.ax == "x" else b_[0]) / 20.0
            if abs(u - round(u)) < 0.03 and abs(w - 0.5 - F.row) < 0.03:
                out.add(int(round(u)))
    return out


def _order_avoiding(sp: list, ta: int, bad: set) -> list:
    """The order of a run's pieces (from cell ta) whose seams fall on fewest of `bad`, the order given if no
    other does better."""
    import itertools
    best = None
    for perm in sorted(set(itertools.permutations(sp)), key=lambda q: q != tuple(sp)):
        t, hits = ta, 0
        for k in perm[:-1]:
            t += k
            hits += t in bad
        if best is None or hits < best[0]:
            best = (hits, list(perm))
    return best[1]


def _runs(ts) -> list[tuple[int, int]]:
    ts = sorted(set(ts))
    out, s0 = [], None
    for j, t in enumerate(ts):
        if s0 is None:
            s0 = t
        if j + 1 == len(ts) or ts[j + 1] != t + 1:
            out.append((s0, t))
            s0 = None
    return out


def _cover(t0: int, t1: int, lens, avoid=frozenset()) -> list[tuple[int, int]]:
    """Cells t0..t1 in pieces of the given lengths: fewest, seams off `avoid` (the seams of the layer under).
    [(start, length)]"""
    n = t1 - t0 + 1
    inf = float("inf")
    f = [0.0] + [inf] * n
    ch = [0] * (n + 1)
    for x in range(1, n + 1):
        for ln in lens:
            if ln > x or f[x - ln] == inf:
                continue
            st = t0 + x - ln
            c = f[x - ln] + 1.0 + (0.6 if st > t0 and st in avoid else 0.0)
            if c < f[x] - 1e-9:
                f[x], ch[x] = c, ln
    if f[n] == inf:
        return []
    out, x = [], n
    while x > 0:
        out.append((t0 + x - ch[x], ch[x]))
        x -= ch[x]
    return out[::-1]


def _wall_parts(s, model, F: Face, lv0: int, lv1: int):
    """The parts placed in the model right in the face's line between levels lv0 and lv1: [(ref, part number,
    world box lo, hi)]. Submodels placed there are left out (their parts are their own model's)."""
    mdl = s.model(model)
    scope = s.doc().scope
    out = []
    lo_t, hi_t = 20.0 * F.t0 - 160.0, 20.0 * (F.t1 + 1) + 160.0
    for r in mdl.refs:
        if not isinstance(r.name, str) or norm_name(r.name) in s.models:
            continue
        fl = scope.flat(r.name) or s.lib.flat(r.name)
        if fl is None or not len(fl.tris):
            continue
        lo, hi = fl.extent(r.m)
        y0, y1 = -hi[1], -lo[1]                                 # heights (LDU above level 0)
        if y1 < 8.0 * lv0 - 1 or y0 > 8.0 * lv1 + 1:
            continue
        if F.ax == "x":
            al0, al1, ac0, ac1 = lo[0], hi[0], lo[2], hi[2]
        else:
            al0, al1, ac0, ac1 = lo[2], hi[2], lo[0], hi[0]
        if al1 < lo_t or al0 > hi_t:
            continue
        c0, c1 = 20.0 * F.row, 20.0 * F.row + 20.0
        if ac1 < c0 + 1.0 or ac0 > c1 - 1.0:                    # not in the face's row of cells
            continue
        out.append((r, str(r.name).lower().removesuffix(".dat"), lo, hi))
    return out


def _courses(F: Face, parts, lv0: int, lv1: int):
    """The brick courses of the face's line between lv0 and lv1: {bottom level: [(ref, number, length, first cell,
    kind)]} - kind "wall" (a 1 x N brick a band may take), "wall2" (a 2 x N brick, its other row behind the face's),
    "anchor" (studs on the side, already looking out), "anchor_turned" (studs on the side, looking another way)."""
    out = {}
    for r, num, lo, hi in parts:
        info = WALL_BRICKS.get(num)
        side = SIDE_LEN.get(num)
        two = WALL_BRICKS2.get(num)
        if info is None and side is None and two is None:
            continue
        bot = -hi[1]
        L = bot / 8.0
        if abs(L - round(L)) > 0.05:
            continue
        L = int(round(L))
        if not (lv0 <= L and L + 3 <= lv1):
            continue
        if F.ax == "x":
            al0, al1, ac0, ac1 = lo[0], hi[0], lo[2], hi[2]
        else:
            al0, al1, ac0, ac1 = lo[2], hi[2], lo[0], hi[0]
        n = info[0] if info else side or two
        R = np.asarray(r.m, float)[:3, :3]
        if n > 1 and not (two == 2) and abs(float((R @ np.array([1.0, 0.0, 0.0])) @ F.a)) < 0.9:
            continue                        # (a brick across the line: the corner of the wall round the corner)
        if two:
            if abs((al1 - al0) - 20.0 * n) > 1.0 or abs((ac1 - ac0) - 40.0) > 1.0:
                continue
            # (its other row behind the face's, in the wall - not standing out in front of the face)
            other = 1 if abs(ac0 - 20.0 * F.row) < 1.0 else -1 if abs(ac1 - 20.0 * F.row - 20.0) < 1.0 else 0
            if other == 0 or other != -int(round(float(F.n @ (np.array([0.0, 0.0, 1.0]) if F.ax == "x"
                                                               else np.array([1.0, 0.0, 0.0]))))):
                continue
            out.setdefault(L, []).append((r, num, n, int(round(al0 / 20.0)), "wall2"))
            continue
        if side:
            # (the side studs widen the box on one side by 4: the length along the line is the cell count)
            looks = R @ np.array([0.0, 0.0, -1.0])
            st_al, st_ac = abs(float(looks @ F.a)) > 0.9, abs(float(looks @ F.n)) > 0.9
            if abs((al1 - al0) - 20.0 * n - (4.0 if st_al else 0.0)) > 1.0 or \
                    abs((ac1 - ac0) - 20.0 - (4.0 if st_ac else 0.0)) > 1.0:
                continue
            a0 = int(round((al0 + (4.0 if float(looks @ F.a) < -0.5 else 0.0)) / 20.0))
            kind = "anchor" if float(looks @ F.n) > 0.9 else "anchor_turned"
        else:
            if abs((al1 - al0) - 20.0 * n) > 1.0 or abs((ac1 - ac0) - 20.0) > 1.0:
                continue
            a0 = int(round(al0 / 20.0))
            kind = "wall"
        out.setdefault(L, []).append((r, num, n, a0, kind))
    return out


def _backed(F: Face, parts, s, t: int, h0: float, h1: float) -> bool:
    """Whether the wall stands flush behind the square of the face at cell t, heights h0..h1: nine points 1 LDU
    behind the face, each inside a part that is not a window, a door or glass and whose outer face is the wall's."""
    from .style import kind as _kind
    pts = [F.point(t + fx, h0 + (h1 - h0) * fy, -1.0) for fx in (0.1, 0.5, 0.9) for fy in (0.1, 0.5, 0.9)]
    for P in pts:
        ok = False
        for r, num, lo, hi in parts:
            if not (lo[0] - 0.01 <= P[0] <= hi[0] + 0.01 and lo[1] - 0.01 <= P[1] <= hi[1] + 0.01
                    and lo[2] - 0.01 <= P[2] <= hi[2] + 0.01):
                continue
            outer = float(max(F.n @ lo, F.n @ hi))
            plane = float(F.n @ F.point(t, 0.0))
            if outer > plane + 4.6 or outer < plane - 0.6:      # set back from the face, or standing out of it
                continue
            f = s.lib.file(num + ".dat")
            if _kind(((f.title if f else "") or "").lstrip("=~_ ")) == "window_door":
                continue
            ok = True
            break
        if not ok:
            return False
    return True


def cladding(M, s, cells, face, levels, part="tile", color="White", colors=None, depth=1, rows=1, every=1,
             leave=None, seed=0, model=None, step=0, dry_run=False) -> dict:
    try:
        F = Face(cells, face)
    except Exception as e:
        return dict(error=str(e) if isinstance(e, ValueError) else
                    'cells=[[i0, k0], [i1, k1]] (the wall\'s line, as wall() was given it) and face="-z" | "+z" | '
                    '"-x" | "+x"')
    if F.thick > 2:
        (i0, k0), (i1, k1) = cells
        runs = "x" if abs(int(i1) - int(i0)) >= abs(int(k1) - int(k0)) else "z"
        if runs != F.ax:
            return dict(error=f"face {F.face!r}: the line {cells} runs along {runs}, and its faces are "
                              f"{'-z and +z' if runs == 'x' else '-x and +x'}")
        return dict(error=f"cells {cells}: a line of cells one row thick (or the two rows of a wall two thick) - "
                          f"this is {F.thick} rows across")
    try:
        lv0, lv1 = int(levels[0]), int(levels[1])
    except Exception:
        return dict(error="levels=[from, to]: the heights (place_on_grid's levels, in plates) the cladding is laid "
                          "between")
    if lv1 - lv0 < 3:
        return dict(error="levels=[from, to]: at least one brick course (3 plates) between them")
    if part not in BAND:
        return dict(error=f"part is one of {list(BAND)}")
    if depth not in (1, 2):
        return dict(error="depth is 1 (the band's parts on the studs) or 2 (plates under them: 16 LDU out)")
    try:
        rows = int(rows)
        every = max(1, int(every))
    except Exception:
        return dict(error="rows and every are whole numbers")
    if rows != 1 and part not in ("tile", "plate"):
        return dict(error="a panel (rows > 1) is of tiles or plates: part='tile' or 'plate'")
    try:
        cols = _weights(s, colors, color or "White") if colors else [(s._color(color or "White"), 1.0)]
    except Exception as e:
        return dict(error=f"unknown colour: {e}")
    try:
        lv_cells = _area(leave) if leave else set()
    except Exception:
        return dict(error="leave=[[i0, k0], [i1, k1]] (or a list of such rectangles and single cells [i, k]): cells "
                          "of the line to leave")
    keep_t = {t for t in range(F.t0, F.t1 + 1) if tuple(F.cell(t)) not in lv_cells}
    if not keep_t:
        return dict(error="every cell of the line is left out")
    rng = random.Random(seed)
    parts = _wall_parts(s, model, F, lv0 - 3, lv1 + 3)
    courses = _courses(F, parts, lv0, lv1)
    row_moved = None
    if F.thick == 1 and F.face in ("+z", "+x"):
        # (a wall two thick grows toward +k / +i from the cells wall() was given: its + face is in the row after
        # theirs - the cells as wall() was given them, as said)
        (i0_, k0_), (i1_, k1_) = [[int(v) for v in c] for c in cells]
        F2 = Face([[i0_, k0_ + 1], [i1_, k1_ + 1]] if F.ax == "x" else [[i0_ + 1, k0_], [i1_ + 1, k1_]], face)
        parts2 = _wall_parts(s, model, F2, lv0 - 3, lv1 + 3)
        courses2 = _courses(F2, parts2, lv0, lv1)
        n2 = lambda c_: sum(1 for v_ in c_.values() for x_ in v_ if x_[4] == "wall2")
        if n2(courses2) > n2(courses):
            row_moved = dict(row=F2.row, what=f"a wall two thick grows toward +{'k' if F.ax == 'x' else 'i'} from "
                                              f"the cells it was given: its {F.face} face is in the row after them")
            F0, F, parts, courses = F, F2, parts2, courses2
            keep_t = {t for t in range(F.t0, F.t1 + 1)
                      if tuple(F.cell(t)) not in lv_cells and tuple(F0.cell(t)) not in lv_cells}
    if not courses:
        return dict(error=f"no brick course of the wall in the {F.face} face's line between levels {lv0} and {lv1}: "
                          "cells=[[i0, k0], [i1, k1]] are the wall's own (one row; the row on that face's side of "
                          "a thicker wall)",
                    parts_in_the_line=len(parts))
    stuck = set(getattr(s.model(model), "stuck", {}).values())

    # ---- which courses: a band on each (every `every`-th from the lowest), or a panel's anchored rows
    Ls = sorted(courses)
    if rows == 1:
        use = Ls[::every]
        h_rows = None
    else:
        base = Ls[0]
        h0 = 8.0 * base + 4.0
        nrows = rows if rows > 0 else int((8.0 * lv1 - h0) // 20.0)
        if nrows < 2:
            return dict(error=f"rows: from the row of the course at level {base} (its top 20 LDU) to level {lv1} "
                              f"there is room for {max(nrows, 0)} row(s) of 20 LDU - fewer than a panel")
        use = [L for L in Ls if abs(((8.0 * L + 4.0 - h0) / 20.0) - round((8.0 * L + 4.0 - h0) / 20.0)) < 1e-6
               and round((8.0 * L + 4.0 - h0) / 20.0) < nrows]
        h_rows = (h0, nrows)

    def anchors_for(blocked_course=frozenset()):
        """The wall's bricks given studs on the side for the band, leaving out the cells `blocked_course`
        ((level, t): those the band stops at): a dict of the plan, or an error."""
        rot_b = F.brick_rot()
        plan_add = []            # (part, colour, matrix, step, why)
        plan_remove = []         # refs
        plan_turn = []           # (ref, new rotation)
        anchored = {}            # level -> set of t
        left = []
        swapped = split = kept = 0
        add_cells = []           # each of plan_add: the cells of the band it holds, (level, t) - [] for the wall's own
        replaced = []            # (id, part, first of its pieces in plan_add, how many): a brick taken out for them
        turn_cells = []          # each of plan_turn: the same

        def anchor_colour(p_, c_):
            if _made(M, s, p_, c_):
                return c_
            for alt in [cols[0][0], 71, 72, 15, 0]:
                if _made(M, s, p_, alt):
                    return alt
            return c_

        for L in use:
            got = set()
            keep_L = {t for t in keep_t if (L, t) not in blocked_course}
            seam_bad = _studs_between(s, F, parts, L)
            for r, num, n, a0, kind in courses[L]:
                cells_b = list(range(a0, a0 + n))
                inside = [t for t in cells_b if t in keep_L]
                if not inside:
                    continue
                if r.id in stuck:
                    left.append(dict(level=L, cells=[F.cell(t) for t in inside][:8],
                                     why=f"{r.id} ({num}) has a sticker on it: left as it is"))
                    continue
                if kind == "anchor":
                    got |= set(inside)
                    kept += 1
                    continue
                if kind == "anchor_turned":
                    if len(inside) == n:
                        plan_turn.append((r, rot_b))
                        turn_cells.append([(L, x) for x in inside])
                        got |= set(inside)
                        swapped += 1
                    continue
                fam = FAMILY[WALL_BRICKS[num][1]] if kind == "wall" else PLAIN
                # the brick's cells in runs in the band and out of it: each run its own pieces
                segs, cur = [], None
                for t in cells_b:
                    ins = t in keep_L
                    if cur is None or cur[0] != ins:
                        cur = [ins, t, t]
                        segs.append(cur)
                    else:
                        cur[2] = t
                pieces = []
                ok = True
                for ins, ta, tb in segs:
                    ln = tb - ta + 1
                    lens = [k for k in (ANCHOR if ins else fam)]
                    sp = _split(ln, lens)
                    if not sp:
                        sp = _split(ln, list(PLAIN)) if not ins else []
                        if not sp:
                            ok = False
                            break
                        table = PLAIN
                    else:
                        table = ANCHOR if ins else fam
                    if seam_bad and len(sp) > 1:
                        sp = _order_avoiding(sp, ta, seam_bad)
                    t = ta
                    for k in sp:
                        pieces.append((table[k], k, t, ins))
                        t += k
                if not ok:
                    left.append(dict(level=L, cells=[F.cell(t) for t in inside][:8], why=f"{r.id} ({num}) cannot be "
                                     "split into bricks with studs on the side"))
                    continue
                top = 8.0 * (L + 3)
                if len(pieces) == 1 and pieces[0][3]:
                    swapped += 1
                else:
                    split += 1
                plan_remove.append(r)
                behind = []                       # (a 2 x N brick: its row behind the face's in plain 1 x N bricks)
                if kind == "wall2":
                    t = a0
                    for k in _split(n, list(PLAIN)):
                        behind.append((PLAIN[k], k, t))
                        t += k
                replaced.append((r.id, r.name, len(plan_add), len(pieces) + len(behind)))
                for p_, k, t, ins in pieces:
                    m = np.eye(4)
                    m[:3, :3] = rot_b
                    m[:3, 3] = F.point(t + k / 2.0, top, -10.0)
                    c_ = anchor_colour(p_, r.color) if ins else r.color
                    plan_add.append((p_, c_, m, r.step, "anchor" if ins else "wall"))
                    add_cells.append([(L, x) for x in range(t, t + k)] if ins else [])
                    if ins:
                        got |= set(range(t, t + k))
                for p_, k, t in behind:
                    m = np.eye(4)
                    m[:3, :3] = rot_b
                    m[:3, 3] = F.point(t + k / 2.0, top, -30.0)
                    plan_add.append((p_, r.color, m, r.step, "wall"))
                    add_cells.append([])
            if got:
                anchored[L] = got
            missing = sorted(keep_L - got)
            if missing and rows == 1:
                left.append(dict(level=L, cells=[F.cell(t) for t in missing][:12], n=len(missing),
                                 why="no brick of the wall's own in that course there (an opening, a frame, another part)"))
        if not anchored:
            return dict(error="no stud for the cladding to hold on: the courses between those levels have no 1 x N brick "
                              "of the wall (plain, masonry or log) nor 2 x N brick in the line's cells", left=left[:8])
        return dict(plan_add=plan_add, plan_remove=plan_remove, plan_turn=plan_turn, anchored=anchored, left=left,
                    swapped=swapped, split=split, kept=kept, add_cells=add_cells, turn_cells=turn_cells,
                    replaced=replaced)

    # ---- what is laid over the studs
    def lay(part_, col, t, ln, h_mid, out_top, long_up=False, rows_=1):
        m = np.eye(4)
        m[:3, :3] = F.lying_rot(long_up)
        if long_up:
            m[:3, 3] = F.point(t + rows_ / 2.0, h_mid, out_top)
        else:
            m[:3, 3] = F.point(t + ln / 2.0, h_mid, out_top)
        return (part_, col, m)

    def plan(blocked=frozenset()):
        """The band's (or panel's) pieces, leaving out the cells `blocked`: (band_plan, bands, meta) or an error."""
        band_plan = []
        bands = []
        meta = []          # each piece of band_plan: the cells it covers, (level, t) or (t, row)
        rng = random.Random(seed)
        n_loose = 0
        if rows == 1:
            table = BAND[part]
            for L, ts in sorted(anchored.items()):
                h_mid = 8.0 * L + 14.0
                n_before = len(band_plan)
                ts = {t for t in ts if (L, t) not in blocked}
                if not ts:
                    continue
                for ta, tb in _runs(ts):
                    under_seams = set()
                    if depth == 2:
                        col_u = cols[0][0]
                        lens_u = sorted([k for k, p_ in UNDER.items() if _made(M, s, p_, col_u)], reverse=True) or [1]
                        top_seams = set()
                        if len(cols) == 1:
                            # the face that shows in as few pieces as can be (a sign's course: a sticker wants the
                            # longest tile - cut to 1 x 2s beside door frames, a town square's sign had a face 37.5
                            # LDU wide; round 32), the plates under it lapping its joints
                            lens_t = sorted([k for k, p_ in table.items() if _made(M, s, p_, cols[0][0])], reverse=True)
                            top_seams = {st for st, _ln in _cover(ta, tb, lens_t)} - {ta} if lens_t else set()
                        for st, ln in _cover(ta, tb, lens_u, frozenset(top_seams)):
                            band_plan.append(lay(UNDER[ln], col_u, st, ln, h_mid, 8.0))
                            meta.append([(L, x) for x in range(st, st + ln)])
                            under_seams.add(st)
                        if len(cols) == 1:
                            under_seams = set()          # (the tiles were laid out first: they keep their joints)
                    col = _pick(rng, cols)
                    lens = sorted([k for k, p_ in table.items() if _made(M, s, p_, col)], reverse=True)
                    if not lens:
                        # (and the colours it is made in, said with the refusal: a town square's designer found
                        # "no round of the band is made in Dark_Green" and had to guess again; round 33)
                        tally_ = collections.Counter()
                        for p_ in table.values():
                            for c_, n_ in (_cat(M, s).colours_of(p_) or {}).items():
                                tally_[c_] += n_
                        return dict(error=f"no {part} of the band is made in {_colour_name(s, col)}",
                                    made_in=[_colour_name(s, c_) for c_, _ in tally_.most_common(12)],
                                    parts=sorted(set(table.values())))
                    if len(cols) > 1:
                        # a mix: each piece its own colour, of the lengths made in it, its end off the seams under it
                        t = ta
                        while t <= tb:
                            col = _pick(rng, cols)
                            fit = [k for k in sorted(table, reverse=True) if t + k - 1 <= tb and _made(M, s, table[k], col)]
                            if not fit:
                                col = cols[0][0]
                                fit = [k for k in sorted(table, reverse=True) if t + k - 1 <= tb] or [min(table)]
                            good = [k for k in fit if t + k > tb or (t + k) not in under_seams]
                            k = rng.choice((good or fit)[:3])
                            band_plan.append(lay(table[k], col, t, k, h_mid, 8.0 * depth))
                            meta.append([(L, x) for x in range(t, t + k)])
                            t += k
                    else:
                        for st, ln in _cover(ta, tb, lens, frozenset(under_seams)):
                            band_plan.append(lay(table[ln], col, st, ln, h_mid, 8.0 * depth))
                            meta.append([(L, x) for x in range(st, st + ln)])
                bands.append(dict(level=L, row_ldu=[8.0 * L + 4.0, 8.0 * L + 24.0],
                                  cells=[[F.cell(a), F.cell(b)] for a, b in _runs(ts)], parts=len(band_plan) - n_before))
        else:
            h0, nrows = h_rows
            want = set()
            open_cells = []
            for t in sorted(keep_t):
                for v in range(nrows):
                    if _backed(F, parts, s, t, h0 + 20.0 * v, h0 + 20.0 * v + 20.0):
                        want.add((t, v))
                    else:
                        open_cells.append((t, v))
            held = {(t, int(round((8.0 * L + 4.0 - h0) / 20.0))) for L, ts in anchored.items() for t in ts}
            want |= {c for c in held}
            want -= set(blocked)
            held -= set(blocked)
            col = cols[0][0]
            tb_under = {k: v for k, v in PLATES.items() if _made(M, s, v, col)}
            top_tab = TILES if part == "tile" else PLATES
            tb_top = {k: v for k, v in top_tab.items() if _made(M, s, v, col)}
            if (1, 1) not in tb_under or (1, 1) not in tb_top:
                return dict(error=f"no 1 x 1 {'plate' if (1, 1) not in tb_under else part} is made in "
                                  f"{_colour_name(s, col)}: another colour")
            tabs = [(col, tb_under), (col, tb_top)]
            best = None
            for W in _BAND_WIDTHS[:-1]:
                for flip in (0, 1):
                    for at_start in (0, 1):
                        lays = _slab_layout(want, tabs, 2, W, flip, at_start)
                        loose = _not_held(lays, held)
                        n = sum(len(x) for x in lays)
                        key = (loose, n, W, flip, at_start)
                        if best is None or key < best[0]:
                            best = (key, lays)
            (n_loose, *_), lays = best
            for Lyr, rects in enumerate(lays):
                c_, tb = tabs[Lyr]
                for (t, v, a, b) in rects:
                    key = (min(a, b), max(a, b))
                    p_ = tb.get(key)
                    if p_ is None:
                        for x in range(a):
                            for z in range(b):
                                band_plan.append(lay(tb[(1, 1)], c_, t + x, 1, h0 + 20.0 * (v + z) + 10.0, 8.0 * (Lyr + 1)))
                                meta.append([(t + x, v + z)])
                        continue
                    long_up = b > a
                    cc = c_ if Lyr == 0 or len(cols) == 1 else _pick(rng, cols)
                    if Lyr == 1 and len(cols) > 1 and not _made(M, s, p_, cc):
                        cc = c_
                    m = np.eye(4)
                    m[:3, :3] = F.lying_rot(long_up) if (a != b) else F.lying_rot(False)
                    m[:3, 3] = F.point(t + a / 2.0, h0 + 20.0 * v + 10.0 * b, 8.0 * (Lyr + 1))
                    band_plan.append((p_, cc, m))
                    meta.append([(t + x, v + z) for x in range(a) for z in range(b)])
            bands.append(dict(rows=nrows, from_ldu=h0, to_ldu=h0 + 20.0 * nrows,
                              from_level=round(h0 / 8.0, 2), to_level=round((h0 + 20.0 * nrows) / 8.0, 2),
                              anchored_courses=sorted(anchored), cells=len(want),
                              left_open=[[F.cell(t), round((h0 + 20.0 * v) / 8.0, 2)] for t, v in open_cells][:24]))
            if n_loose:
                bands[-1]["not_held"] = (f"{n_loose} piece(s) of the panel reach no anchored row: between openings "
                                         "the panel narrows to nothing over an anchored course - another levels= or leave=")
        return band_plan, bands, meta

    # ---- laid for a moment, what the band runs into that stands in front of the face already - a door's surround,
    # a pilaster, a sign: it stops there (the cells are left, the band laid again round them), and says so. A
    # museum's band ran on through the panels round its door, 8 LDU into them (round 32)
    row_of = (lambda L_: int(round((8.0 * L_ + 4.0 - h_rows[0]) / 20.0))) if rows != 1 else None
    blocked: set = set()
    stops: list = []
    for round_ in range(4):
        bc_ = set(blocked) if rows == 1 else {(L_, t_) for (t_, v_) in blocked for L_ in use if row_of(L_) == v_}
        A_ = anchors_for(frozenset(bc_))
        if "error" in A_:
            if stops:
                # (what left it no stud: the parts in front of the face whose cells were left - ledge tiles laid
                # before a sill band; the error named nothing, round 33)
                A_ = dict(A_, error=A_["error"] + " - those cells were left where the band ran into parts "
                                                  "standing in front of the face (ran_into): move them, or clad "
                                                  "before laying them", ran_into=_stop_rows(stops, rows)[:16])
            return A_
        anchored = A_["anchored"]
        got_ = plan(frozenset(blocked))
        if isinstance(got_, dict):
            return got_
        band_plan, bands, meta = got_
        if round_ == 3:
            break
        try:
            new_ = _runs_into(s, model, F, A_, band_plan, meta, rows, depth, row_of,
                              h0=h_rows[0] if h_rows else None)
        except Exception:
            new_ = []
        new_ = [(k_, r_) for k_, r_ in new_ if k_ not in blocked]
        if not new_:
            break
        for k_, r_ in new_:
            blocked.add(k_)
        stops.extend(r_ for _, r_ in new_)
    plan_add, plan_remove, plan_turn, left = A_["plan_add"], A_["plan_remove"], A_["plan_turn"], A_["left"]
    swapped, split, kept = A_["swapped"], A_["split"], A_["kept"]

    out = dict(face=F.face, line=[F.cell(F.t0), F.cell(F.t1)], part=part, depth=depth if rows == 1 else 2,
               stands_out_ldu=8.0 * (depth if rows == 1 else 2),
               **({"bands": bands} if rows == 1 else {"panel": bands[0]}),
               anchors=dict(bricks_swapped=swapped, bricks_split=split, side_studs_there_already=kept,
                            what="bricks of the wall's own given studs on the side, looking out (87087, 11211, "
                                 "30414); a brick half in the band split at its end"),
               parts=len(band_plan), by_part=_part_counts(s, band_plan))
    if row_moved:
        out["face_row"] = row_moved
    if left:
        out["left"] = left[:16]
    if stops:
        rows_ = _stop_rows(stops, rows)
        out["stops_at"] = dict(rows=rows_[:16], n_cells=len(blocked),
                               what="it ran into these, in front of the face already: the band stops at them - "
                                    "their cells are left (no stud given there either)")
    if dry_run:
        out["dry_run"] = "nothing was laid"
        return out
    s._snapshot()
    gone = {r.id for r in plan_remove}
    mdl = s.model(model)
    mdl.refs = [r for r in mdl.refs if r.id not in gone]
    for r, R in plan_turn:
        r.m = np.asarray(r.m, float).copy()
        r.m[:3, :3] = R
    s._doc_cache = None
    anchor_ids, add_ids = [], []
    for p_, c_, m, st_, why in plan_add:
        rid = s._add_raw(p_ + ".dat", c_, m, model or None, st_)
        add_ids.append(rid)
        if why == "anchor":
            anchor_ids.append(rid)
    ids = []
    for p_, c_, m in band_plan:
        ids.append(s._add_raw(p_ + ".dat", c_, m, model or None, step or None))
    out["anchors"]["ids"] = anchor_ids + [r.id for r, _ in plan_turn]
    # the wall's bricks taken out for them, by id: an id kept from before (a sign's brick, a sticker to go on it)
    # is gone - "no part 'p18'" said nothing of why (round 33). Asked again later, the id says what took its place
    rep_ = [dict(was=w_, part=nm_.lower().removesuffix(".dat"), now=add_ids[i0:i0 + n_])
            for w_, nm_, i0, n_ in A_.get("replaced", ())]
    if rep_:
        out["anchors"]["replaced"] = dict(rows=rep_[:16], n=len(rep_),
                                          what="bricks of the wall taken out, each for the bricks in its place (`now`): "
                                               "their ids are gone - leave=[cells] keeps a brick the cladding should "
                                               "not touch (a sign's), as a sticker on it does")
        reg_ = mdl.__dict__.setdefault("replaced", {})
        for r_ in rep_:
            reg_[r_["was"]] = dict(now=r_["now"], part=r_["part"], by="cladding")
    # (the check after laying looks at the anchors too: a brick split where the course over it has its seam)
    out = _report(s, out, ids + anchor_ids, model)
    out["ids"] = ids
    two_ = [w_ for w_, nm_, i0, n_ in A_.get("replaced", ()) if norm_name(nm_).removesuffix(".dat") in WALL_BRICKS2]
    if two_ and (out.get("pieces") or 0) > 1:
        new_ = set(add_ids)
        if any(str(x).split(" ")[0].split(".")[0] in new_ for p_ in out.get("loose_pieces", []) for x in p_["ids"]):
            out["rows_untied"] = dict(
                bricks=two_[:12], n=len(two_),
                what="the wall two thick stands as two walls one thick there: each 2 x N brick of a course clad was "
                     "split into its two rows, and no brick across both is left to tie them - clad every other "
                     "course (every=2: the 2 x N bricks between tie the rows), or lay plates over the top across "
                     "both rows (a floor, a cornice)")
    try:
        from .style import measures
        mm = measures(s)
        if mm.get("parts", 0) >= 150:
            out["sideways_now"] = mm.get("sideways")
    except Exception:
        pass
    return out


def _stop_rows(stops, rows) -> list:
    """One row for each part a band ran into: its cells, and the band's levels or the panel's rows there."""
    by_ = {}
    hk_ = "level" if rows == 1 else "row"
    for r_ in stops:
        g_ = by_.setdefault(r_["by"], dict(by=r_["by"], part=r_["part"], cells=set(), **{hk_ + "s": set()}))
        g_["cells"] |= set(map(tuple, r_["cells"]))
        g_[hk_ + "s"].add(r_[hk_])
    return [dict(g_, cells=[list(c_) for c_ in sorted(g_["cells"])], **{hk_ + "s": sorted(g_[hk_ + "s"])})
            for g_ in by_.values()]


def _runs_into(s, model, F: Face, A_: dict, band_plan, meta, rows: int, depth: int, row_of, h0=None) -> list:
    """The cladding put in for a moment (no undo step: the model as it was after) - the wall's bricks given side
    studs, the band over them: what of it runs into a part there already, in front of the face. Each cell it runs
    in at: [(cell key, {level|row, cells, by, part})] - the key (level, t) for a band, (t, row) for a panel; a
    piece's cells narrowed to those the part's box stands in front of."""
    mdl = s.model(model)
    n0 = s._n
    refs0 = list(mdl.refs)
    m0 = [(r, r.m) for r, _ in A_["plan_turn"]]
    new_ids, cells_of, kind_of = [], {}, {}
    try:
        gone = {r.id for r in A_["plan_remove"]}
        mdl.refs = [r for r in mdl.refs if r.id not in gone]
        for (r, R), cs in zip(A_["plan_turn"], A_["turn_cells"]):
            r.m = np.asarray(r.m, float).copy()
            r.m[:3, :3] = R
            cells_of[r.id], kind_of[r.id] = cs, "stud"
        s._doc_cache = None
        for (p_, c_, m_, st_, why), cs in zip(A_["plan_add"], A_["add_cells"]):
            rid = s._add_raw(p_ + ".dat", c_, m_, model or None, st_)
            new_ids.append(rid)
            if cs:
                cells_of[rid], kind_of[rid] = cs, "stud"
        for (p_, c_, m_), cs in zip(band_plan, meta):
            rid = s._add_raw(p_ + ".dat", c_, m_, model or None, None)
            new_ids.append(rid)
            cells_of[rid], kind_of[rid] = cs, "band"
        mine = set(new_ids) | {r.id for r, _ in A_["plan_turn"]}
        v = s.verdict(list(mine), model or None)
    finally:
        mdl.refs = refs0
        for r, m_ in m0:
            r.m = m_
        s._n = n0
        s._doc_cache = None
    hits = collections.defaultdict(set)
    for c in v.get("collisions") or []:
        a_, b_ = c["a"], c["b"]
        ta, tb = a_.split(".")[0], b_.split(".")[0]
        if ta in mine and tb not in mine and ta in cells_of:
            hits[ta].add(b_)
        elif tb in mine and ta not in mine and tb in cells_of:
            hits[tb].add(a_)
    if not hits:
        return []
    mname = s._model_name(model) if model else s.main
    _i, owners_, lo_, hi_ = s._boxes(mname)
    box = {}
    for o_, a_, b_ in zip(owners_, lo_, hi_):
        if np.isfinite(a_).all() and np.isfinite(b_).all():
            box[o_] = (np.asarray(a_, float), np.asarray(b_, float))
    ax_a = 0 if F.ax == "x" else 2                      # along the line
    ax_n = 2 if F.ax == "x" else 0                      # out of the face
    sgn = float(F.n[ax_n])
    over = lambda a0, a1, b0, b1: min(a1, b1) - max(a0, b0) > 0.5

    out = []
    names = {}
    for rid, obs in hits.items():
        cs = cells_of[rid]
        kind = kind_of[rid]
        for o_ in sorted(obs):
            top = o_.split(".")[0]
            if top not in names:
                try:
                    names[top] = s.find(top, model or None).name.removesuffix(".dat")
                except Exception:
                    names[top] = "?"
            keys = []
            for c_ in cs:
                if rows == 1:
                    L_, t_ = c_
                    h_ = (8.0 * L_ + 4.0, 8.0 * L_ + 24.0) if kind == "band" else (8.0 * L_, 8.0 * L_ + 24.0)
                    key = (L_, t_)
                else:
                    if kind == "band":
                        t_, v_ = c_
                        h_ = (h0 + 20.0 * v_, h0 + 20.0 * v_ + 20.0) if h0 is not None else None
                        key = (t_, v_)
                    else:
                        L_, t_ = c_
                        h_ = (8.0 * L_, 8.0 * L_ + 24.0)
                        key = (t_, row_of(L_))
                if o_ in box:
                    lo, hi = box[o_]
                    a_r = (lo[ax_a], hi[ax_a])
                    hr = (-hi[1], -lo[1])
                    o_r = (F.plane - hi[ax_n], F.plane - lo[ax_n]) if sgn < 0 else (lo[ax_n] - F.plane, hi[ax_n] - F.plane)
                    out_r = (0.0, 4.5) if kind == "stud" else (0.0, 8.0 * (depth if rows == 1 else 2))
                    if not (over(*a_r, 20.0 * t_, 20.0 * t_ + 20.0) and over(*o_r, *out_r) and
                            (h_ is None or over(*hr, *h_))):
                        continue
                keys.append(key)
            if not keys:
                keys = [((c_[0], c_[1]) if rows == 1 else ((c_[0], c_[1]) if kind == "band" else (c_[1], row_of(c_[0]))))
                        for c_ in cs]
            for key in keys:
                t_ = key[1] if rows == 1 else key[0]
                row = dict(level=key[0]) if rows == 1 else dict(row=key[1])
                out.append((key, dict(**row, cells=[F.cell(t_)], by=top, part=names[top])))
    return out


def _not_held(lays, held) -> int:
    """How many pieces of a two-layer panel do not reach an anchored cell (held: {(t, v)}) - plates in layers hold
    the plates of the next layer they overlap, the first layer the studs under it."""
    parent = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    at = []
    for Lyr, rects in enumerate(lays):
        m = {}
        for n, (i, k, a, b) in enumerate(rects):
            parent[(Lyr, n)] = (Lyr, n)
            for x in range(a):
                for z in range(b):
                    m[(i + x, k + z)] = (Lyr, n)
        at.append(m)
    parent["wall"] = "wall"
    for c, p in at[0].items():
        if c in held:
            ra, rb = find(p), find("wall")
            if ra != rb:
                parent[ra] = rb
    for Lyr in range(len(at) - 1):
        for c, p in at[Lyr].items():
            q = at[Lyr + 1].get(c)
            if q is not None:
                ra, rb = find(p), find(q)
                if ra != rb:
                    parent[ra] = rb
    roots = {find(x) for x in parent if x != "wall"}
    return len(roots - {find("wall")})
