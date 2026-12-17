"""wall(): walls of bricks laid course on course in place_on_grid's cells and levels - one stud or two thick,
round a rectangle or along a line - with what a facade is made of: bricks in a mix of colours, bricks with a
masonry face, corner stones, courses of another colour, plate courses between the brick ones, arches over the
openings, bricks with studs on the side for what is to be fixed to the face, and plates where a frame stands a
plate or two off the courses.

What already stands in a wall's line is left room by its shape: at each level, from the first cell of the line it
fills to the last (a door frame's doorway between its jambs stays open, the corners beside a raised arch's top
are bricked up); an arch, upright or turned over, keeps the whole of its box (the round of a moon gate made of
arches stays open). Openings are rectangles of cells and levels left empty.
"""
from __future__ import annotations

import random

import numpy as np

from .occupancy import filled_cells, surface_points

BRICK_1XN = {1: "3005", 2: "3004", 3: "3622", 4: "3010", 6: "3009", 8: "3008"}
PLATE_1XN = {1: "3024", 2: "3023", 3: "3623", 4: "3710", 6: "3666", 8: "3460"}
BRICK_2XN = {2: "3003", 3: "3002", 4: "3001", 6: "2456", 8: "3007", 10: "3006"}
PLATE_2XN = {2: "3022", 3: "3021", 4: "3020", 6: "3795", 8: "3034", 10: "3832"}
MASONRY_1XN = {2: "98283", 4: "15533"}                  # "Brick 1 x 2 / 1 x 4 with Embossed Bricks": both long faces
LOGS_1XN = {2: "30136", 4: "30137"}                     # "Brick 1 x 2 / 1 x 4 Log": log-textured walls
TEXTURES = {"masonry": MASONRY_1XN, "logs": LOGS_1XN}   # the faces a wall one stud thick can be laid in
SNOT_1XN = {1: "87087", 2: "11211", 4: "30414"}         # studs on one long side
JUMPER = "15573"                                         # 1 x 2 plate, one stud in its middle, a hole under it
# arches by preference, for arch="auto": the first whose opening at its foot is as wide as the opening asked
ARCHES = ["4490", "6182", "15254", "3307", "3455", "92950", "3308a", "16577", "6183", "6108", "14707", "6184"]


def _foot_cells(fl, m, name, ax):
    """The cells along a wall's line (x or z) that a part placed at m stands on with its lowest faces - the points
    within 1 LDU of its lowest point, 1.5 LDU or more inside a cell: an arch's legs."""
    P = surface_points(fl, name)
    if not len(P):
        return []
    M = np.asarray(m, float)
    W = P @ M[:3, :3].T + M[:3, 3]
    F = W[W[:, 1] >= W[:, 1].max() - 1.0]                 # LDraw: -y up, the lowest points have the largest y
    f = (F[:, 0] if ax == "x" else F[:, 2]) / 20.0
    ok = np.abs(f - np.round(f)) * 20.0 > 1.5
    return sorted(set(np.floor(f[ok]).astype(int).tolist()))


def _seq(n, lens, start, below, held, fewest, plain_cost=None, textured=None, avoid=None):
    """n cells in a row filled with pieces of the given lengths, fewest first, no joint over a joint of the row
    below (`below`: positions), no piece with nothing under it (`held(t)`), and when plain_cost is given each
    piece of a length that has no textured part (`textured`: the lengths that have one) costs that much more.
    `avoid`: positions where a joint would come down on a stud standing between two cells (a 30044 window's,
    the jumper's over it) - the two bricks' ends run into it; a brick across takes it in its hollow underside.
    [(offset, length), ...] or None."""
    textured = set(MASONRY_1XN) if textured is None else set(textured)
    avoid = avoid or ()
    best = [(0.0, None)] + [(1e18, None)] * n
    for j in range(1, n + 1):
        for L in lens:
            if L > j or best[j - L][0] >= 1e17:
                continue
            cost = best[j - L][0] + 1.0
            if plain_cost is not None and L not in textured:
                cost += plain_cost
            if j - L > 0 and (start + j - L) in below:
                cost += 0.01 if fewest else 5.0
            if j - L > 0 and (start + j - L) in avoid:
                cost += 30.0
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


def build(s, M, color, cells, level=0, courses=1, plates=False, openings=None, step=0, model="", dry_run=False,
          fewest=False, thick=1, bricks="plain", mix=None, seed=0, quoins="", bands=None, snot=None,
          longest=0) -> dict:
    """The work of the wall tool (mcp_server.wall), as a dict. M: the mcp_server module (its grid placement and
    the colour catalogue)."""
    if not cells or len(cells) != 2 or any(len(c) != 2 for c in cells):
        return dict(error="cells=[[i0, k0], [i1, k1]] is needed")
    if courses < 1 or courses > 200:
        return dict(error="courses is 1 to 200")
    if thick not in (1, 2):
        return dict(error="thick is 1 or 2 (studs)")
    if bricks not in ("plain", *TEXTURES):
        return dict(error='bricks is "plain", "masonry" (bricks with a masonry face where the colour has them) or '
                          '"logs" (log bricks, 30136 and 30137)')
    tex_dropped = None
    if thick == 2 and bricks in TEXTURES:
        # (laid plain, and said: an error stopped a designer's script - the wall was wanted all the same)
        tex_dropped, bricks = bricks, "plain"
    try:
        col = s._color(color)
        qcol = s._color(quoins) if quoins else None
        mixc = []
        for e in mix or []:
            mixc.append((s._color(e["color"]), float(e.get("share", 1.0))))
    except Exception as e:
        return dict(error=f"unknown colour: {e}")
    if mixc and sum(w for _, w in mixc) <= 0:
        return dict(error='mix=[{"color": ..., "share": ...}, ...]: the shares add up to nothing')
    (i0, k0), (i1, k1) = [[int(v) for v in c] for c in cells]
    ia, ib, ka, kb = min(i0, i1), max(i0, i1), min(k0, k1), max(k0, k1)
    if (ib - ia + 1) * (kb - ka + 1) > 40000:
        return dict(error="that is more than 200 cells a side")
    if "cat" not in M._S:
        M._S["cat"] = M.Catalog(s.lib)
    cat = M._S["cat"]
    made = lambda part, c_: bool(cat.colours_of(part).get(c_))
    T = thick
    # ---- the lines: (axis, first row of the strip, from, to); a strip is T rows deep
    if T == 1:
        straight = ia == ib or ka == kb
    else:
        straight = (ib - ia + 1) <= T or (kb - ka + 1) <= T
        if straight and min(ib - ia + 1, kb - ka + 1) not in (1, T):
            return dict(error=f"a straight wall {T} thick: two cells in one line (it grows toward +k or +i), or the "
                              f"corners of a strip {T} cells wide")
    if straight:
        if (kb - ka) <= (ib - ia) if T > 1 else ka == kb:
            if T > 1 and kb - ka + 1 == 1:
                kb = ka + T - 1
            straight_lines = [("x", ka, ia, ib)]
        else:
            if T > 1 and ib - ia + 1 == 1:
                ib = ia + T - 1
            straight_lines = [("z", ia, ka, kb)]
    elif (ib - ia + 1) < 2 * T + 1 or (kb - ka + 1) < 2 * T + 1:
        return dict(error=f"the rectangle is too small for walls {T} thick round it")

    def lines(c):
        if straight:
            return straight_lines
        if c % 2 == 0:
            return [("x", ka, ia, ib), ("x", kb - T + 1, ia, ib), ("z", ia, ka + T, kb - T), ("z", ib - T + 1, ka + T, kb - T)]
        return [("z", ia, ka, kb), ("z", ib - T + 1, ka, kb), ("x", ka, ia + T, ib - T), ("x", kb - T + 1, ia + T, ib - T)]

    strips = sorted({(ax, f) for c in (0, 1) for ax, f, _, _ in lines(c)})
    span_of = {}                                         # the full run of each strip, corners included
    for ax, f, a, b in lines(0) + lines(1):
        lo_, hi_ = span_of.get((ax, f), (a, b))
        span_of[(ax, f)] = (min(lo_, a), max(hi_, b))
    cell_at = lambda ax, f, t, r=0: (t, f + r) if ax == "x" else (f + r, t)

    # ---- the layers: brick courses, and plate courses in bands between them
    pbands, cbands = [], []
    for b_ in bands or []:
        if not isinstance(b_, dict):
            return dict(error='a band is {"courses": [from, to], "color": ...} or {"plates": n, "after": course, "color": ...}')
        try:
            bc = s._color(b_["color"]) if b_.get("color") not in (None, "") else None
        except Exception as e:
            return dict(error=f"unknown colour in a band: {e}")
        if "plates" in b_:
            pbands.append((int(b_.get("after", -1)), int(b_["plates"]), bc))
        elif "courses" in b_:
            cs_ = b_["courses"] if isinstance(b_["courses"], list) else [b_["courses"], b_["courses"]]
            tex = b_.get("bricks")
            if tex not in (None, "plain", *TEXTURES):
                return dict(error='a band\'s "bricks" is "plain", "masonry" or "logs"')
            if tex in TEXTURES and T == 2:
                tex_dropped, tex = tex, "plain"
            cbands.append((min(cs_), max(cs_), bc, tex))
        else:
            return dict(error='a band is {"courses": [from, to], "color": ...} or {"plates": n, "after": course, "color": ...}')
    # (a band over no course of the wall lays nothing: said, not passed over - a bus's planner asked for courses
    # [2, 2] of a wall two courses high, counting from 1, and got a wall all white with nothing said - round 34)
    outside = [f"courses [{c0}, {c1}]" for c0, c1, _bc, _t in cbands if c1 < 0 or c0 > courses - 1]
    outside += [f'"after": {a_}' for a_, _n, _bc in pbands if not -1 <= a_ <= courses - 1]
    if outside:
        return dict(error=f"a band over no course of this wall ({', '.join(outside)}): courses are counted from 0 - "
                          f"this wall's are 0..{courses - 1} (courses={courses}); a plate band's \"after\" is -1 "
                          f"(below the first) .. {courses - 1}")
    layers = []                                          # (kind, height, course or None, colour, texture)
    for c in range(-1, courses):
        if c >= 0:
            bc, tex = col, bricks
            for c0, c1, bcol, btex in cbands:
                if c0 <= c <= c1:
                    bc = bcol if bcol is not None else bc
                    tex = btex or tex
            layers.append(("plate" if plates else "brick", 1 if plates else 3, c, bc, tex,
                           bool([1 for c0, c1, bcol, _ in cbands if c0 <= c <= c1 and bcol is not None])))
        for after, n_, bcol in pbands:
            if after == c:
                for _ in range(max(n_, 0)):
                    layers.append(("plate", 1, None, bcol if bcol is not None else col, "plain", bcol is not None))
    top = level + sum(L[1] for L in layers)

    # ---- what stands in the wall's lines, by shape
    insts, owners = s._instances_of(s._model_name(model) if model else s.main)
    scope = s.doc().scope
    from .session import _what
    up_cache = {}

    def studs_up(ins):
        if ins.part not in up_cache:
            up_cache[ins.part] = [np.asarray(c_.axis, float) for c_ in s.an.cdb.of(ins.part, scope)
                                  if c_.male and _what(c_) == "stud"]
        R_ = np.asarray(ins.m, float)[:3, :3]
        return any(float((R_ @ a_)[1]) < -0.9 for a_ in up_cache[ins.part])

    def arch_studs(part):
        # an arch's studs (all of them point up: it is only turned about the vertical)
        return [(c_.origin, c_.axis) for c_ in s.an.cdb.of(part + ".dat", scope) if c_.male and _what(c_) == "stud"]

    # studs that stand between two cells of a line, not in a cell's middle (a 30044 window's one stud): a plate laid
    # on them there has to be a jumper, a hole under its middle (15573) - a 1 x 2 plate's would be on nothing.
    # (level of what sits on it, i, k, the way the two cells lie) -> True
    between = {}

    def between_of(ins):
        R_, P_ = np.asarray(ins.m, float)[:3, :3], np.asarray(ins.m, float)[:3, 3]
        for c_ in s.an.cdb.of(ins.part, scope):
            if not c_.male or _what(c_) != "stud":
                continue
            a_ = R_ @ np.asarray(c_.axis, float)
            if a_[1] > -0.9:
                continue
            b_ = R_ @ (np.asarray(c_.origin, float) + np.asarray(c_.axis, float) * c_.s0) + P_
            L_ = -b_[1] / 8.0
            if abs(L_ - round(L_)) > 0.05:
                continue
            ux, uz = b_[0] / 20.0, b_[2] / 20.0
            on_x, on_z = abs(ux - round(ux)) < 0.03, abs(uz - round(uz)) < 0.03          # on a cell's edge
            mid_x, mid_z = abs(ux - 0.5 - round(ux - 0.5)) < 0.03, abs(uz - 0.5 - round(uz - 0.5)) < 0.03
            if on_x and mid_z:
                between[(int(round(L_)), int(round(ux)) - 1, int(round(uz - 0.5)), "x")] = True
            elif on_z and mid_x:
                between[(int(round(L_)), int(round(ux - 0.5)), int(round(uz)) - 1, "z")] = True

    fills = []                                           # (owner, {level: cells})
    X0, X1, Z0, Z1 = 20.0 * (ia - 1), 20.0 * (ib + 2), 20.0 * (ka - 1), 20.0 * (kb + 2)
    Y0, Y1 = -8.0 * (top + 1), -8.0 * (level - 1)
    for ins, o in zip(insts, owners):
        f_ = scope.flat(ins.part) if ins.role in ("part", "chain") else None
        if f_ is None or not len(f_.tris):
            continue
        lo, hi = f_.bbox()
        cs_ = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        cw = cs_ @ ins.m[:3, :3].T + ins.m[:3, 3]
        if cw[:, 0].max() < X0 or cw[:, 0].min() > X1 or cw[:, 2].max() < Z0 or cw[:, 2].min() > Z1 or \
                cw[:, 1].max() < Y0 or cw[:, 1].min() > Y1:
            continue
        fc_ = filled_cells(f_, ins.m, name=ins.part, studs_up=studs_up(ins))
        between_of(ins)
        fl_ = scope.file(ins.part)
        if fc_ and fl_ is not None and "arch" in (fl_.title or "").lower().split():
            # an arch - upright or turned over, as the halves of a round window or a moon gate - keeps its own
            # opening: the cells of its box at its levels are its, not only those its shape fills (an inverted
            # arch fills only its ends above the curve, and the wall bricked up the round of the gate)
            x0_, x1_ = cw[:, 0].min() + 2.0, cw[:, 0].max() - 2.0
            z0_, z1_ = cw[:, 2].min() + 2.0, cw[:, 2].max() - 2.0
            box_ = {(i_, k_) for i_ in range(int(np.floor(x0_ / 20.0)), int(np.floor(x1_ / 20.0)) + 1)
                    for k_ in range(int(np.floor(z0_ / 20.0)), int(np.floor(z1_ / 20.0)) + 1)}
            for L_ in range(min(fc_), max(fc_) + 1):
                fc_[L_] = set(fc_.get(L_, set())) | box_
        fills.append((o.split(".")[0], fc_))

    # ---- arches over openings: placed by the wall, before it is filled round them
    holes, arch_plan, over_top = [], [], []
    turn_cache = {}

    def grid0(part, turn):
        key = (part, turn)
        if key not in turn_cache:
            turn_cache[key] = M._grid(part, "16", [0, 0], 0, turn, 0, model, True, probe=False)
        return turn_cache[key]

    def pose(part, turn, ci, ck, lv):
        g = grid0(part, turn)
        m_ = np.eye(4)
        m_[:3, :3] = g["R"]
        m_[:3, 3] = np.asarray(g["at"], float) + np.array([20.0 * ci, -8.0 * lv, 20.0 * ck])
        return m_

    def strip_of(ax_hint, r0, r1, t0, t1):
        """The strip whose rows hold rows r0..r1 of an opening lying along ax_hint."""
        for ax, f in strips:
            if ax != ax_hint:
                continue
            a_, b_ = span_of[(ax, f)]
            if f <= r0 and r1 <= f + T - 1 and a_ <= t0 and t1 <= b_:
                return (ax, f)
        return None

    for o_ in openings or []:
        try:
            (a0, b0), (a1, b1) = o_["cells"]
            l0, l1 = o_["levels"]
        except Exception:
            return dict(error='an opening is {"cells": [[i, k], [i, k]], "levels": [from, to]} (and "arch": "auto" or a '
                              'part for an arch over it)')
        hx = (min(a0, a1), max(a0, a1), min(b0, b1), max(b0, b1), min(l0, l1), max(l0, l1))
        holes.append(hx)
        if not o_.get("arch"):
            continue
        x0_, x1_, z0_, z1_, lo_l, hi_l = hx
        # which line the opening is in: along x if its cells run along i in an x strip
        st = strip_of("x", z0_, z1_, x0_, x1_) or strip_of("z", x0_, x1_, z0_, z1_)
        if st is None:
            return dict(error=f"the opening {o_['cells']} with an arch is not in the wall's line")
        ax, f = st
        t0, t1 = (x0_, x1_) if ax == "x" else (z0_, z1_)
        w = t1 - t0 + 1
        acol = s._color(o_["arch_color"]) if o_.get("arch_color") else col
        cands = ARCHES if str(o_["arch"]).lower() == "auto" else [s._part_name(str(o_["arch"])).replace(".dat", "")]
        found, tried = None, []
        for part in cands:
            for turn in (0, 90, 180, 270):
                g = grid0(part, turn)
                if g.get("error"):
                    break
                occ = g.get("covers") or g.get("occupies")
                if occ is None:
                    continue
                along = (occ[1][0] - occ[0][0] + 1) if ax == "x" else (occ[1][1] - occ[0][1] + 1)
                across = (occ[1][1] - occ[0][1] + 1) if ax == "x" else (occ[1][0] - occ[0][0] + 1)
                if across != 1 or along < w + 2:
                    continue
                m0 = pose(part, turn, 0, 0, 0)
                flat = scope.flat(part + ".dat") or s.lib.flat(part + ".dat")
                # (its studs reach into the level over it without filling it: the courses go on over them, at
                # each of the heights a stepped arch has them)
                up0 = arch_studs(part)
                fc = filled_cells(flat, m0, name=part + ".dat", studs=up0)
                if not fc:
                    continue
                L0 = min(fc)
                pos = lambda c_: c_[0] if ax == "x" else c_[1]
                # its legs: the cells it stands on with its lowest faces. (Not the cells its lowest level fills: an
                # arch's inner face can stand 1 LDU inside the cell beside its leg, and its curve dip into its
                # lowest plate - the opening came out two cells short, a 1 x 6 arch's 4 as 2.)
                row0 = _foot_cells(flat, m0, part + ".dat", ax)
                full = sorted({pos(c_) for L in fc for c_ in fc[L]})
                gaps = [t for t in range(full[0], full[-1] + 1) if t not in row0]
                if not row0 or not gaps or gaps != list(range(gaps[0], gaps[-1] + 1)):
                    continue
                ow = len(gaps)
                # how high it is open: the levels from the bottom where the shape reaches well into none of the
                # cells over the opening (1.5 LDU, as the legs)
                fc15 = filled_cells(flat, m0, name=part + ".dat", studs=up0, margin=1.5)
                oh = 0
                for L in range(L0, max(fc15) + 1):
                    if all((t not in {pos(c_) for c_ in fc15.get(L, ())}) for t in gaps):
                        oh += 1
                    else:
                        break
                tried.append(f"{part}: opening {ow} wide, {oh} high")
                if ow != w:
                    break
                if not made(part, acol) and str(o_["arch"]).lower() == "auto":
                    break
                # (auto: an arch that stays under the wall's top - over an opening as high as the wall a tall arch
                # stood above it, into the roof: the castle's #6, 15254 at levels 11 to 17 on a wall to 15)
                reach = (hi_l - oh - L0) + max(fc) + 1
                if reach > top and str(o_["arch"]).lower() == "auto":
                    tried[-1] += f" - it would reach level {reach}, over the wall's top at {top}"
                    break
                r0 = min((c_[1] if ax == "x" else c_[0]) for L in fc for c_ in fc[L])
                found = (part, turn, gaps[0], oh, fc, L0, r0)
                break
            if found:
                break
        if not found:
            return dict(error=f"no arch for an opening {w} wide" + (f" (tried {'; '.join(tried)})" if tried else "") +
                              ": arch=\"auto\" knows openings 1, 2, 4, 6 and 10 cells wide - make the opening one "
                              "of those, or name an arch with an opening that wide")
        part, turn, g0, oh, fc, L0, r0 = found
        if hi_l - oh < lo_l:
            return dict(error=f"the opening is {hi_l - lo_l} levels high and {part}'s own opening is {oh}: make the "
                              f"opening at least as high")
        base_lv = hi_l - oh - L0
        if base_lv + max(fc) + 1 > top:
            over_top.append(dict(arch=part, reaches_level=base_lv + max(fc) + 1, wall_top=top,
                                 why="the arch named stands over the wall's top: make the opening lower, or the wall "
                                     "higher (courses=), or name a lower arch - arch=\"auto\" picks one that fits"))
        for r in range(T):
            # moved from where grid0 put it (cell [0, 0]) so that its opening starts at the opening's first cell
            d_along, d_across = t0 - g0, (f + r) - r0
            m_ = pose(part, turn, d_along, d_across, base_lv) if ax == "x" else pose(part, turn, d_across, d_along, base_lv)
            # its studs counted as filling the level over them, the plates over them stood a plate above, held
            # by nothing
            fc_w = filled_cells(scope.flat(part + ".dat") or s.lib.flat(part + ".dat"), m_, name=part + ".dat",
                                studs=arch_studs(part))
            owner = f"arch{len(arch_plan)}"
            fills.append((owner, fc_w))
            lvls = sorted(fc_w)
            arch_plan.append(dict(owner=owner, part=part, color=acol, m=m_, levels=[lvls[0], lvls[-1] + 1],
                                  opening_levels=[base_lv + L0, base_lv + L0 + oh]))

    # occupancy along each strip, level by level: from the first cell a part fills on the strip to its last
    taken = {}
    anything = {}                                        # level -> cells filled by anything (for "under it")
    for owner, fc in fills:
        for L, cs_ in fc.items():
            if L < level - 1 or L > top:
                continue
            anything.setdefault(L, set()).update(cs_)
            for ax, f in strips:
                ts = [c_[0] if ax == "x" else c_[1] for c_ in cs_
                      if f <= (c_[1] if ax == "x" else c_[0]) <= f + T - 1]
                if not ts:
                    continue
                a_, b_ = span_of[(ax, f)]
                for t in range(max(min(ts), a_), min(max(ts), b_) + 1):
                    taken.setdefault((ax, f, L), {}).setdefault(t, owner)

    # what the wall stands on outside its own model: a submodel placed once in the scene (a tower built on a roof
    # that is a model of its own) had its whole bottom course said `unsupported` - a post office's designer,
    # round 34. The scene's parts just under the wall's bottom course, in this model's own coordinates
    mname_ = s._model_name(model) if model else s.main
    if mname_ != s.main:
        try:
            from .scene import _frame_in_main
            Mx_, at_ = _frame_in_main(s, model, path=True)
            if Mx_ is not None and at_:
                Mi_ = np.linalg.inv(Mx_)
                ins_m, own_m = s._instances_of(s.main)
                for ins, o in zip(ins_m, own_m):
                    if o == at_ or o.startswith(at_ + "."):
                        continue                    # (the wall's own model, where it stands)
                    f_ = scope.flat(ins.part) if ins.role in ("part", "chain") else None
                    if f_ is None or not len(f_.tris):
                        continue
                    m_ = Mi_ @ np.asarray(ins.m, float)
                    lo, hi = f_.bbox()
                    cs_ = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                    cw = cs_ @ m_[:3, :3].T + m_[:3, 3]
                    if cw[:, 0].max() < X0 or cw[:, 0].min() > X1 or cw[:, 2].max() < Z0 or cw[:, 2].min() > Z1 or \
                            cw[:, 1].max() < -8.0 * level or cw[:, 1].min() > Y1:
                        continue
                    import copy as _copy
                    ins2 = _copy.copy(ins)
                    ins2.m = m_
                    fc_ = filled_cells(f_, m_, name=ins.part, studs_up=studs_up(ins2))
                    if fc_ and (level - 1) in fc_:
                        anything.setdefault(level - 1, set()).update(fc_[level - 1])
        except Exception:
            pass

    def hole_at(ax, f, t, L):
        for x0_, x1_, z0_, z1_, l0_, l1_ in holes:
            if not (l0_ <= L < l1_):
                continue
            for r in range(T):
                i, k = cell_at(ax, f, t, r)
                if x0_ <= i <= x1_ and z0_ <= k <= z1_:
                    return True
        return False

    def blocked_at(ax, f, t, L):
        """'opening', the owner that stands there, or None."""
        if hole_at(ax, f, t, L):
            return "opening"
        return taken.get((ax, f, L), {}).get(t)

    # ---- the snot runs: (course, strip, t0, t1, face)
    snots = []
    for e in snot or []:
        try:
            cs_ = e["courses"] if isinstance(e["courses"], list) else [e["courses"], e["courses"]]
            (a0, b0), (a1, b1) = e["cells"]
            face = str(e["face"]).strip().lower()
        except Exception:
            return dict(error='snot is [{"courses": [from, to], "cells": [[i, k], [i, k]], "face": "-z"}, ...]')
        x0_, x1_, z0_, z1_ = min(a0, a1), max(a0, a1), min(b0, b1), max(b0, b1)
        # the line it lies in: the face says which way (a run of one cell lies in either)
        axes_ = ["x", "z"] if face in ("+z", "-z") else ["z", "x"] if face in ("+x", "-x") else (
            ["x", "z"] if z0_ == z1_ else ["z", "x"])
        st = None
        for ax_ in axes_:
            st = strip_of("x", z0_, z1_, x0_, x1_) if ax_ == "x" else strip_of("z", x0_, x1_, z0_, z1_)
            if st is not None:
                break
        if st is None:
            runs_ = [f"along x: k={f} to {f + T - 1}, i={span_of[(ax, f)][0]} to {span_of[(ax, f)][1]}" if ax == "x"
                     else f"along z: i={f} to {f + T - 1}, k={span_of[(ax, f)][0]} to {span_of[(ax, f)][1]}"
                     for ax, f in strips]
            return dict(error=f"snot cells {e['cells']} are not in one of the wall's lines (cells from one end to the "
                              f"other of a run, one or more): the lines are " + "; ".join(runs_))
        if (st[0] == "x") != (face in ("+z", "-z")):
            return dict(error=f"snot face {face!r}: the studs of a wall along {st[0]} point "
                              f"{'+z or -z' if st[0] == 'x' else '+x or -x'}")
        t0_, t1_ = (x0_, x1_) if st[0] == "x" else (z0_, z1_)
        snots.append((min(cs_), max(cs_), st, t0_, t1_, face))

    def snot_face(c, ax, f, t):
        for c0, c1, st, t0_, t1_, face in snots:
            if c0 <= c <= c1 and st == (ax, f) and t0_ <= t <= t1_:
                return face
        return None

    # parts by kind and length, and the turn that lays each along a line
    def table(kind, tex):
        if kind == "plate":
            return PLATE_1XN if T == 1 else PLATE_2XN
        if T == 2:
            return BRICK_2XN
        if tex in TEXTURES:
            return {**BRICK_1XN, **TEXTURES[tex]}
        return BRICK_1XN

    def lens_in(tab, c_):
        got = sorted((L for L, p in tab.items() if made(p, c_)), reverse=True)
        if longest and int(longest) > 0:
            # (no brick longer than that: more parts for a facade, in a colour with no textured face - a lifeguard
            # station's designer, short of its part count in red, round 34)
            got = [L for L in got if L <= int(longest)] or got[-1:]
        return got or sorted(tab, reverse=True), bool(got)

    def turn_for(part, ax, L, face=None, t_=None):
        T_ = T if t_ is None else t_
        for turn in (0, 90, 180, 270):
            g = grid0(part, turn)
            if g.get("error") or not g.get("occupies"):
                continue
            occ = g["occupies"]
            di, dk = occ[1][0] - occ[0][0] + 1, occ[1][1] - occ[0][1] + 1
            if (ax == "x" and (di, dk) == (L, T_)) or (ax == "z" and (di, dk) == (T_, L)):
                if face is None or (g.get("faces") or {}).get("side_studs_toward") == face:
                    return turn, occ[0]
        return None, None

    rng = random.Random(seed)
    jumped = set()                                       # the studs between two cells a jumper was laid on
    tops_between = set()                                 # (level, i, k, ax): the jumpers' own studs, for the course above
    plan_rows, todo, left, unsup, cant = [], [], {}, [], []
    plate_fills, colour_count = 0, {}
    masonry_n, masonry_plain = [0, 0], {}               # bricks of masonry layers, of them with the face; plain by colour
    joints_below, laid_below = {}, set()
    lv = level
    not_made = set()
    for li, (kind, H, c, lcol, tex, banded) in enumerate(layers):
        joints_here, laid_here = {}, set()
        for ax, f, a, b in lines(li):
            if b < a:
                continue
            free, part_free = [], {}
            for t in range(a, b + 1):
                bl = [blocked_at(ax, f, t, L) for L in range(lv, lv + H)]
                if not any(bl):
                    free.append(True)
                    continue
                free.append(False)
                why = next(x for x in bl if x)
                for r in range(T):
                    i, k = cell_at(ax, f, t, r)
                    left.setdefault(why, set()).add((i, k, lv, H))
                if kind == "brick":
                    # a frame standing a plate or two off the courses: plates under it, or over it
                    fb = next((j for j, x in enumerate(bl) if x), H)
                    ft = next((j for j, x in enumerate(reversed(bl)) if x), H)
                    if ft and bl[H - 1 - ft] == "opening":
                        ft = 0                          # (nothing to stand on over an opening)
                    if fb + ft < H and (fb or ft):
                        part_free[t] = (fb, ft, bl)
            below = joints_below.get((ax, f), set())
            # where a joint of this course would come down on a stud between two cells (a window's, a jumper's)
            avoid = set()
            for (L_, i_, k_, a_) in set(between) | tops_between:
                if L_ != lv or a_ != ax:
                    continue
                if ax == "x" and f <= k_ < f + T:
                    avoid.add(i_ + 1)
                elif ax == "z" and f <= i_ < f + T:
                    avoid.add(k_ + 1)

            def held(t, lv_=lv, c_=li):
                for r in range(T):
                    i, k = cell_at(ax, f, t, r)
                    if (i, k) in laid_below:
                        return True
                    if lv_ in (0,) and c_ == 0:
                        return True
                    if (i, k) in anything.get(lv_ - 1, set()):
                        return True
                return False
            tab = table(kind, tex)
            mlens = set()
            if tex in TEXTURES and kind == "brick" and T == 1:
                # the face where this colour has it, the plain brick of a length where it has not
                TX = TEXTURES[tex]
                mlens = {L for L, p in TX.items() if made(p, lcol)}
                tab = {L: (TX[L] if L in mlens else BRICK_1XN.get(L) or TX[L])
                       for L in sorted(set(BRICK_1XN) | set(TX))}
            lens, ok_colour = lens_in(tab, lcol)
            txt, t = [], a
            while t <= b:
                if not free[t - a]:
                    g = t
                    while g <= b and not free[g - a]:
                        g += 1
                    txt.append(f"_{g - t}")
                    t = g
                    continue
                g = t
                while g <= b and free[g - a]:
                    g += 1
                # the run t..g-1, cut where studs on the side begin and end
                pieces_, u = [], t
                while u < g:
                    sf = snot_face(c, ax, f, u) if kind == "brick" and c is not None else None
                    v = u
                    while v < g and (snot_face(c, ax, f, v) if kind == "brick" and c is not None else None) == sf:
                        v += 1
                    pieces_.append((u, v, sf))
                    u = v
                for u, v, sf in pieces_:
                    n = v - u
                    # corner stones at the ends of each line: a brick two long in the quoins' colour - one long,
                    # or none, in a course where the stones would take the cells beside an opening and leave
                    # the brick across it nothing to stand on
                    qlens = lens_in(table(kind, "plain"), qcol)[0] \
                        if (qcol is not None and sf is None and kind == "brick") else []
                    tries = [q_ for q_ in (2, 1) if q_ in qlens]
                    tries = tries + [0] if tries else [0]
                    first = None
                    for qL in tries:
                        segs = []                               # (start, L, part, colour, turn-face, quoin)
                        q_lo, q_hi = u, v
                        ends = (u == a, v - 1 == b)
                        if qL and ends[0] and n >= qL:
                            segs.append((u, qL, None, qcol, None, True))
                            q_lo = u + qL
                        if qL and ends[1] and (v - q_lo) >= qL:
                            segs.append((v - qL, qL, None, qcol, None, True))
                            q_hi = v - qL
                        seq, tabk = None, tab
                        if q_hi > q_lo:
                            if sf is not None:
                                sl, ok_s = lens_in(SNOT_1XN, lcol)
                                seq = _seq(q_hi - q_lo, sl, q_lo, below, held, fewest, avoid=avoid)
                                tabk = SNOT_1XN
                            else:
                                # masonry: the face on as many bricks as the colour allows (a plain brick costs
                                # as much as five more parts), unless the fewest parts were asked for
                                seq = _seq(q_hi - q_lo, lens, q_lo, below, held, fewest,
                                           plain_cost=((0.3 if fewest else 5.0) if mlens else None),
                                           textured=mlens, avoid=avoid)
                        got = (segs, q_lo, q_hi, seq, tabk)
                        first = first or got
                        hung = any(not any(held(st_ + q) for q in range(L))
                                   for st_, L in [(x_[0], x_[1]) for x_ in segs] + [(q_lo + o_, L_) for o_, L_ in seq or ()])
                        # (a corner stone whose end comes down on a stud between two cells - a jumper's over an
                        # arched window - leaves its ends and the next brick's on it: a shorter stone, or none;
                        # a post office's masonry tower over 30044 windows, round 34)
                        on_stud = bool(qL) and ((ends[0] and (u + qL) in avoid) or (ends[1] and (v - qL) in avoid))
                        if (seq is not None or q_hi <= q_lo) and not hung and not on_stud:
                            break
                    else:
                        got = first
                    segs, q_lo, q_hi, seq, tabk = got
                    if q_hi > q_lo:
                        if seq is None:
                            cant.append(dict(level=lv, cells=[list(cell_at(ax, f, q_lo)), list(cell_at(ax, f, q_hi - 1))],
                                             why=f"no {'brick' if kind == 'brick' else 'plate'} of a length that fits"))
                            txt.append(f"_{n}")
                            continue
                        for off, L in seq:
                            segs.append((q_lo + off, L, tabk[L], None, sf, False))
                    for st_, L, part, ccol, sf_, isq in sorted(segs):
                        if part is None:
                            part = table(kind, "plain")[L]
                        # the colour: corner stone, band, or a draw from the mix
                        if ccol is None:
                            ccol = lcol
                            if mixc and not banded:
                                order = []
                                pool = list(mixc)
                                while pool:
                                    x = rng.random() * sum(w_ for _, w_ in pool)
                                    acc = 0.0
                                    for q_, (cc, w_) in enumerate(pool):
                                        acc += w_
                                        if x <= acc:
                                            order.append(cc)
                                            pool.pop(q_)
                                            break
                                ccol = next((cc for cc in order if made(part, cc)), lcol)
                        if not made(part, ccol):
                            # (a masonry length not made in this colour: the plain brick of that length)
                            plain_ = table(kind, "plain").get(L)
                            if plain_ and made(plain_, ccol):
                                part = plain_
                            else:
                                not_made.add((part, ccol))
                        if tex in TEXTURES and kind == "brick" and sf_ is None and not isq:
                            masonry_n[0] += 1
                            if part in TEXTURES[tex].values():
                                masonry_n[1] += 1
                            else:
                                masonry_plain[ccol] = masonry_plain.get(ccol, 0) + 1
                        if sf_ is not None and T == 2:
                            # a wall two thick: the brick with side studs on the face's row, a plain 1 x N behind it
                            # (the 2 x N courses above and below tie the two)
                            rf = 0 if sf_ in ("-z", "-x") else T - 1
                            back = BRICK_1XN.get(L)
                            bcol = ccol if (back and made(back, ccol)) else lcol
                            t_s, _ = turn_for(part, ax, L, sf_, t_=1)
                            t_b, _ = turn_for(back, ax, L, None, t_=1) if back else (None, None)
                            if t_s is None or t_b is None:
                                cant.append(dict(level=lv, cells=[list(cell_at(ax, f, st_, rf))],
                                                 why=f"{part} does not lie along the line facing {sf_}"))
                                continue
                            hold_ = any(held(st_ + q) for q in range(L))
                            for pt_, tn_, r_, cc_, sn_ in ((part, t_s, rf, ccol, True), (back, t_b, 1 - rf, bcol, False)):
                                i, k = cell_at(ax, f, st_, r_)
                                o0 = grid0(pt_, tn_)["occupies"][0]
                                todo.append(dict(part=pt_, color=cc_, m=pose(pt_, tn_, i - o0[0], k - o0[1], lv), lv=lv,
                                                 L=L, ax=ax, held=hold_, snot=sn_, layer=li, quoin=False))
                                colour_count[cc_] = colour_count.get(cc_, 0) + 1
                            for q in range(L):
                                for r in range(T):
                                    laid_here.add(cell_at(ax, f, st_ + q, r))
                            joints_here.setdefault((ax, f), set()).update((st_, st_ + L))
                            txt.append("s" + str(L))
                            continue
                        turn, _ = turn_for(part, ax, L, sf_)
                        if turn is None:
                            cant.append(dict(level=lv, cells=[list(cell_at(ax, f, st_))], why=f"{part} does not lie along the line"))
                            continue
                        i, k = cell_at(ax, f, st_)
                        # the cell turn_for's occupancy starts at, for a turned part, is not [0, 0]: shift back
                        o0 = grid0(part, turn)["occupies"][0]
                        hold_ = any(held(st_ + q) for q in range(L))
                        todo.append(dict(part=part, color=ccol, m=pose(part, turn, i - o0[0], k - o0[1], lv), lv=lv,
                                         L=L, ax=ax, held=hold_, snot=sf_ is not None, layer=li, quoin=isq))
                        colour_count[ccol] = colour_count.get(ccol, 0) + 1
                        for q in range(L):
                            for r in range(T):
                                laid_here.add(cell_at(ax, f, st_ + q, r))
                        joints_here.setdefault((ax, f), set()).update((st_, st_ + L))
                        txt.append(("q" if isq else "s" if sf_ else "") + str(L))
                t = g
            # plates under (or over) what stands a plate or two off the courses
            for j in range(H):
                for which in ("under", "over"):
                    run = [t for t, (fb, ft, bl) in sorted(part_free.items())
                           if (which == "under" and fb > j) or (which == "over" and ft > j)]
                    if not run:
                        continue
                    lv_p = lv + j if which == "under" else lv + H - 1 - j
                    groups, cur = [], [run[0]]
                    for t in run[1:]:
                        if t == cur[-1] + 1:
                            cur.append(t)
                        else:
                            groups.append(cur)
                            cur = [t]
                    groups.append(cur)
                    plens, _ = lens_in(PLATE_1XN if T == 1 else PLATE_2XN, lcol)
                    plens1, _ = lens_in(PLATE_1XN, lcol)
                    studs_between = set(between) | tops_between
                    for gr in groups:
                        # (a wall two thick over such a stud, or over a jumper's: its two rows laid apart in 1 x n
                        # plates, the jumper in the row the stud is in - a 2 x n plate laid over a 30044's stud ran
                        # into it, round 35)
                        rows_ = [None]
                        # (the stud at this level, or under the plate under it: a jumper laid there next has its
                        # own stud between the cells)
                        if T == 2 and any((L_, *cell_at(ax, f, t_, r_), ax) in studs_between
                                          for L_ in (lv_p, lv_p - 1) for t_ in gr for r_ in range(T)):
                            rows_ = list(range(T))
                        for row_ in rows_:
                            T_, r0 = (T, 0) if row_ is None else (1, row_)
                            plens_ = plens if row_ is None else plens1
                            # (a stud between two of its cells: a jumper over the two, the rest round it)
                            segs_, q, u0 = [], 0, 0
                            while q < len(gr) - 1:
                                if T_ == 1 and (lv_p, *cell_at(ax, f, gr[q], r0), ax) in between:
                                    if q > u0:
                                        segs_ += [(u0 + o_, L_, None) for o_, L_ in
                                                  (_seq(q - u0, plens_, gr[u0], set(), None, True) or [])]
                                    segs_.append((q, 2, JUMPER))
                                    jumped.add((lv_p, *cell_at(ax, f, gr[q], r0), ax))
                                    tops_between.add((lv_p + 1, *cell_at(ax, f, gr[q], r0), ax))
                                    q += 2
                                    u0 = q
                                else:
                                    q += 1
                            if u0 < len(gr):
                                segs_ += [(u0 + o_, L_, None) for o_, L_ in
                                          (_seq(len(gr) - u0, plens_, gr[u0], set(), None, True) or [])]
                            for off, L, jp in segs_:
                                part = jp if jp and made(jp, lcol) else (PLATE_1XN if T_ == 1 else PLATE_2XN)[L]
                                if jp and part != jp:
                                    not_made.add((jp, lcol))
                                    part = jp
                                turn, _ = turn_for(part, ax, L, t_=T_)
                                if turn is None:
                                    continue
                                i, k = cell_at(ax, f, gr[0] + off, r0)
                                o0 = grid0(part, turn)["occupies"][0]
                                hold_ = True if (which == "over" or j > 0) else any(held(gr[0] + off + q)
                                                                                    for q in range(L))
                                todo.append(dict(part=part, color=lcol, m=pose(part, turn, i - o0[0], k - o0[1], lv_p),
                                                 lv=lv_p, L=L, ax=ax, held=hold_, snot=False, layer=li, quoin=False))
                                plate_fills += 1
                                if which == "over" and j == 0:
                                    # (the top of the course: what is laid next stands on it)
                                    for q in range(L):
                                        for r in (range(T) if row_ is None else [row_]):
                                            laid_here.add(cell_at(ax, f, gr[0] + off + q, r))
            if len(plan_rows) < 60:
                rows_ = f"k={f}" if T == 1 else f"k={f}..{f + T - 1}"
                cols_ = f"i={f}" if T == 1 else f"i={f}..{f + T - 1}"
                plan_rows.append(dict(level=lv, line=(f"{rows_}, i {a}..{b}" if ax == "x" else f"{cols_}, k {a}..{b}"),
                                      bricks=" ".join(txt)))
        joints_below, laid_below = joints_here, laid_here
        lv += H

    # ---- the reply
    by_part = {}
    for d in todo:
        by_part[d["part"]] = by_part.get(d["part"], 0) + 1
    for a_ in arch_plan:
        by_part[a_["part"]] = by_part.get(a_["part"], 0) + 1
    out = dict(bricks=len(todo), by_part=by_part, top_level=top, courses=plan_rows)
    if thick > 1:
        out["thick"] = thick
    ones = {}
    for d in todo:
        if d["L"] == 1 and T == 1 and not d["snot"]:
            c_ = tuple(np.round(d["m"][[0, 2], 3]).astype(int))
            ones[c_] = ones.get(c_, 0) + 1
    tall = [c_ for c_, n_ in ones.items() if n_ >= 3]
    if tall:
        out["columns_of_1x1"] = dict(
            n=len(tall), bricks=sum(ones[c_] for c_ in tall),
            why="a gap one cell wide beside an opening or a corner can only be filled by 1 x 1 bricks stacked on "
                "each other, held by nothing sideways: move the opening so that two cells or none are left, or "
                "tie the column in with a plate course (bands=[{\"plates\": 1, \"after\": <course>}]) every few bricks")
    base_lens, ok_ = lens_in(table("plate" if plates else "brick", "plain"), col)
    if ok_ and len(base_lens) < len(table("plate" if plates else "brick", "plain")):
        out["lengths_in_this_colour"] = sorted(base_lens)
    elif not ok_:
        out["note"] = (f"no set inventory has a {'1' if T == 1 else '2'} x N {'plate' if plates else 'brick'} in this "
                       f"colour: every length was used all the same - bom() will list them as not made")
    if not_made:
        out["not_made_in_that_colour"] = sorted({f"{p} in {s.lib.colours.name(c_)}" for p, c_ in not_made})[:12]
    if masonry_n[0] and masonry_n[1] * 2 < masonry_n[0]:
        tx_name = bricks if bricks in TEXTURES else next((b_.get("bricks") for b_ in (bands or [])
                                                          if b_.get("bricks") in TEXTURES), "masonry")
        TX = TEXTURES[tx_name]
        made_as = {s.lib.colours.name(c_): [f"1 x {L} ({p})" for L, p in sorted(TX.items()) if made(p, c_)]
                   or "none" for c_ in masonry_plain}
        out["masonry_face" if tx_name == "masonry" else "log_face"] = dict(
            bricks_with_it=masonry_n[1], of=masonry_n[0], made_in_these_colours_as=made_as,
            why=(f"the {'masonry face' if tx_name == 'masonry' else 'log brick'} is made only in some lengths and "
                 f"colours: the rest of these courses are plain bricks - pick a colour that has 1 x 4 ({TX[4]}) as "
                 f"well as 1 x 2 ({TX[2]}), or keep it for a band"))
        if masonry_n[1] == 0:
            # (none at all: said where a wall's reply is read first - an ice-cream shop's designer looked for
            # `laid_plain`, found None, and took the yellow wall for masonry, round 34)
            both_ = []
            try:
                both_ = [s.lib.colours.name(c_) for c_ in sorted(s.lib.colours.by_code)
                         if made(TX[2], c_) and made(TX[4], c_)][:10]
            except Exception:
                both_ = []
            out["warning"] = (f"bricks={tx_name!r}: not one of its {masonry_n[0]} bricks has the "
                              f"{'masonry face' if tx_name == 'masonry' else 'log face'} - "
                              f"{', '.join(made_as)} {'has' if len(made_as) == 1 else 'have'} no such brick, so the "
                              f"wall is plain" + (f" (both lengths are made in {', '.join(both_)})" if both_ else ""))
    if tex_dropped:
        out["laid_plain"] = (f"bricks=\"{tex_dropped}\" is for walls one stud thick (no 2 x N brick has that face): "
                             f"this wall two thick is laid in plain bricks - a facade of {tex_dropped} goes on a wall "
                             f"one thick")
    if mixc or qcol is not None or cbands or pbands:
        out["colours"] = {s.lib.colours.name(k_): v for k_, v in sorted(colour_count.items(), key=lambda kv: -kv[1])}
    if plate_fills:
        out["plates_round_what_stands_off_the_courses"] = plate_fills
    if over_top:
        out["arch_over_the_wall_top"] = over_top
    if jumped:
        out["jumpers_on_a_stud_between_cells"] = dict(
            n=len(jumped), part=JUMPER,
            why="what stands under them has its one stud between two cells (a 30044 window): a jumper's hole under "
                "its middle takes it - a 1 x 2 plate there would be on nothing")
    under_ = []
    for (L_, i_, k_, ax_) in sorted(between):
        if (L_, i_, k_, ax_) in jumped or not (level <= L_ < top):
            continue
        for ax, f in strips:
            if ax != ax_:
                continue
            t_ = i_ if ax == "x" else k_
            # (a wall two thick too: the stud in either of its rows)
            if not (f <= (k_ if ax == "x" else i_) < f + T) or not (span_of[(ax, f)][0] <= t_ and
                                                                    t_ + 1 <= span_of[(ax, f)][1]):
                continue
            if not blocked_at(ax, f, t_, L_) and not blocked_at(ax, f, t_ + 1, L_):
                under_.append(dict(cells=[[i_, k_], [i_ + 1, k_] if ax == "x" else [i_, k_ + 1]], level=L_))
    if under_:
        out["laid_over_a_stud_between_cells"] = dict(
            at=under_[:12], why="a part here has its one stud between two cells (a 30044 window) and the course laid on "
                                "it is bricks, which nothing joins there: stand the part a plate lower or higher, so "
                                f"that a plate goes over it - the wall lays a jumper ({JUMPER}) on such a stud")
    owners_to_ids = {}
    if left:
        out["left_open"] = [dict(because=("opening" if o == "opening" else f"{o} stands there"),
                                 cells=len({(x[0], x[1], x[2]) for x in v}),
                                 levels=[min(x[2] for x in v), max(x[2] + x[3] for x in v)])
                            for o, v in sorted(left.items(), key=lambda kv: str(kv[0]))][:30]
    if cant:
        out["could_not_fill"] = cant[:20]
    if dry_run:
        out["dry_run"] = "nothing was placed"
        if arch_plan:
            out["arches"] = [dict(part=a_["part"], levels=a_["levels"], opening_levels=a_["opening_levels"]) for a_ in arch_plan]
        nu = sum(1 for d in todo if not d["held"])
        if nu:
            out["unsupported"] = f"{nu} bricks would have nothing under them"
        return out
    if not todo and not arch_plan:
        return dict(error="nothing to lay: every cell of the wall's line is taken or left open", **out)
    s._snapshot()
    ids = []
    for d in todo:
        rid = s._add_raw(d["part"] + ".dat", d["color"], d["m"], model or None, step or None)
        d["id"] = rid
        ids.append(rid)
        if not d["held"]:
            unsup.append(rid)
    arch_ids = []
    for a_ in arch_plan:
        rid = s._add_raw(a_["part"] + ".dat", a_["color"], a_["m"], model or None, step or None)
        owners_to_ids[a_["owner"]] = rid
        arch_ids.append(dict(id=rid, part=a_["part"], levels=a_["levels"], opening_levels=a_["opening_levels"]))
    if arch_ids:
        out["arches"] = arch_ids
        for x in out.get("left_open", []):
            for o, rid in owners_to_ids.items():
                x["because"] = x["because"].replace(f"{o} stands there", f"{rid} (the arch) stands there")
    # the order of building: a brick under a frame that was put first has to come before the frame, or it
    # could not be laid (the frames go in first so that the wall can leave room for them)
    moved_steps = []
    try:
        mdl_ = s.model(model or None)
        lvl_of = {d["id"]: d["lv"] for d in todo}
        mine_ = set(ids)
        for o_, cells_ in left.items():
            if o_ == "opening" or o_ in owners_to_ids:
                continue
            bottom = min(c_[2] for c_ in cells_)
            under = [r_ for r_ in mdl_.refs if r_.id in mine_ and lvl_of[r_.id] + 1 <= bottom]
            if not under:
                continue
            rest = [r_ for r_ in mdl_.refs if r_ not in under]
            k_ = next((n_ for n_, r_ in enumerate(rest) if r_.id == o_), None)
            if k_ is not None:
                mdl_.refs = rest[:k_] + under + rest[k_:]
                for r_ in under:
                    if r_.step > rest[k_].step:
                        r_.step = rest[k_].step
                        moved_steps.append(r_.id)
                mine_ -= {r_.id for r_ in under}
        s._doc_cache = None
    except Exception:
        pass
    out["ids"] = ids                    # every one: a script steps them (first and last of 366 lost 270)
    if len(layers) > 1:
        by_lv = {}
        for d in todo:
            by_lv.setdefault(d["lv"], []).append(d["id"])
        out["ids_by_course"] = [dict(level=lv_, ids=by_lv[lv_]) for lv_ in sorted(by_lv)]
    sn = {}
    for d in todo:
        if d["snot"]:
            sn.setdefault(d["lv"], []).append(d["id"])
    if sn:
        out["snot_ids"] = [i_ for lv_ in sorted(sn) for i_ in sn[lv_]]
        if len(sn) > 1:
            out["snot_ids_by_course"] = [dict(level=lv_, ids=v) for lv_, v in sorted(sn.items())]
        out["snot_note"] = ("bricks with studs on the side, facing out: build on them with place_on_grid(part, "
                            "cell=[i, k], on=<one of these ids>) - cells counted on that brick's side studs")
    if moved_steps:
        out["steps_changed"] = dict(n=len(moved_steps), ids=moved_steps[:20],
                                    why="these bricks lie under a frame that was placed in an earlier step: they were "
                                        "given that step, or they could not be laid once the frame is there")
    if unsup:
        out["unsupported"] = dict(ids=unsup[:30], what="nothing under these when they were laid: an opening wider than "
                                                         "the bricks that cross it - bridge it with a longer brick or a plate")
    chk = s.check(model or None)
    mine = set(ids) | {a_["id"] for a_ in arch_ids}
    cols = [c_ for c_ in chk.get("collisions", []) if c_["a"].split(".")[0] in mine or c_["b"].split(".")[0] in mine]
    out["pieces"] = chk.get("pieces")
    out["collisions"] = [dict(a=c_["a"], b=c_["b"], depth=c_.get("depth")) for c_ in cols[:20]]
    try:
        mname_ = s._model_name(model) if model else s.main
    except Exception:
        mname_ = s.main
    if mname_ != s.main and mine:
        # (laid in a submodel - a storey: what it meets where the submodel stands, as the other laying tools say.
        # A station's wall put its jumpers into the slab of the floor above, placed in another submodel, and the
        # wall's own check said nothing - round 32)
        try:
            sc_ = s._in_the_scene(mname_, set(mine))
        except Exception:
            sc_ = {}
        if sc_:
            out["in_the_scene"] = sc_
    out["rev"] = s.rev
    return out
