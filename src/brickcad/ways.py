"""Where a building meets the street: its doors and gates, and the vehicles that must drive out of it - what stands
in front of each, and how wide and high the way is against a figure and against each vehicle.

A seaside town's merge brought six blocks into one scene and widened a railing's opening by hand: the lifeguard
station's rescue truck, 4.8 studs across its wheels, faced a 4-stud gap on its way to the beach, and the merge found
it by measuring with list_parts(box=) (round 34). Here the way is probed with boxes against the parts' meshes -
shrunk as the checks have them, so what only touches does not stand in the way - half a stud at a time out from
each door, and across it in probes 2 LDU wide where something stands in it."""
from __future__ import annotations

import re

import coal
import numpy as np

from .collide import DELTA, Collider

UP = np.array([0.0, -1.0, 0.0])
FIGURE = (60.0, 104.0)        # a figure's way through, LDU: 3 studs (its arms, hands turned in - 64 hand to hand as
                              # minifig() puts one down) and 104 feet to hair
STEP_OK = 9.0                 # LDU: a step a figure walks up or down (a plate and a bit)
STEP_SAID = 12.0              # LDU: a step from the sill this high or deep is said (a plate either way is not)
STEP_OUT = 40.0               # LDU: the way a figure needs clear to step out of a door (two studs)
UPSTAIRS = 72.0               # LDU over its block's foot: a door upstairs (three bricks)
SLICE = 10.0                  # LDU: the way probed half a stud at a time
SCAN = 2.0                    # LDU: the probes that find the free stretches across a way
SIDE = 60.0                   # LDU: how far past a doorway's jambs a way's free stretches are looked for
ROOM = 480.0                  # LDU: walls this close on three sides (and a ceiling) make a side of a door "inside"
DOOR_FRAME = re.compile(r"^door\b.*\bframe\b|^door frame\b", re.I)
GATE = re.compile(r"^gate\b|\bstables gate\b|\bpanel\b.*\bwith gate\b", re.I)
_OPENINGS: dict = {}


def _dir_name(v) -> str:
    """'+x', '-z' ... of a horizontal direction along an axis, else [x, 0, z]."""
    v = np.asarray(v, float)
    k = 0 if abs(v[0]) >= abs(v[2]) else 2
    if abs(v[k]) > 0.9999:
        return ("+" if v[k] > 0 else "-") + "xz"[k // 2]
    return str([round(float(v[0]), 3), 0, round(float(v[2]), 3)])


class Space:
    """Box probes against the parts of a model as they stand: which parts a box runs into. A box is given in a
    way's own frame F = (o, r, u): o a point on the floor, r across the way, u along it (both level, unit); a box
    spans rr across, hh up from o, dd along."""

    def __init__(self, s, mname, insts=None, owners=None):
        if insts is None:
            insts, owners = s._parts(mname)
        self.insts, self.owners = insts, owners
        scope = s.doc().scope
        self.scope = scope
        self.col = Collider(lambda ins: scope.flat(ins.part), s.an.cache)
        self.keys = [s.an._key(scope, i.part) for i in insts]
        self.lo, self.hi = self.col.aabbs(insts, self.keys, delta=DELTA)
        self.tlo, self.thi = self.col.aabbs(insts, self.keys, delta=0.0)
        self.solid = np.array([i.role in ("part", "chain") for i in insts], bool) & np.isfinite(self.lo).all(1)
        self.all = np.nonzero(self.solid)[0]
        self._obj, self._title = {}, {}

    def what(self, k) -> str:
        nm = self.insts[k].part
        if nm not in self._title:
            f = self.scope.file(nm)
            self._title[nm] = " ".join((f.title if f else "").lstrip("~=_ ").split())[:48]
        return self._title[nm]

    def figure_part(self, k) -> bool:
        return self.what(k).lower().startswith("minifig")

    def obj(self, k):
        o = self._obj.get(k)
        if o is None:
            got = self.col.obj(self.insts[k], self.keys[k], DELTA)
            o = self._obj[k] = got[0] if got and got[0] is not None else False
        return o or None

    @staticmethod
    def frame_box(F, rr, hh, dd):
        """(centre, rotation, half sizes) of a box in a way's frame."""
        o, r, u = F
        half = np.array([(rr[1] - rr[0]) / 2.0, (hh[1] - hh[0]) / 2.0, (dd[1] - dd[0]) / 2.0])
        c = o + r * ((rr[0] + rr[1]) / 2.0) + UP * ((hh[0] + hh[1]) / 2.0) + u * ((dd[0] + dd[1]) / 2.0)
        R = np.column_stack([r, UP, u])
        if np.linalg.det(R) < 0:
            R = np.column_stack([-r, UP, u])
        return c, R, half

    def near(self, F, rr, hh, dd, cand=None):
        """The parts whose boxes reach into that box (as cand for the probes within it)."""
        c, R, half = self.frame_box(F, rr, hh, dd)
        ext = np.abs(R) @ half
        idx = self.all if cand is None else np.asarray(cand, int)
        if not len(idx):
            return idx
        m = (self.lo[idx] <= c + ext).all(1) & (self.hi[idx] >= c - ext).all(1)
        return idx[m]

    def hits(self, F, rr, hh, dd, cand=None, skip=frozenset(), first=False) -> list[int]:
        c, R, half = self.frame_box(F, rr, hh, dd)
        if (half <= 1e-6).any():
            return []
        ext = np.abs(R) @ half
        idx = self.all if cand is None else np.asarray(cand, int)
        if not len(idx):
            return []
        m = (self.lo[idx] <= c + ext).all(1) & (self.hi[idx] >= c - ext).all(1)
        idx = idx[m]
        if not len(idx):
            return []
        box = coal.CollisionObject(coal.Box(*(2.0 * half)),
                                   coal.Transform3s(np.ascontiguousarray(R), np.ascontiguousarray(c)))
        out = []
        for k in idx:
            k = int(k)
            if k in skip:
                continue
            ob = self.obj(k)
            if ob is None:
                continue
            req, res = coal.CollisionRequest(), coal.CollisionResult()
            coal.collide(box, ob, req, res)
            if res.isCollision():
                out.append(k)
                if first:
                    break
        return out

    def stretches(self, F, r0, r1, hh, dd, cand=None, skip=frozenset()):
        """The free stretches across [r0, r1] at that height and depth: [(a, b, part left of it, part right of
        it)], found with probes SCAN wide (so each is short of the truth by less than SCAN at each end)."""
        xs = np.arange(r0, r1 - 1e-9, SCAN)
        got = [self.hits(F, (x, min(x + SCAN, r1)), hh, dd, cand=cand, skip=skip, first=True) for x in xs]
        runs, start = [], None
        for i, (x, h) in enumerate(zip(xs, got)):
            if not h and start is None:
                start = i
            if h and start is not None:
                runs.append((start, i))
                start = None
        if start is not None:
            runs.append((start, len(xs)))
        out = []
        for a, b in runs:
            left = got[a - 1][0] if a > 0 else None
            right = got[b][0] if b < len(xs) else None
            out.append((float(xs[a]), float(min(xs[b - 1] + SCAN, r1)), left, right))
        return out

    def ground(self, F, h0, d0, d1, rr=(-4.0, 4.0), below=30.0, above=STEP_OK, cand=None):
        """The top of what is under a way between d0 and d1, as a height over o: None when nothing is within
        `below` under h0 (found to 1 LDU)."""
        if not self.hits(F, rr, (h0 - below, h0 + above), (d0, d1), cand=cand, first=True):
            return None
        lo_, hi_ = h0 - below, h0 + above
        while hi_ - lo_ > 1.0:
            mid = (lo_ + hi_) / 2.0
            if self.hits(F, rr, (mid, h0 + above), (d0, d1), cand=cand, first=True):
                lo_ = mid
            else:
                hi_ = mid
        return lo_


def opening(sp: Space, k: int):
    """A door frame's free opening in its own axes - jamb to jamb across its local x, the threshold's top to the
    lintel's underside - kept per part: dict(x0, x1, h0, h1, dz) about the frame's bottom middle, or None when no
    figure's height is free through its middle."""
    key = sp.keys[k]
    if key in _OPENINGS:
        return _OPENINGS[key]
    ins = sp.insts[k]
    flat = sp.scope.flat(ins.part)
    out = None
    if flat is not None and len(flat.tris):
        p = np.asarray(flat.tris, float).reshape(-1, 3)
        lo_, hi_ = p.min(0), p.max(0)
        R = ins.m[:3, :3]
        cx, cz = (lo_[0] + hi_[0]) / 2.0, (lo_[2] + hi_[2]) / 2.0
        o = R @ np.array([cx, hi_[1], cz]) + ins.m[:3, 3]
        F = (o, R[:, 0] / np.linalg.norm(R[:, 0]), -R[:, 2] / np.linalg.norm(R[:, 2]))
        dz = (hi_[2] - lo_[2]) / 2.0
        H = hi_[1] - lo_[1]
        dd = (-dz - 1.0, dz + 1.0)
        only = [k]
        free = [not sp.hits(F, (-1.0, 1.0), (h, h + 2.0), dd, cand=only, first=True)
                for h in np.arange(0.0, H, 2.0)]
        best = None
        i = 0
        while i < len(free):
            if free[i]:
                j = i
                while j < len(free) and free[j]:
                    j += 1
                if best is None or (j - i) > (best[1] - best[0]):
                    best = (i, j)
                i = j
            else:
                i += 1
        if best and (best[1] - best[0]) * 2.0 >= 40.0:
            h0, h1 = best[0] * 2.0, min(best[1] * 2.0, H)
            hh = (h0 + 1.0, h1 - 1.0)
            half_w = (hi_[0] - lo_[0]) / 2.0 + 1.0

            def reach(sign):
                if not sp.hits(F, sorted((0.0, sign * half_w)), hh, dd, cand=only, first=True):
                    return half_w
                a, b = 0.5, half_w
                if sp.hits(F, sorted((0.0, sign * a)), hh, dd, cand=only, first=True):
                    return 0.0
                while b - a > 0.5:
                    mid = (a + b) / 2.0
                    if sp.hits(F, sorted((0.0, sign * mid)), hh, dd, cand=only, first=True):
                        b = mid
                    else:
                        a = mid
                return a
            x0, x1 = -reach(-1.0), reach(1.0)
            if x1 - x0 >= 20.0:
                out = dict(x0=float(x0), x1=float(x1), h0=float(h0), h1=float(h1), dz=float(dz), cx=float(cx),
                           cz=float(cz), yb=float(hi_[1]))
    _OPENINGS[key] = out
    return out


def _upright(m) -> bool:
    return abs(float(m[1, 1]) - 1.0) < 1e-3


def _side(sp, F, op, own):
    """How much a side of a doorway looks like the inside of a building: a ceiling over the way just past it, and
    walls within ROOM to the left, right and ahead at a figure's chest - 0 to 4."""
    x0, x1, h0, h1, dz = op["x0"], op["x1"], op["h0"], op["h1"], op["dz"]
    score = 0
    if sp.hits(F, (x0, x1), (h1 + 8.0, h1 + 160.0), (dz + 20.0, dz + 60.0), skip=own, first=True):
        score += 1
    hc = h0 + min(50.0, (h1 - h0) / 2.0)
    d = dz + 40.0
    for rr, dd in (((0.0, ROOM), (d - 4.0, d + 4.0)), ((-ROOM, 0.0), (d - 4.0, d + 4.0)),
                   ((-4.0, 4.0), (d, d + ROOM))):
        if sp.hits(F, rr, (hc - 4.0, hc + 4.0), dd, skip=own, first=True):
            score += 1
    return score


def _sky(sp, F, op, own, studs: float = 16.0):
    """Out from a doorway along F's u, a stud at a time from its first: how many studs out the sky opens over
    the way (nothing over its width up to a storey above the opening), before anything stands across its middle
    at a figure's chest - None if a wall comes first, or a ceiling goes on all the way. Figures are left out."""
    x0, x1, h0, h1, dz = op["x0"], op["x1"], op["h0"], op["h1"], op["dz"]
    hc = h0 + min(50.0, (h1 - h0) / 2.0)
    D = dz + studs * 20.0
    cand = sp.near(F, (min(x0, -4.0), max(x1, 4.0)), (hc - 4.0, h1 + 160.0), (dz, D))
    cand = np.array([q for q in cand if int(q) not in own and not sp.figure_part(int(q))], int)
    for j in range(1, int(studs)):
        dd = (dz + 20.0 * j, dz + 20.0 * (j + 1))
        if len(cand) and sp.hits(F, (-4.0, 4.0), (hc - 4.0, hc + 4.0), dd, cand=cand, first=True):
            return None
        if not len(cand) or not sp.hits(F, (x0, x1), (h1 + 8.0, h1 + 160.0), dd, cand=cand, first=True):
            return float(j)
    return None


def _way(sp, F, op, own, reach):
    """Out from a doorway along F's u: what stands in its width within reach, the narrowest free stretch across
    the way (and whether a figure steps out: the first STEP_OUT clear for it), and the ground - from the
    frame's foot (its sill is no step)."""
    x0, x1, h1, dz = op["x0"], op["x1"], op["h1"], op["dz"]
    band = (STEP_OK, max(STEP_OK + 1.0, min(h1, FIGURE[1])))
    D = dz + reach * 20.0
    cand = sp.near(F, (x0 - SIDE, x1 + SIDE), (-40.0, band[1]), (dz, D))
    cand = np.array([q for q in cand if int(q) not in own and not sp.figure_part(int(q))], int)
    seen, front, narrow, prev, door_w = set(), [], None, None, None
    d = dz
    while d < D - 1e-6:
        dd = (d, min(d + SLICE, D))
        hit = sp.hits(F, (x0, x1), band, dd, cand=cand) if len(cand) else []
        key_ = tuple(sorted(sp.owners[q] for q in hit))
        if hit and key_ != prev:
            for q in hit:
                o_ = sp.owners[q]
                if o_ in seen:
                    continue
                seen.add(o_)
                foot = tuple(np.round(np.r_[sp.tlo[q][[0, 2]], sp.thi[q][[0, 2]]]).astype(int))
                same = next((r_ for r_ in front if r_["_foot"] == foot), None)
                if same is not None:
                    same["_n"] += 1
                    continue
                mid = (sp.tlo[q] + sp.thi[q]) / 2.0 - F[0]
                off = float(mid @ F[1])
                row = dict(part=o_, what=sp.what(q), studs_out=round((d - dz) / 20.0, 1), _foot=foot, _n=1)
                if abs(off) > 5.0:
                    row["off_its_middle"] = dict(toward=_dir_name(F[1] if off > 0 else -F[1]),
                                                 studs=round(abs(off) / 20.0, 1))
                else:
                    row["off_its_middle"] = "in front of its middle"
                front.append(row)
            runs = sp.stretches(F, x0 - SIDE, x1 + SIDE, band, dd, cand=cand)
            w = max(((b - a), a, b, l_, r_) for a, b, l_, r_ in runs) if runs else (0.0, 0.0, 0.0, None, None)
            if narrow is None or w[0] < narrow[0]:
                narrow = (w[0], d, w[1], w[2], w[3], w[4])
            if d - dz < STEP_OUT - 1e-6 and (door_w is None or w[0] < door_w):
                door_w = w[0]
        prev = key_
        d += SLICE
    # the ground under it, a stud at a time: what lies low (a fence's foot is the fence, already in front)
    floor_y = float(F[0][1])
    low = sp.near(F, (-6.0, 6.0), (-30.0, STEP_OK), (dz, D))
    low = np.array([q for q in low if int(q) not in own and not sp.figure_part(int(q))
                    and floor_y - float(sp.tlo[q, 1]) <= STEP_OK + 3.0], int)
    steps, drop = [], None
    last = float(op["h0"])                  # (from the sill: a floor laid flush with it is no step)
    d = dz
    while d < D - 1e-6:
        g = sp.ground(F, 0.0, d + 5.0, min(d + 15.0, D), rr=(-6.0, 6.0), cand=low) if len(low) else None
        if g is None:
            drop = round((d - dz) / 20.0, 1)
            break
        if abs(g - last) >= STEP_SAID:
            steps.append(dict(studs_out=round((d - dz) / 20.0, 1), ldu=round(g - last, 1)))
            last = g
        d += 20.0
    for r_ in front:
        r_.pop("_foot")
        n_ = r_.pop("_n")
        if n_ > 1:
            r_["what"] += f" (and {n_ - 1} more over the same ground)"
    out = dict(toward=_dir_name(F[2]))
    if front:
        out["in_front"] = front[:6]
        if len(front) > 6:
            out["more_in_front"] = len(front) - 6
    else:
        out["in_front"] = []
    if narrow is not None:
        w, d_, a, b, l_, r_ = narrow
        out["narrowest"] = dict(wide_studs=round(w / 20.0, 2), studs_out=round((d_ - dz) / 20.0, 1),
                                **({"between": [sp.owners[x] for x in (l_, r_) if x is not None]}
                                   if l_ is not None or r_ is not None else {}))
    out["a_figure_steps_out"] = bool(door_w is None or door_w >= FIGURE[0])
    if steps:
        out["steps"] = steps[:4]
    if drop is not None:
        out["nothing_under_it_after_studs"] = drop
    return out


def _leaves(sp, F, op, k):
    """What stands in a doorway's opening at the frame (a door shut, glass, a wall built in), and the door
    leaves that go with the frame wherever they stand (shut or swung open)."""
    x0, x1, h0, h1, dz = op["x0"], op["x1"], op["h0"], op["h1"], op["dz"]
    in_it = sp.hits(F, (x0 + 3.0, x1 - 3.0), (h0 + 3.0, h1 - 3.0), (-dz, dz), skip={k})
    in_it = [q for q in in_it if not sp.figure_part(q)]
    # leaves: doors whose box reaches within a stud of the frame's
    m = (sp.tlo[sp.all] <= sp.thi[k] + 20.0).all(1) & (sp.thi[sp.all] >= sp.tlo[k] - 20.0).all(1)
    leaves = [int(q) for q in sp.all[m] if int(q) != k and sp.what(int(q)).lower().startswith("door")
              and not DOOR_FRAME.search(sp.what(int(q)))]
    return in_it, leaves


def doorways(s, model=None, reach: float = 6.0, block: str = "", vehicles: bool = True,
             limit: int = 80) -> dict:
    mname = s._model_name(model) if model else s.main
    insts, owners = s._parts(mname)
    sp = Space(s, mname, insts, owners)
    refs = {r.id: r for r in s.models[mname].refs}
    names = {rid: (r.name if isinstance(r.name, str) else "") for rid, r in refs.items()}
    reach = float(reach) if reach else 6.0
    if reach <= 0 or reach > 60:
        raise KeyError("reach: studs out from each door to look, 1 to 60")
    block = (block or "").strip()
    if block and block not in refs:
        sub = s._model_name(block)
        hit = [rid for rid, nm in names.items() if nm and s._model_name(nm) == sub]
        if len(hit) != 1:
            raise KeyError(f"block={block!r}: give the id of a placed submodel of {mname} (or the name of one "
                           f"placed once)")
        block = hit[0]
    # each block's foot (the lowest of its parts): a door more than three bricks over it is upstairs
    foot = {}
    for k in sp.all:
        b_ = owners[int(k)].split(".")[0] if "." in owners[int(k)] else ""
        y = float(sp.thi[int(k), 1])
        if y > foot.get(b_, -np.inf):
            foot[b_] = y
    ground_y = max(foot.values()) if foot else 0.0
    rows, skipped, glazed = [], [], []
    for k in sp.all:
        k = int(k)
        o_ = owners[k]
        if block and not o_.startswith(block + "."):
            continue
        t = sp.what(k)
        kind = "door" if DOOR_FRAME.search(t) else "gate" if GATE.search(t) else None
        if kind is None:
            continue
        if not _upright(insts[k].m):
            skipped.append(dict(part=o_, what=t, why="it does not stand upright"))
            continue
        if kind == "door":
            op = opening(sp, k)
            if op is None:
                skipped.append(dict(part=o_, what=t, why="no figure's height is free through its middle"))
                continue
        else:
            # a gate: the way through is its own span when it swings open, as high as a figure
            flat = sp.scope.flat(insts[k].part)
            p = np.asarray(flat.tris, float).reshape(-1, 3)
            lo_, hi_ = p.min(0), p.max(0)
            op = dict(x0=-float(hi_[0] - lo_[0]) / 2.0, x1=float(hi_[0] - lo_[0]) / 2.0, h0=0.0,
                      h1=FIGURE[1] + STEP_OK, dz=float(hi_[2] - lo_[2]) / 2.0, cx=float(lo_[0] + hi_[0]) / 2.0,
                      cz=float(lo_[2] + hi_[2]) / 2.0, yb=float(hi_[1]))
        R = insts[k].m[:3, :3]
        o = R @ np.array([op["cx"], op["yb"], op["cz"]]) + insts[k].m[:3, 3]
        r = R[:, 0] / np.linalg.norm(R[:, 0])
        n = -R[:, 2] / np.linalg.norm(R[:, 2])
        in_it, leaves = _leaves(sp, (o, r, n), op, k)
        if kind == "gate":
            in_it = []
        elif in_it and all("glass" in sp.what(q).lower() for q in in_it) and not \
                any(q in leaves for q in in_it):
            glazed.append(o_)                         # a door frame glazed as a window: no way through
            continue
        own = {k, *leaves}
        b_ = o_.split(".")[0] if "." in o_ else ""
        over = float(foot.get(b_, ground_y) - o[1])
        sides = []
        for sgn in (1.0, -1.0):
            F = (o, r * sgn, n * sgn)
            sides.append((sgn, F, _side(sp, F, op, own)))
        wide = op["x1"] - op["x0"]
        row = dict(id=o_, kind=kind, what=t,
                   at=[round(float(v), 1) for v in o],
                   opening=dict(wide_studs=round(wide / 20.0, 2), high_ldu=round(op["h1"] - op["h0"], 1),
                                high_bricks=round((op["h1"] - op["h0"]) / 24.0, 2)))
        if b_:
            row["block"] = b_
            if names.get(b_):
                row["block_name"] = names[b_]
        if over > UPSTAIRS:
            row["upstairs_bricks"] = round(over / 24.0, 1)
        if kind == "door":
            if in_it:
                doors_in = [q for q in in_it if q in leaves]
                if doors_in:
                    row["shut"] = [owners[q] for q in doors_in][:2]
                rest = [q for q in in_it if q not in leaves]
                if rest:
                    row["filled_by"] = [dict(part=owners[q], what=sp.what(q)) for q in rest][:4]
            elif leaves:
                row["open"] = [owners[q] for q in leaves][:2]
            if wide < FIGURE[0]:
                row["narrower_than_a_figure"] = f"{wide / 20.0:.2f} studs: a figure needs {FIGURE[0] / 20.0:g}"
            if op["h1"] - op["h0"] < FIGURE[1]:
                row["lower_than_a_figure"] = f"{op['h1'] - op['h0']:g} LDU: a figure with hair is {FIGURE[1]:g}"
        a, b = sides
        sky = [_sky(sp, F, op, own) for _, F, _ in sides] if a[2] == b[2] and a[2] >= 3 else [None, None]
        if a[2] == b[2] and (sky[0] is None) != (sky[1] is None):
            # (alike on both sides - a ceiling over the way, walls round it - but on one side the sky opens a few
            # studs out before a wall comes: a front door under a canopy or a porch. The campus's labs and
            # dormitory were said "between rooms", and their doors left out of the street doors - round 35)
            out_ = a if sky[0] is not None else b
            ways = [out_]
            row["faces"] = _dir_name(out_[1][2])
            row["under_cover"] = (f"a ceiling over the way out for its first {sky[0] if sky[0] is not None else sky[1]:g} "
                                  f"stud{'s' if (sky[0] or sky[1]) != 1 else ''} (a canopy, a porch, an arcade), then "
                                  f"open sky; inside, a ceiling up to a wall")
        elif a[2] == b[2]:
            ways = [a, b]
            row["faces"] = "between rooms (inside on both sides)" if a[2] >= 3 else "open on both sides"
        else:
            out_ = a if a[2] < b[2] else b
            ways = [out_]
            row["faces"] = _dir_name(out_[1][2])
        row["ways"] = [_way(sp, F, op, own, reach) for _, F, _ in ways]
        if "upstairs_bricks" in row or row["faces"].startswith("between"):
            # (a door upstairs or between rooms: its verdicts, what is in front only where it stops a figure)
            for w in row["ways"]:
                if w["a_figure_steps_out"]:
                    w.pop("in_front", None)
                    w.pop("more_in_front", None)
                w.pop("steps", None)
        rows.append(row)
    rows.sort(key=lambda r_: (r_.get("block", ""), r_["kind"], "upstairs_bricks" in r_, r_["at"][0], r_["at"][2]))
    # what it comes to: the street doors first
    street = [r_ for r_ in rows if "upstairs_bricks" not in r_ and not r_["faces"].startswith("between")]
    upstairs = [r_ for r_ in rows if "upstairs_bricks" in r_]
    inner = [r_ for r_ in rows if r_["faces"].startswith("between") and "upstairs_bricks" not in r_]
    blocked = [r_ for r_ in street if any(not w["a_figure_steps_out"] for w in r_["ways"])]
    onto_nothing = [r_ for r_ in rows if any("nothing_under_it_after_studs" in w and
                                             w["nothing_under_it_after_studs"] <= 1.0 for w in r_["ways"])]
    walled = [r_ for r_ in rows if "filled_by" in r_]
    says = []
    nd = sum(1 for r_ in rows if r_["kind"] == "door")
    ng = len(rows) - nd
    nb = len({r_.get("block", "") for r_ in rows})
    says.append(f"{nd} door{'s' if nd != 1 else ''}" + (f" and {ng} gate{'s' if ng != 1 else ''}" if ng else "") +
                (f" in {nb} block{'s' if nb != 1 else ''}" if any("block" in r_ for r_ in rows) else "") +
                f": {len(street)} onto the street or a yard, {len(upstairs)} upstairs, {len(inner)} between rooms")
    if blocked:
        says.append(f"{len(blocked)} street door{'s' if len(blocked) != 1 else ''} with something right in front "
                    f"(within {STEP_OUT / 20.0:g} studs) a figure cannot get past: " +
                    ", ".join(f"{r_['id']} ({min(w['narrowest']['wide_studs'] for w in r_['ways'] if 'narrowest' in w):g} studs free)"
                              for r_ in blocked[:6]))
    elif street:
        says.append("a figure steps out of every street door")
    if onto_nothing:
        says.append(f"{len(onto_nothing)} opening onto nothing within a stud: " +
                    ", ".join(r_["id"] for r_ in onto_nothing[:6]))
    if walled:
        says.append(f"{len(walled)} with something other than its door in the opening: " +
                    ", ".join(r_["id"] for r_ in walled[:6]))
    if glazed:
        says.append(f"{len(glazed)} door frame{'s' if len(glazed) != 1 else ''} glazed as windows (not listed)")
    out = dict(says="; ".join(says) + ".", model=mname, reach_studs=reach,
               figure=dict(wide_studs=FIGURE[0] / 20.0, high_ldu=FIGURE[1]))
    if block:
        out["block"] = block
    out["doorways"] = rows[:limit]
    if len(rows) > limit:
        out["more"] = len(rows) - limit
    if glazed:
        out["glazed_as_windows"] = glazed[:20]
    if skipped:
        out["not_measured"] = skipped[:10]
    if vehicles:
        vs = vehicle_ways(s, mname, sp, block=block)
        out["vehicles"] = vs
        after = [v for v in vs if v.get("gets_out_after")]
        bad = [v for v in vs if (v.get("runs_into") or v.get("joined_to") or v.get("error")) and v not in after]
        nm_ = lambda x: x if isinstance(x, str) else " + ".join(x)
        if vs:
            out["says"] += f" {len(vs)} vehicle{'s' if len(vs) != 1 else ''}" + \
                           (f", {len(bad)} not getting out: " +
                            "; ".join(f"{nm_(v['vehicle'])}: "
                                      f"{(v.get('says') or v.get('error', '')).rstrip('.')}" for v in bad[:4])
                            if bad else "" if after else
                            f", {'each ' if len(vs) != 1 else ''}driving out clear for its length and 30 studs "
                            f"more (drive_out(studs=) looks further)") + \
                           (f"{';' if bad else ','} {len(after)} getting out once another has gone: " +
                            ", ".join(f"{nm_(v['vehicle'])} after {', '.join(map(nm_, v['gets_out_after']))}"
                                      for v in after[:4]) if after else "") + "."
    return out


def find_vehicles(s, mname, sp: Space, block: str = ""):
    """The vehicles in a model: what stands on three wheels or more (tyres and rims; train wheels are ride()'s),
    a loose piece of its own, or else the smallest placed submodel that holds its wheels; a trailer hitched to
    one (their boxes touching) goes with it. [(ids, wheels, parts)]"""
    from .fits import classify
    insts, owners, rep = s._report(mname)
    nsolid = int(sp.solid.sum())
    wheels = [int(k) for k in sp.all if classify(sp.what(int(k))) in ("tyre", "rim")
              and "train" not in sp.what(int(k)).lower()]
    if block:
        wheels = [k for k in wheels if owners[k].startswith(block + ".")]
    if not wheels:
        return []
    piece_of = {}
    for i, p in enumerate(rep.pieces or []):
        for k in p:
            piece_of[k] = i
    heads = lambda o: [".".join(o.split(".")[:j]) for j in range(1, o.count(".") + 1)]
    under = {}
    for k in sp.all:
        for h in heads(owners[int(k)]):
            under[h] = under.get(h, 0) + 1
    big = max(40, int(0.2 * nsolid))
    groups = {}
    for k in wheels:
        i = piece_of.get(k)
        if i is not None and len(rep.pieces[i]) <= big:
            groups.setdefault(("piece", i), []).append(k)
            continue
        # joined to the rest: the smallest placed submodel round its wheels that is not a whole block of a scene
        hs = [h for h in heads(owners[k]) if under.get(h, 0) < big]
        groups.setdefault(("sub", hs[-1] if hs else owners[k]), []).append(k)
    found = []
    for (kind, key), ws in groups.items():
        cen = {tuple(np.round(((sp.tlo[k] + sp.thi[k]) / 2.0)[[0, 2]] / 8.0).astype(int)) for k in ws}
        if kind == "piece":
            ks = sorted(int(k) for k in rep.pieces[key])
            # the largest whole all in it: a placed submodel by its id, else one of its parts
            cnt = {}
            for k in ks:
                for h in heads(owners[k]) + [owners[k]]:
                    cnt[h] = cnt.get(h, 0) + 1
            whole = [h for h in sorted(cnt, key=lambda h: (h.count("."), h))
                     if cnt[h] == (under.get(h, 0) if h in under else 1) and cnt[h] > 1]
            vid = whole[0] if whole else owners[ws[0]]
        else:
            vid = key
            ks = [int(k) for k in sp.all if owners[int(k)] == key or owners[int(k)].startswith(key + ".")]
        ks = [k for k in ks if sp.solid[k]]
        if ks:
            found.append([[vid], len(cen), ks])
    # a trailer goes with what it is hitched to: vehicles whose boxes touch are driven together
    merged = True
    while merged:
        merged = False
        for i in range(len(found)):
            for j in range(i + 1, len(found)):
                a, b = found[i][2], found[j][2]
                alo, ahi = sp.tlo[a].min(0), sp.thi[a].max(0)
                blo, bhi = sp.tlo[b].min(0), sp.thi[b].max(0)
                if (alo <= bhi + 2.0).all() and (blo <= ahi + 2.0).all():
                    found[i] = [found[i][0] + found[j][0], found[i][1] + found[j][1], sorted(set(a) | set(b))]
                    del found[j]
                    merged = True
                    break
            if merged:
                break
    out = [(ids, nw, ks) for ids, nw, ks in found if nw >= 3]
    out.sort(key=lambda v: v[0])
    return out


def vehicle_ways(s, mname, sp: Space, block: str = "", most: int = 12):
    """Each vehicle (a truck with its trailer as one) driven out along its length both ways, as far as its length
    and 30 studs more, as drive_out() does: the way it goes further clear, with what it runs into there and how
    wide the way is against it. One another vehicle stands in front of is driven again as if that one had gone
    (up to 4 in a row): `gets_out_after` them, or `behind` them with what stops it then."""
    from . import driveout
    rows = []
    vs = find_vehicles(s, mname, sp, block)
    named = lambda ids: ids[0] if len(ids) == 1 else ids
    owners_ = s._report(mname)[1]
    veh_of = {owners_[k]: j for j, (_, _, ks) in enumerate(vs) for k in ks}
    for i, (ids, nw, ks) in enumerate(vs[:most]):
        V = np.array(ks, int)
        vlo, vhi = sp.tlo[V].min(0), sp.thi[V].max(0)
        la = 0 if (vhi[0] - vlo[0]) >= (vhi[2] - vlo[2]) else 2
        L = float(vhi[la] - vlo[la])
        vid = named(ids)
        best, err = None, None
        for name in (("+x", "-x") if la == 0 else ("+z", "-z")):
            try:
                got = driveout.drive_out(s, vid, toward=name, studs=round(L / 20.0 + 30.0), model=mname)
            except KeyError as e:
                err = str(e).strip("'\"")
                break
            score = (not got["runs_into"], got["clear_for_studs"])
            if best is None or score > best[0]:
                best = (score, name, got)
        if best is None:
            rows.append(dict(vehicle=vid, wheels=nw, error=err or "it does not drive"))
            continue
        _, toward, got = best
        row = dict(vehicle=vid, wheels=nw, toward=toward, says=got["says"])
        heads = {x.split(".")[0] for x in ids if "." in x}
        if len(heads) == 1:
            row["block"] = heads.pop()
        for k_ in ("out_after_studs", "clear_for_studs", "way_there", "joined_to", "wheels_stand_for_studs"):
            if got.get(k_) is not None:
                row[k_] = got[k_]
        if got.get("runs_into"):
            row["runs_into"] = got["runs_into"][0]
            # what stands in its way is another vehicle: driven again as if that one had gone first (a trailer
            # parked 1.4 studs behind its truck with no hitch - round 34's seaside town; a queue at a stop)
            ahead, away, g2 = [], set(), got
            while g2.get("runs_into") and len(ahead) < 4:
                j = veh_of.get(g2["runs_into"][0]["runs_into"])
                if j is None or j == i or j in ahead:
                    break
                ahead.append(j)
                away |= set(vs[j][2])
                g2 = driveout.drive_out(s, vid, toward=toward, studs=round(L / 20.0 + 30.0), model=mname,
                                        gone=sorted(away))
            if ahead and not got.get("joined_to"):
                # clear then: it gets out after them; else what it runs into with them gone is what bars its way
                who = [named(vs[j][0]) for j in ahead]
                h = got["runs_into"][0]
                row.pop("way_there", None)
                if g2.get("runs_into"):
                    row["behind"] = who
                    row["runs_into"] = g2["runs_into"][0]
                    if g2.get("way_there"):
                        row["way_there"] = g2["way_there"]
                else:
                    row["gets_out_after"] = who
                row["once_gone"] = {k_: g2[k_] for k_ in ("clear_for_studs", "out_after_studs") if g2.get(k_) is not None}
                c = got.get("clear_for_studs") or 0.0                     # (as drive_out says it)
                row["says"] = ((f"it drives {c:g} stud{'s' if c != 1 else ''} {toward}, then runs into "
                                if c > 0 else "it runs into ") +
                               f"{h['runs_into']} ({h['what']}) of the vehicle {who[0]}{'' if c > 0 else ' at once'}; "
                               f"once {' and '.join(map(str, who))} {'has' if len(who) == 1 else 'have'} gone, "
                               f"{g2['says']}")
        rows.append(row)
    return rows
