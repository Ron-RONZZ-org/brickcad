"""Static scenes in bulk: the parts of a street, a garden or a building's floor laid on the stud grid many at a
time - paving in patterns, plants and details scattered over free studs, ground raised in terraces and hills,
trees stacked on one stud - and place_many, a batch of place_on_grid calls with one undo and one check at the
end. Each lays its parts as one change (one undo() takes it back) and checks the model once, after the last.

A cell is one stud of the world's grid, 20 x 20 LDU (cell [i, k] spans x 20i..20i+20, z 20k..20k+20); a level
is one plate, 8 LDU, counted up from y = 0 (up is -y) - as place_on_grid counts them."""
from __future__ import annotations

import collections
import copy
import json
import math
import random
import re

import numpy as np

from .occupancy import filled_cells, surface_points

TILES = {(1, 1): "3070b", (1, 2): "3069b", (1, 3): "63864", (1, 4): "2431", (1, 6): "6636", (1, 8): "4162",
         (2, 2): "3068b", (2, 3): "26603", (2, 4): "87079", (2, 6): "69729", (4, 4): "1751"}
ROUND_TILES = {(1, 1): "98138", (2, 2): "14769"}
# (the large tiles a square or a floor is paved with in slabs: paving's, on top of TILES - 4 x 8 and 6 x 8 have their
# stud holes from overlay/plates.dat)
BIG_TILES = {(3, 6): "6934", (4, 8): "8165", (6, 6): "6881a", (6, 8): "6320", (8, 16): "90498"}
PLATES = {(1, 1): "3024", (1, 2): "3023b", (1, 3): "3623", (1, 4): "3710", (1, 6): "3666", (1, 8): "3460",
          (2, 2): "3022", (2, 3): "3021", (2, 4): "3020", (2, 6): "3795", (2, 8): "3034", (2, 10): "3832",
          (4, 4): "3031", (4, 6): "3032", (4, 8): "3035", (4, 10): "3030", (6, 6): "3958", (6, 8): "3036",
          (6, 10): "3033"}
# (the long and large plates a builder spans a floor with - slab's, on top of PLATES)
SLAB_PLATES = {**PLATES, (1, 10): "4477", (1, 12): "60479", (2, 12): "2445", (2, 14): "91988", (2, 16): "4282",
               (4, 12): "3029", (6, 12): "3028", (6, 14): "3456", (6, 16): "3027", (6, 24): "3026", (8, 8): "41539",
               (8, 16): "92438", (16, 16): "91405"}
BRICKS = {(1, 1): "3005", (1, 2): "3004", (1, 3): "3622", (1, 4): "3010", (1, 6): "3009", (1, 8): "3008",
          (2, 2): "3003", (2, 3): "3002", (2, 4): "3001", (2, 6): "2456", (2, 8): "3007", (2, 10): "3006"}
DIRS = {"+x": (1, 0), "-x": (-1, 0), "+z": (0, 1), "-z": (0, -1)}


# ------------------------------------------------------------------ what is there
def studs_of_what_is_under(s, rid, model=None):
    """A part laid on another where that one has no stud - a flower on the middle of a spindled fence 30055,
    whose studs are at its two ends only: what is under it and the cells its studs are over at that level. A
    seaside restaurant's designer (round 34) had two of each fence's four flowers joined to nothing, "nothing
    showed which fence cells have studs". {"id", "on", "studs_over", "what"} or None."""
    from .session import _what
    rows = s.connectors(rid, model or None)
    holes = [r_ for r_ in rows if r_.get("what") in ("stud hole", "square socket", "socket", "axle hole", "pin hole")
             and float(r_["axis"][1]) < -0.99]
    if not holes:
        return None
    mname = s._model_name(model) if model else s.main
    insts, owners, lo, hi = s._boxes(mname)
    k_me = [k for k, o in enumerate(owners) if o == rid]
    if not k_me:
        return None
    base_y = float(hi[k_me[0]][1])
    xs = [float(h_["at"][0]) for h_ in holes]
    zs = [float(h_["at"][2]) for h_ in holes]
    # (the part under it reaches above its underside by its studs alone: its box spans the underside's height)
    under = [k for k, o in enumerate(owners) if o != rid and "." not in o and lo[k][1] < base_y + 0.5 < hi[k][1] and
             lo[k][0] < max(xs) and hi[k][0] > min(xs) and lo[k][2] < max(zs) and hi[k][2] > min(zs)]
    if not under:
        return None
    k = under[0]
    oid = owners[k]
    studs = []
    for r_ in s.connectors(oid, model or None):
        if r_.get("what") == "stud" and float(r_["axis"][1]) < -0.99 and "R6" in str(r_.get("spec", "")) and \
                abs(float(r_["at"][1]) + float(r_.get("length") or 0) / 2 - base_y) < 1.0:
            studs.append([int(np.floor(float(r_["at"][0]) / 20.0)), int(np.floor(float(r_["at"][2]) / 20.0))])
    if not studs:
        return None
    cells = sorted({(int(np.floor(x / 20.0)), int(np.floor(z / 20.0))) for x, z in zip(xs, zs)})
    if any(list(c_) in studs for c_ in cells):
        return None
    nm = insts[k].part.removesuffix(".dat")
    lv = round(-base_y / 8.0, 2)
    lv = int(lv) if float(lv).is_integer() else lv
    return dict(id=rid, on=oid, studs_over=studs,
                what=f"{oid} ({nm}) under it has no stud there: at level {lv} its studs are over "
                     f"{', '.join(str(c_) for c_ in studs)} only (plan({lv}) shows the free ones; attach(onto=["
                     f"'{oid}']) puts a part on one)")


def plate_under_a_hollow(s, rid, model=None, ground=None):
    """A part that joins nothing whose hole is a plate up in a hollow under it, over a free stud: a 1 x 1 plate there
    takes that stud and goes into the hole (a curved slope 11477 laid with its tall end on a roof's edge and its low
    end out over the street: the hole under the tall end is 8 LDU up - an ice-cream shop's awning came apart in
    nine pieces, round 34). {"id", "cell", "level", "what"} or None."""
    rows = s.connectors(rid, model or None)
    holes = [r_ for r_ in rows if r_.get("what") in ("stud hole", "square socket", "socket")
             and float(r_["axis"][1]) < -0.99]
    if not holes:
        return None
    _, r_, F_ = s.locate(rid, model or None)
    f_ = s.doc().scope.flat(r_.name)
    if f_ is None or not len(f_.tris):
        return None
    lo_, hi_ = f_.bbox()
    M_ = F_ @ np.asarray(r_.m, float)
    cs_ = np.array([[x, y, z] for x in (lo_[0], hi_[0]) for y in (lo_[1], hi_[1]) for z in (lo_[2], hi_[2])])
    base_y = float((cs_ @ M_[:3, :3].T + M_[:3, 3])[:, 1].max())
    level = int(round(-base_y / 8.0))
    if abs(-base_y / 8.0 - level) > 0.05:
        return None
    # (the free studs at that level in the model the part is in: the frame of the model, as connectors() gives)
    g_ = ground if ground is not None else Ground(s, model or None)
    free_ = g_.free_studs.get(level, set())
    for h_ in holes:
        mouth_y = float(h_["at"][1]) + float(h_.get("length") or 0.0) / 2.0
        if not 6.0 <= base_y - mouth_y <= 10.0:
            continue
        cell = (int(np.floor(float(h_["at"][0]) / 20.0)), int(np.floor(float(h_["at"][2]) / 20.0)))
        if cell in free_:
            return dict(id=rid, cell=list(cell), level=level,
                        what=f"the hole over cell {list(cell)} is a plate up in a hollow under {rid}: a 1 x 1 plate "
                             f"(3024) at cell {list(cell)}, level {level}, takes the stud there and goes into it - "
                             f"undo() and lay the plate first")
    return None


_LOW: dict = {}


def low_studs(s, scope, part) -> list:
    """A part's studs whose tops stand under its top (their bases more than 4.5 LDU under it) - a road plate's 64
    in their cut-outs (69958), a stepped arch's lower ones, a minifig seat's under its back, a 9V track's under its
    rails, a plate's beside a clip that rises 1.4 LDU over them (11476) - in its own axes, as filled_cells(studs=...)
    takes them: they reach into the level over their base without filling it. (studs_up leaves out the band over a
    part's top only: the road plate's cut-outs were filled by their own studs, paving() found "no free studs at level
    1" on them and plan() drew them shut - round 37's City trial; the earlier runs' maps drew 5,884 such studs as
    taken.) () for most parts."""
    if part not in _LOW:
        from .session import _what
        out = []
        try:
            f = scope.flat(part) or s.lib.flat(part)
            if f is not None and len(f.tris):
                top = float(f.bbox()[0][1])
                for c in s.an.cdb.of(part, scope):
                    if c.male and _what(c) == "stud" and float(np.asarray(c.axis, float)[1]) < -0.9 and \
                            float(c.origin[1]) - top > 4.5:
                        out.append((tuple(round(float(v), 2) for v in np.asarray(c.origin, float)),
                                    tuple(round(float(v), 4) for v in np.asarray(c.axis, float))))
        except Exception:
            out = []
        if len(_LOW) > 5000:
            _LOW.clear()
        _LOW[part] = tuple(out)            # (a tuple: filled_cells keys its memo by it as it is)
    return _LOW[part]


class Ground:
    """The model's stud grid as the scene tools see it: the studs that point up, by level, those of them still
    free, and the cells each level has filled (by each part's shape, as plan() maps them)."""

    def __init__(self, s, model=None):
        from .connect import world_connectors
        from .session import _what
        self.s = s
        self.mname = s._model_name(model) if model else s.main
        insts, owners, rep = s._report(self.mname, True)
        self.insts, self.owners = insts, owners
        scope = self.scope = s.doc().scope
        w = world_connectors(insts, s.an.cdb, scope, lambda i: i.role not in ("part", "chain"))
        used = {(j.a, j.ca) for j in rep.joints if j.kind == "stud"} | {(j.b, j.cb) for j in rep.joints if j.kind == "stud"}
        self.studs: dict[int, set] = {}
        self.free_studs: dict[int, set] = {}
        for q in range(len(w.inst)):
            c = w.conns[q]
            if not c.male or _what(c) != "stud" or w.A[q][1] / max(np.linalg.norm(w.A[q]), 1e-9) > -0.9:
                continue
            o = w.O[q]
            fx, fz = o[0] / 20.0 - 0.5, o[2] / 20.0 - 0.5
            if abs(fx - round(fx)) > 0.05 or abs(fz - round(fz)) > 0.05:
                continue                        # (a stud off the world's grid: on no cell)
            lv = int(round(-(o[1] + 2.0) / 8))
            cell = (int(np.floor(o[0] / 20)), int(np.floor(o[2] / 20)))
            self.studs.setdefault(lv, set()).add(cell)
            if (int(w.inst[q]), int(w.idx[q])) not in used:
                self.free_studs.setdefault(lv, set()).add(cell)
        self._up: dict = {}
        self._n_up: dict = {}
        self._boxes = []
        for k, ins in enumerate(insts):
            f = scope.flat(ins.part) if ins.role in ("part", "chain") else None
            if f is None or not len(f.tris):
                continue
            lo, hi = f.bbox()
            cs = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            cw = cs @ ins.m[:3, :3].T + ins.m[:3, 3]
            self._boxes.append((k, f, cw.min(0), cw.max(0)))
        self._filled: dict[int, set] = {}
        self._bx = None                                   # the boxes as two arrays, for filled_in
        self._fc: dict = {}                               # (level, box index) -> the cells that part fills there
        self._band: dict = {}                             # level -> the boxes reaching into it, for filled_in
        # a submodel - a storey, a platform - placed once in the main model: what stands round it there, seen in
        # its own frame, counts too - the baseplate's studs under a floor not yet laid (round 32's railway
        # station: paving(model="station_f1.ldr") said "no free studs" over its baseplate, and slab() and
        # terrain() the same). Their studs and shapes only: `insts` stays the submodel's own parts
        self._outside = []
        # (those free studs of it by level: what the submodel stands on - where_it_fits counts a part placed on
        # them as held, and takes them for the level meant only where none of its own parts stands over them)
        self.outside_free: dict[int, set] = {}
        if self.mname != s.main:
            try:
                self._take_outside(s, model, world_connectors, _what)
            except Exception:
                self._outside = []
                self.outside_free = {}

    def _take_outside(self, s, model, world_connectors, _what):
        F, path = _frame_in_main(s, model, path=True)
        if F is None or not path:
            return
        R = np.asarray(F, float)[:3, :3]
        if not np.allclose(np.abs(R), np.round(np.abs(R)), atol=1e-6) or abs(abs(float(R[1, 1])) - 1) > 1e-6:
            return                                         # (only a floor placed upright, by quarter turns)
        Fi = np.linalg.inv(np.asarray(F, float))
        insts, owners, rep = s._report(s.main, True)
        mine = lambda o: o == path or o.startswith(path + ".")
        keep = [k for k, o in enumerate(owners) if not mine(o) and insts[k].role in ("part", "chain")]
        if not keep:
            return
        # (what is under it only - no higher than its own lowest part: the floor above a storey, another
        # submodel, made its studs the level the stairs' foot was taken at)
        own_bottom = max((float(hi[1]) for _, _, _, hi in self._boxes), default=None)
        moved, keep2 = [], []
        for k in keep:
            c = copy.copy(insts[k])
            c.m = Fi @ np.asarray(insts[k].m, float)
            if own_bottom is not None:
                f = self.scope.flat(c.part)
                if f is None or not len(f.tris):
                    continue
                lo, hi = f.bbox()
                cs = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                if float((cs @ c.m[:3, :3].T + c.m[:3, 3])[:, 1].min()) < own_bottom - 4.5:
                    continue                                   # (its top - with studs - above the storey's bottom)
            moved.append(c)
            keep2.append(k)
        keep = keep2
        if not moved:
            return
        w = world_connectors(moved, s.an.cdb, self.scope, lambda i: i.role not in ("part", "chain"))
        used = {(j.a, j.ca) for j in rep.joints if j.kind == "stud"} | {(j.b, j.cb) for j in rep.joints if j.kind == "stud"}
        for q in range(len(w.inst)):
            c = w.conns[q]
            if not c.male or _what(c) != "stud" or w.A[q][1] / max(np.linalg.norm(w.A[q]), 1e-9) > -0.9:
                continue
            o = w.O[q]
            fx, fz = o[0] / 20.0 - 0.5, o[2] / 20.0 - 0.5
            if abs(fx - round(fx)) > 0.05 or abs(fz - round(fz)) > 0.05:
                continue
            lv = int(round(-(o[1] + 2.0) / 8))
            cell = (int(np.floor(o[0] / 20)), int(np.floor(o[2] / 20)))
            self.studs.setdefault(lv, set()).add(cell)
            if (keep[int(w.inst[q])], int(w.idx[q])) not in used:
                self.free_studs.setdefault(lv, set()).add(cell)
                self.outside_free.setdefault(lv, set()).add(cell)
        for c in moved:
            f = self.scope.flat(c.part)
            if f is None or not len(f.tris):
                continue
            lo, hi = f.bbox()
            cs = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            cw = cs @ c.m[:3, :3].T + c.m[:3, 3]
            self._outside.append((c, f, cw.min(0), cw.max(0)))

    def low(self, ins):
        """Its studs under its top (low_studs), when they point up as it stands; None for most parts."""
        got = low_studs(self.s, self.scope, ins.part)
        return got if got and self.studs_up(ins) else None

    def top_studs(self, ins) -> bool:
        """Studs up on its top: the band over its top face is theirs. Not when every stud stands under its top
        (a road plate's, in its cut-outs): that band is the solid top round them."""
        if not self.studs_up(ins):
            return False
        if ins.part not in self._n_up:
            from .session import _what
            self._n_up[ins.part] = sum(1 for c in self.s.an.cdb.of(ins.part, self.scope) if c.male and
                                       _what(c) == "stud" and float(np.asarray(c.axis, float)[1]) < -0.9)
        return len(low_studs(self.s, self.scope, ins.part)) < self._n_up[ins.part]

    def studs_up(self, ins) -> bool:
        from .session import _what
        if ins.part not in self._up:
            self._up[ins.part] = [np.asarray(c.axis, float) for c in self.s.an.cdb.of(ins.part, self.scope)
                                  if c.male and _what(c) == "stud"]
        R = np.asarray(ins.m, float)[:3, :3]
        return any(float((R @ a)[1]) < -0.9 for a in self._up[ins.part])

    def filled(self, level: int) -> set:
        """The cells some part fills between `level` and the next, by its shape."""
        if level not in self._filled:
            out = set()
            y_top, y_bot = -8.0 * (level + 1), -8.0 * level
            for k, f, lo, hi in self._boxes:
                if lo[1] >= y_bot - 0.3 or hi[1] <= y_top + 0.3:
                    continue
                ins = self.insts[k]
                out |= filled_cells(f, ins.m, name=ins.part, studs_up=self.top_studs(ins), levels=[level], studs=self.low(ins)).get(level, set())
            for ins, f, lo, hi in getattr(self, "_outside", ()):
                if lo[1] >= y_bot - 0.3 or hi[1] <= y_top + 0.3:
                    continue
                out |= filled_cells(f, ins.m, name=ins.part, studs_up=self.top_studs(ins), levels=[level], studs=self.low(ins)).get(level, set())
            self._filled[level] = out
        return self._filled[level]

    def filled_in(self, level: int, cells) -> set:
        """filled(level) & cells, worked out from the parts whose boxes reach over those cells only: a tree in a
        campus of 29,568 parts took 25-29 s, 20 of them working out every level of the whole scene to look at
        the few cells round it (round 35). The same cells as filled(level) has there."""
        cells = set(cells)
        if not cells:
            return set()
        if level in self._filled:
            return self._filled[level] & cells
        y_top, y_bot = -8.0 * (level + 1), -8.0 * level
        band = self._band.get(level)
        if band is None:
            # (the boxes that reach into this level, picked once: a tree asks a level thousands of times)
            if self._bx is None:
                self._bx = (np.array([b[2] for b in self._boxes], float).reshape(-1, 3),
                            np.array([b[3] for b in self._boxes], float).reshape(-1, 3))
            lo, hi = self._bx
            idx = np.nonzero((lo[:, 1] < y_bot - 0.3) & (hi[:, 1] > y_top + 0.3))[0]
            band = self._band[level] = (idx, lo[idx, 0], hi[idx, 0], lo[idx, 2], hi[idx, 2])
        idx, lx, hx, lz, hz = band
        # (a part fills only cells its box reaches into: a box past these cells' rectangle by a hair or more is
        # left out - an LDU let through either way)
        x0 = 20.0 * min(c[0] for c in cells) - 1.0
        x1 = 20.0 * (max(c[0] for c in cells) + 1) + 1.0
        z0 = 20.0 * min(c[1] for c in cells) - 1.0
        z1 = 20.0 * (max(c[1] for c in cells) + 1) + 1.0
        sel = idx[(hx > x0) & (lx < x1) & (hz > z0) & (lz < z1)]
        out = set()
        for j in sel.tolist():
            got = self._fc.get((level, j))
            if got is None:
                k, f, _lo, _hi = self._boxes[j]
                ins = self.insts[k]
                got = filled_cells(f, ins.m, name=ins.part, studs_up=self.top_studs(ins), levels=[level], studs=self.low(ins)).get(level,
                                                                                                          set())
                self._fc[(level, j)] = got
            if got:
                out |= got & cells
        for ins, f, lo_, hi_ in getattr(self, "_outside", ()):
            if lo_[1] >= y_bot - 0.3 or hi_[1] <= y_top + 0.3:
                continue
            if hi_[0] <= x0 or lo_[0] >= x1 or hi_[2] <= z0 or lo_[2] >= z1:
                continue
            out |= filled_cells(f, ins.m, name=ins.part, studs_up=self.top_studs(ins), levels=[level], studs=self.low(ins)).get(level,
                                                                                                       set()) & cells
        return out

    def free(self, level: int, cells=None) -> set:
        """Cells with a free stud whose top is at `level` and nothing standing in them (of `cells`, when given:
        worked out over those alone)."""
        if cells is None:
            return self.free_studs.get(level, set()) - self.filled(level)
        got = self.free_studs.get(level, set()) & set(cells)
        return got - self.filled_in(level, got) if got else set()

    def best_level(self, cells, below: float | None = None) -> int | None:
        """The level with most free studs among these cells (below: only levels under that one)."""
        cells = set(cells)
        best = max(((len(self.free(lv, cells)), lv) for lv in self.free_studs if below is None or lv < below),
                   default=(0, None))
        return best[1] if best[0] else None

    def under_own(self, cells, level: int) -> set:
        """Those of these cells one of the model's own parts stands over, above `level` (its box over the
        cell's middle)."""
        cells = list(cells)
        if not cells or not self._boxes:
            return set()
        lo = np.array([b[2] for b in self._boxes], float)
        hi = np.array([b[3] for b in self._boxes], float)
        above = hi[:, 1] <= -8.0 * level + 0.5
        lo, hi = lo[above], hi[above]
        out = set()
        for c in cells:
            cx, cz = (c[0] + 0.5) * 20.0, (c[1] + 0.5) * 20.0
            if np.any((lo[:, 0] < cx) & (cx < hi[:, 0]) & (lo[:, 2] < cz) & (cz < hi[:, 2])):
                out.add(c)
        return out


def _rect(cells) -> tuple[int, int, int, int]:
    (a0, b0), (a1, b1) = [[int(v) for v in c] for c in cells]
    return min(a0, a1), max(a0, a1), min(b0, b1), max(b0, b1)


def _rect_cells(cells) -> set:
    i0, i1, k0, k1 = _rect(cells)
    return {(i, k) for i in range(i0, i1 + 1) for k in range(k0, k1 + 1)}


def _area(spec) -> set:
    """Cells from [[i0, k0], [i1, k1]] (a rectangle) or a list of such rectangles - and of single cells [i, k]: a
    list of four cells [[i, k], [i+1, k], [i, k+1], [i+1, k+1]] was read as rectangles' corners and cleared part
    of the square, unsaid (round 32's town square: its planters then met the tiles left)."""
    if not spec:
        return set()
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if len(spec) == 2 and all(num(v) for v in spec):
        return {(int(spec[0]), int(spec[1]))}                       # (one cell given as [i, k])
    if len(spec) == 2 and all(isinstance(c, (list, tuple)) and all(num(v) for v in c) for c in spec):
        return _rect_cells(spec)
    out = set()
    for r in spec:
        if len(r) == 2 and all(num(v) for v in r):
            out.add((int(r[0]), int(r[1])))
        else:
            out |= _rect_cells(r)
    return out


class Poses:
    """Poses on the world's grid, worked out once a part and turn (place_on_grid's own reckoning) and moved."""

    def __init__(self, M, s, model=None):
        self.M, self.s, self.model = M, s, model
        self.cache: dict = {}

    def base(self, part: str, turn) -> dict:
        key = (part, turn)
        if key not in self.cache:
            self.cache[key] = self.M._grid(part, "16", [0, 0], 0, turn, 0, self.model, True, probe=False)
        return self.cache[key]

    def size(self, part: str, turn) -> tuple[int, int] | None:
        g = self.base(part, turn)
        occ = g.get("occupies")
        if g.get("error") or not occ:
            return None
        return int(occ[1][0] - occ[0][0] + 1), int(occ[1][1] - occ[0][1] + 1)

    def turn_for(self, part: str, a: int, b: int):
        """The quarter turn whose base takes a cells along i and b along k."""
        for t in (0, 90):
            if self.size(part, t) == (a, b):
                return t
        return None

    def matrix(self, part: str, turn, ci: int, ck: int, lv: float) -> np.ndarray:
        g = self.base(part, turn)
        m = np.eye(4)
        m[:3, :3] = g["R"]
        m[:3, 3] = np.asarray(g["at"], float) + np.array([20.0 * ci, -8.0 * lv, 20.0 * ck])
        return m


def _cat(M, s):
    from .catalog import Catalog
    if "cat" not in M._S:
        M._S["cat"] = Catalog(s.lib)
    return M._S["cat"]


def _made(M, s, part: str, col: int) -> bool:
    """Whether the part was made in this colour (a part the tables do not know is let through)."""
    got = _cat(M, s).colours_of(part)
    return (not got) or bool(got.get(col))


def _weights(s, spec, default: str) -> list[tuple[int, float]]:
    """[(colour code, weight)] from "Tan", ["Tan", "Dark_Tan"] (alike) or {"Tan": 3, "Dark_Tan": 1}."""
    if not spec:
        spec = default
    if isinstance(spec, str):
        # ("Tan,Light_Bluish_Grey" as bunting() and scatter() take colours: one colour named so was an unknown one)
        spec = [x.strip() for x in spec.split(",") if x.strip()] or [default]
    if isinstance(spec, dict):
        items = list(spec.items())
    else:
        items = []
        for c in spec:
            if isinstance(c, (list, tuple)) and len(c) == 2:
                items.append((c[0], c[1]))
            elif isinstance(c, str) and ":" in c:
                n, w = c.rsplit(":", 1)
                items.append((n, float(w)))
            else:
                items.append((c, 1.0))
    out = []
    for n, w in items:
        out.append((s._color(n), float(w)))
    if not out or sum(w for _, w in out) <= 0:
        raise ValueError("no colour with a weight above 0")
    return out


def _pick(rng, items):
    tot = sum(w for _, w in items)
    x = rng.random() * tot
    for v, w in items:
        x -= w
        if x <= 0:
            return v
    return items[-1][0]


def _present_number(s, part: str) -> str:
    """The part under the number LDraw gives it now ("3023" is "~Moved to 3023b"), as add_part places it - so
    the parts a scene tool lays are listed, counted and bought like those put one by one."""
    n = part
    for _ in range(4):
        f = s.lib.file(n + ".dat")
        if f is None or not f.alias_of or not s.lib.has(f.alias_of):
            break
        n = f.alias_of.removesuffix(".dat")
    return n


def _lay(s, plan: list, model, step) -> list[str]:
    """Add the planned parts ((part, colour, 4x4) each) as one change. Returns their ids."""
    s._snapshot()
    ids = []
    for part, col, m in plan:
        ids.append(s._add_raw(_present_number(s, part) + ".dat", col, m, model or None, step or None))
    return ids


def _report(s, out: dict, ids: list, model, drop_loose: bool = False) -> dict:
    """The one check after laying: collisions of the new parts, and those of them joined to nothing.
    drop_loose: those joined to nothing are taken off again (in the change that laid them) and said by part -
    scatter's, which are only ever meant to sit on a stud."""
    if drop_loose:
        loose_ = _joined_to_nothing(s, ids, model)
        if loose_:
            names = {r.id: r.name for r in s.model(model or None).refs}
            for i in loose_:
                s.remove(i, model or None)
            by = collections.Counter(str(names.get(i, "?")).removesuffix(".dat") for i in loose_)
            out["taken_off"] = dict(n=len(loose_), by_part=dict(by),
                                    why="joined to nothing where they were laid (in a part's way, or a stud of "
                                        "theirs taken): taken off again, so placed counts those left")
            out["placed"] = max(0, int(out.get("placed", len(ids))) - len(loose_))
            gone = set(loose_)
            ids = [i for i in ids if i not in gone]
    chk = s.check(model or None, every=True)
    mine = set(ids)
    cols = [c for c in chk.get("collisions", []) if c["a"].split(".")[0] in mine or c["b"].split(".")[0] in mine]
    mname = s._model_name(model) if model else s.main
    try:
        insts, owners, rep = s._report(mname, True)
        top = [o.split(".")[0] for o in owners]
        joined = {i: 0 for i in ids}
        for j in rep.joints:
            a, b = top[j.a], top[j.b]
            if a != b:
                if a in joined:
                    joined[a] += 1
                if b in joined:
                    joined[b] += 1
        loose = [i for i in ids if not joined.get(i)]
        if loose and mname != s.main:
            # (joined to what stands round the submodel where it is placed - the baseplate under a new storey -
            # they are not loose)
            out_j: set = set()
            try:
                s._in_the_scene(mname, set(loose), joined_mine=out_j)
            except Exception:
                out_j = set()
            loose = [i for i in loose if i not in out_j]
        # (parts laid in a colour no set had them in: said by the placing call, as place_on_grid does - review()
        # alone said it, after a garden had been planted in them)
        never = s._never_made_in([insts[k] for k, o in enumerate(top) if o in joined and insts[k].role == "part"])
        if never:
            out["never_made_in"] = never
    except Exception:
        loose = []
    out["ids"] = ids                    # every one: a script steps them (first and last of 366 lost 270)
    out["collisions"] = [dict(a=c["a"], b=c["b"], depth=c.get("depth")) for c in cols[:20]]
    if len(cols) > 20:
        out["n_collisions"] = len(cols)            # (twenty are listed: how many there are)
    if loose:
        out["joined_to_nothing"] = dict(ids=loose[:40], n=len(loose),
                                        what="laid where no stud holds them - on smooth tops, off the studs, or "
                                             "over a gap; plan(level) shows the free studs")
        try:
            g_ = Ground(s, model or None)
            plates_ = [x_ for x_ in (plate_under_a_hollow(s, i_, model, g_) for i_ in loose[:40]) if x_]
        except Exception:
            plates_ = []
        if plates_:
            out["joined_to_nothing"]["a_plate_under"] = plates_[:12]
        try:
            unders_ = [x_ for x_ in (studs_of_what_is_under(s, i_, model) for i_ in loose[:12]) if x_]
        except Exception:
            unders_ = []
        if unders_:
            out["joined_to_nothing"]["under_them"] = unders_
    pcs = chk.get("pieces")
    out["pieces"] = len(pcs) if isinstance(pcs, list) else pcs
    if mname != s.main and ids:
        # (laid in a submodel - a storey, a building of a street: what they meet and join where it stands)
        try:
            sc = s._in_the_scene(mname, set(ids))
        except Exception:
            sc = {}
        if sc:
            out["in_the_scene"] = sc
    try:
        past = M_past(s, model, ids)
    except Exception:
        past = None
    if past:
        out["reaches_past_the_base"] = dict(n=past.get("n", len(past["parts"])), parts=past["parts"],
                                            what=past["what"].split(" reach past ")[1].join(["past ", ""]),
                                            **({"all_ids": past["all_ids"]} if past.get("all_ids") else {}))
    if (out["pieces"] or 0) > 1:
        # which: the model's main piece apart, each loose one with its parts (the new ones among them marked)
        lz = chk.get("loose") or []
        out["loose_pieces"] = [dict(n=len(p), ids=list(p[:12]),
                                    new=sum(1 for x in p if str(x).split(" ")[0].split(".")[0] in mine))
                               for p in lz[:6]]
    out["rev"] = s.rev
    if out.get("reaches_past_the_base"):
        out = dict(reaches_past_the_base=out.pop("reaches_past_the_base"), **out)
    if out.get("never_made_in"):
        # (first in the reply: three designers of round 30 laid flowers and figures in colours no set had - and
        # bushes over the baseplate's edge - the note tenth among the keys of a reply their scripts printed a few of)
        out.pop("colours_never_made", None)
        out = dict(never_made_in=out.pop("never_made_in"), **out)
    return out


def _joined_to_nothing(s, ids: list, model) -> list:
    """The parts of `ids` that the model's joints leave joined to nothing (as _report finds them)."""
    mname = s._model_name(model) if model else s.main
    try:
        _insts, owners, rep = s._report(mname, True)
    except Exception:
        return []
    top = [o.split(".")[0] for o in owners]
    joined = {i: 0 for i in ids}
    for j in rep.joints:
        a, b = top[j.a], top[j.b]
        if a != b:
            if a in joined:
                joined[a] += 1
            if b in joined:
                joined[b] += 1
    loose = [i for i in ids if not joined.get(i)]
    if loose and mname != s.main:
        # (in a submodel: joined to what stands round it where it is placed - a flower on the baseplate under a
        # new storey - it holds; as _report counts it)
        out_j: set = set()
        try:
            s._in_the_scene(mname, set(loose), joined_mine=out_j)
        except Exception:
            out_j = set()
        loose = [i for i in loose if i not in out_j]
    return loose


def _base_extent(s, model) -> tuple | None:
    """The base a scene stands on - the plates 8 x 8 studs or bigger whose undersides are the model's lowest - as
    (x0, x1, z0, z1) in LDU, or None (no such base)."""
    mname = s._model_name(model) if model else s.main
    insts, _owners, lo, hi = s._boxes(mname)
    base = _base_mask(lo, hi)
    if base is None or not base.any():
        return None
    return (float(lo[base, 0].min()), float(hi[base, 0].max()), float(lo[base, 2].min()), float(hi[base, 2].max()))


def _base_mask(lo, hi):
    """Which of these boxes are the base's plates - 8 x 8 studs or bigger, their undersides the lowest - or None
    (no box at all)."""
    ok = np.isfinite(lo).all(1) & np.isfinite(hi).all(1)
    if not ok.any():
        return None
    bottom = hi[ok, 1].max()                                  # (y down: the lowest point is the largest y)
    with np.errstate(invalid="ignore"):
        return ok & (hi[:, 1] >= bottom - 0.5) & (hi[:, 0] - lo[:, 0] >= 159.0) & (hi[:, 2] - lo[:, 2] >= 159.0)


def M_past(s, model, ids):
    """The new parts that reach past the base the scene stands on (mcp_server._past_the_base), or None. Laid in
    a submodel - a storey, a building of a street - they are looked at where it stands in the main model, on the
    base there: a museum's back wall clad at the baseplate's edge in its floor's submodel was said by nothing
    until review() found 186 parts past the base (round 32)."""
    from .mcp_server import _past_the_base
    if not ids:
        return None
    mname = s._model_name(model) if model else s.main
    got = _past_the_base(s, mname, only=ids)
    if got is not None or mname == s.main:
        return got
    tops = {str(x).split(".")[0] for x in ids}
    _, owners = s._parts(s.main)
    heads = {}
    only = set()
    for o in owners:
        ps = o.split(".")
        for i in range(1, len(ps)):
            if ps[i] not in tops:
                continue
            head = ".".join(ps[:i])
            if head not in heads:
                try:
                    _, r_, _ = s.locate(head)
                    heads[head] = s._model_name(r_.name) == mname
                except KeyError:
                    heads[head] = False
            if heads[head]:
                only.add(".".join(ps[:i + 1]))
                break
    return _past_the_base(s, s.main, only=only) if only else None


def _colour_name(s, col: int) -> str:
    try:
        return s.lib.colours.name(col)
    except Exception:
        try:
            return s.lib.colours.by_code[col].name
        except Exception:
            return str(col)


def _part_counts(s, plan) -> dict:
    by = {}
    for part, col, _m in plan:
        key = f"{_present_number(s, part)} {_colour_name(s, col)}"
        by[key] = by.get(key, 0) + 1
    return dict(sorted(by.items(), key=lambda kv: -kv[1]))


# ------------------------------------------------------------------ place_many
def place_many(M, s, items: list, model=None, step: int = 0, dry_run: bool = False, leave_out: bool = False) -> dict:
    """place_on_grid for each item, as one change with one check at the end. leave_out: an item that collides
    (with what was there, or with an item before it) is taken out again, in the same change. dry_run: the
    change is made, looked at and taken back."""
    if not isinstance(items, list) or not items:
        return dict(error="items: a list of place_on_grid calls - each {\"part\", \"color\", \"cell\", \"level\", ...} "
                          "or [part, color, [i, k], level] (and a turn after it)")
    names = ("part", "color", "cell", "level", "turn")
    keys = {"part", "color", "cell", "level", "turn", "face", "to", "on", "origin", "up", "allow_unjoined"}
    ids, errors, tops, item_of, reach, ats = [], [], [], {}, [], []
    left_out, one_stud, occ, onto_ = [], {}, [], []
    allowed_ids = set()
    rev0 = s.rev
    with s.one_step():
        M._BATCH = []
        try:
            for k, it in enumerate(items):
                if isinstance(it, (list, tuple)):
                    args = dict(zip(names, it))
                elif isinstance(it, dict):
                    args = {a: v for a, v in it.items() if a in keys}
                    bad = sorted(set(it) - keys)
                    if bad:
                        errors.append(dict(item=k, error=f"not a place_on_grid argument here: {bad}"))
                        continue
                else:
                    errors.append(dict(item=k, error="an item is a dict or a list"))
                    continue
                if "part" not in args:
                    errors.append(dict(item=k, error="no part"))
                    continue
                args = {a: v for a, v in args.items() if v is not None}
                args.setdefault("color", "16")
                args["part"] = str(args["part"])
                args["color"] = str(args["color"])
                r = json.loads(M.place_on_grid(**args, step=step, model=model or ""))
                if r.get("error"):
                    errors.append(dict(item=k, error=r["error"]))
                    continue
                ids.append(r["id"])
                item_of[r["id"]] = k
                if args.get("allow_unjoined"):
                    allowed_ids.add(r["id"])
                tops.append(r.get("top_level"))
                ats.append(r.get("at"))
                if r.get("occupies"):
                    occ.append(dict(item=k, cells=r["occupies"]))
                if r.get("reaches_past_its_base"):
                    reach.append(dict(item=k, id=r["id"], ldu=r["reaches_past_its_base"]))
                if r.get("stands_on_one_stud"):
                    one_stud[r["id"]] = r["stands_on_one_stud"]
        finally:
            M._BATCH = None
        if leave_out and ids:
            # each collision of a new part: with a part that was there, the new one goes; between two new ones,
            # the later item
            mine = set(ids)
            gone = {}
            # (all of them: the first 40 alone left a canopy's leaves overlapping past the 40th)
            for c in s.check(model or None, every=True).get("collisions", []):
                a_, b_ = c["a"].split(".")[0], c["b"].split(".")[0]
                cand = [x for x in (a_, b_) if x in mine and x not in gone]
                if not cand or (a_ in gone or b_ in gone):
                    continue
                x = max(cand, key=lambda i_: item_of[i_])
                gone[x] = dict(collides_with=b_ if x == a_ else a_, depth=c.get("depth"))
            mname_ = s._model_name(model) if model else s.main
            if mname_ != s.main:
                # and where the submodel stands in the scene (a campus block's builder placed lamps in a storey with
                # leave_out_colliding=True, and those that ran into the storey under it stayed - round 35)
                try:
                    sc_ = s._in_the_scene(mname_, {i_ for i_ in ids if i_ not in gone}, every=True)
                except Exception:
                    sc_ = {}
                heads_ = list(sc_.get("placed_as") or [])
                for c in sc_.get("collisions") or []:
                    h_ = next((h for h in heads_ if str(c["part"]).startswith(h + ".")), None)
                    if h_ is None:
                        continue
                    x = str(c["part"])[len(h_) + 1:].split(".")[0]
                    if x in mine and x not in gone:
                        gone[x] = dict(collides_with=c["into"], depth=c.get("depth"), in_the_scene=True)
            for x in gone:
                s.remove(x, model or None)
            part_of = lambda it: str(it.get("part")) if isinstance(it, dict) else str(it[0])
            left_out = [dict(item=item_of[x], part=part_of(items[item_of[x]]), **gone[x])
                        for x in sorted(gone, key=lambda i_: item_of[i_])]
            keep_ = [i_ for i_ in ids if i_ not in gone]
            tops = [t_ for i_, t_ in zip(ids, tops) if i_ not in gone]
            reach = [r_ for r_ in reach if r_["id"] not in gone]
            ids = keep_
        if ids and not dry_run:
            # (each part joined to nothing by its cell, half a cell from a free stud where cells meet - a jumper's,
            # a lamp post's top: onto that stud - place_on_grid does it one by one; inside place_many no part got a word)
            box_ = None
            try:
                for i_ in _joined_to_nothing(s, ids, model):
                    box_ = box_ or M._top_boxes(s, model)
                    got_ = M._onto_stud_between(s, model, i_, box_)
                    if got_:
                        onto_.append(dict(id=i_, item=item_of.get(i_), **got_))
                        box_ = None
            except Exception:
                pass
            # parts that still join nothing are refused (taken back in this same change) unless on the table or allowed
            try:
                loose_ = _joined_to_nothing(s, ids, model)
            except Exception:
                loose_ = []
            if loose_:
                refused, box_ = [], None
                for i_ in loose_:
                    if i_ in allowed_ids:
                        continue
                    box_ = box_ or M._top_boxes(s, model)
                    _oth, lowest, under = M._loose_rest(s, model, i_, box_)
                    if under is None or lowest:
                        continue        # (only a part resting on another part's smooth top is refused; floating
                                        # parts keep their old note/warning and check() reports them loose)
                    try:
                        v_ = s.verdict(i_, model or None)
                    except Exception:
                        v_ = {}
                    if v_.get("collisions") or v_.get("misaligned") or \
                            str(v_.get("not_joined_yet", "")).startswith("its holes are in line"):
                        continue
                    refused.append((i_, under))
                if refused:
                    for i_, under in refused:
                        item_ = item_of.get(i_)
                        it_ = items[item_] if item_ is not None and 0 <= item_ < len(items) else {}
                        part_ = str(it_[0] if isinstance(it_, (list, tuple)) and it_ else
                                    (it_.get("part") if isinstance(it_, dict) else "?"))
                        extra = {}
                        try:
                            u_ = studs_of_what_is_under(s, i_, model)
                            if u_:
                                extra["under_them"] = u_
                        except Exception:
                            pass
                        try:
                            p_ = plate_under_a_hollow(s, i_, model)
                            if p_:
                                extra["a_plate_under"] = p_
                        except Exception:
                            pass
                        where_ = (f"it would rest on the smooth top of {under} with no stud under it" if under else
                                  "no stud under it and none of its own under anything")
                        errors.append(dict(item=item_, error=(
                            f"refused: {part_} would join nothing - {where_}. Seat it on a stud with seats()/attach(), "
                            f"or lay a studded part under it; for a part meant to lie loose, pass allow_unjoined=True."),
                            **({"under": under} if under else {}), **extra))
                        try:
                            s.remove(i_, model or None)
                        except Exception:
                            pass
                    gone_ = {i_ for i_, _ in refused}
                    tops = [t_ for i_, t_ in zip(ids, tops) if i_ not in gone_]
                    reach = [r_ for r_ in reach if r_["id"] not in gone_]
                    ids = [i_ for i_ in ids if i_ not in gone_]
    out = dict(placed=len(ids))
    if ids and not dry_run:
        if onto_:
            out["onto_studs_between_cells"] = dict(
                parts=onto_[:30], what="joined to nothing by their cells: each moved by `by` onto the stud that stands "
                                       "where cells meet (a jumper's middle stud, a lamp post's top) - no cell is on it")
    if len(ids) < len(items):
        # (`ids` skips what was not placed: a designer took the n-th id for the n-th item and went one off after
        # the first item left out) - by item, null where none was placed
        by_item = [None] * len(items)
        for i_ in ids:
            by_item[item_of[i_]] = i_
        out["ids_by_item"] = by_item
    if errors:
        out["errors"] = errors[:30]
        out["not_placed"] = len(errors)
    if left_out:
        out["left_out"] = left_out[:40]
        # (every one by its index: a seaside town's merge read the first 40 of 73 kerb tiles left out and took
        # them for all - round 34)
        out["left_out_items"] = [x["item"] for x in left_out]
        if len(left_out) > 40:
            out["more_left_out"] = len(left_out) - 40
    if dry_run and occ:
        # the cells each would take: a merge's kerb tiles turned 90 reached two rows further than meant, and the dry
        # run said 73 collisions 8 deep and not where the tiles went (round 34)
        out["occupies_by_item"] = occ[:60]
        if len(occ) > 60:
            out["more_occupies"] = len(occ) - 60
    if ids:
        out = _report(s, out, ids, model)
        if len(ids) <= 120:
            out["top_levels"] = tops
            # (where each went: a train's designer read every position back with list_parts - round 37)
            if len(ids) <= 40 and any(a_ is not None for a_ in ats):
                out["at"] = ats
        hit_ = sorted({x for c in out.get("collisions") or [] for x in (c["a"].split(".")[0], c["b"].split(".")[0])
                       if x in one_stud}, key=lambda i_: item_of.get(i_, 0))
        if hit_:
            out["on_one_stud"] = dict(ids=hit_[:40], items=[item_of[i_] for i_ in hit_[:40]], why=one_stud[hit_[0]])
    else:
        out["rev"] = s.rev
    if reach:
        out["reach"] = reach[:60]
    if dry_run:
        if s.rev != rev0:
            # (taken back as one change - and off the redo list: redo() would put them in)
            s.undo()
            if s._redo:
                s._redo.pop()
        out = dict(dry_run="nothing was placed: this is what placing them would give (the ids they would get)", **out)
        out["rev"] = s.rev
    return out


# ------------------------------------------------------------------ where_it_fits
def where_it_fits(M, s, part, color, cells, level=None, turns=None, model=None, limit: int = 8,
                  figure: dict | None = None, under_tiles: bool = True, _g=None, _tiles=None) -> dict:
    """The places in an area where a part - or a standing figure, part="minifig" - can go: on free studs, into
    nothing, joined. Every free cell and turn is tried by the cells the shape fills (its reach counted), the
    middle of the area first, and those left are tried as the placing tool would place them (its dry run) until
    `limit` are found. figure: minifig()'s own arguments (arms, headgear, sitting ...) for the figure tried.
    under_tiles: where fewer than `limit` are found on free studs, the studs under tiles lying flat are tried
    too - each such place says the cells to unpave() first (a square paved all over: the town square's
    designer placed, collided and unpaved figure by figure, 94 unpave() calls - round 32)."""
    try:
        area = _area(cells)
    except Exception:
        return dict(error="cells=[[i0, k0], [i1, k1]]: the area to look in (or a list of rectangles)")
    if not area:
        return dict(error="cells=[[i0, k0], [i1, k1]]: the area to look in")
    g = _g or Ground(s, model)
    tiles_ = _tiles if _tiles is not None else (_tiles_at(s, model, area) if under_tiles else [])
    if level is None:
        level = g.best_level(area)
        if level is not None and g.outside_free:
            # the studs of what a submodel stands on count only where none of its own parts stands over them - the
            # floor of the storey under a roof's chimney, inside the house, was taken for the chimney's top (a
            # terrace's designer: "empty fits, no reason" - round 35)
            n_ = lambda lv: len(g.free(lv, area)) - len(g.under_own(g.free(lv, area) & g.outside_free.get(lv, set()), lv))
            best_ = max(((n_(lv), lv) for lv in g.free_studs), default=(0, None))
            if best_[0]:
                level = best_[1]
        if level is None and tiles_:
            by_lv_ = collections.Counter(lv for _r, lv, _c in tiles_)
            level = max(by_lv_, key=lambda lv: (by_lv_[lv], lv))           # paved all over: under the tiles
        if level is None:
            return dict(error="no free studs in these cells (plan(level) shows what is there)")
        out = where_it_fits(M, s, part, color, cells, int(level), turns, model, limit, figure, under_tiles,
                            _g=g, _tiles=tiles_)
        if not out.get("fits") and "error" not in out:
            # the level taken was not the one meant: a chimney's cap with three free studs, under it in the same
            # cells the roof's own floor with four - "empty fits, no reason" (a terrace's designer, round 35)
            others = sorted(((len(g.free(lv, area)), lv) for lv in g.free_studs if lv != level),
                            key=lambda t: (-t[0], -t[1]))
            others = [dict(level=lv, free_studs=n) for n, lv in others if n][:4]
            if others:
                out["other_levels_with_free_studs"] = others
                note_ = (f" - level {level} was taken as the one with most free studs in these cells; free studs at "
                         f"other levels here: " + ", ".join(f"level {o['level']} ({o['free_studs']})" for o in others) +
                         f" - where_it_fits(..., level={others[0]['level']}) looks there")
                for k_ in ("none", "why"):
                    if k_ in out:
                        out[k_] += note_
        return out
    level = int(level)
    free = g.free(level, area)
    # the studs under tiles at this level, each with the tile on it (taken off by unpave(), and the tile's cells
    # beyond the place laid again)
    under = {}
    for r_, lv_, cs_ in tiles_:
        if int(round(lv_)) == level:
            for c_ in cs_ & area:
                under[c_] = r_.id
    out = dict(level=level, free_studs=len(free))
    if under:
        out["studs_under_tiles"] = len(under)
    if not free and not under:
        out.update(fits=[], none=f"no free studs at level {level} in these cells: nothing can stand there "
                                 f"(plan(level) shows what is there)")
        # (tiles lying a level lower: their tops are this level, and the studs under them are the level to ask -
        # a figure stood on the town square at level 1 on a plate in the place of tiles at level 0, round 32)
        below_ = sum(len(cs_ & area) for _r, lv_, cs_ in tiles_ if int(round(lv_)) == level - 1)
        if below_:
            out["studs_under_tiles_at"] = {"level": level - 1, "studs": below_}
            out["none"] += (f"; tiles lie at level {level - 1} here, their tops this level: where_it_fits(..., "
                            f"level={level - 1}) tries the {below_} studs under them (each place says the cells "
                            f"to unpave first)")
        out["why"] = out["none"]
        return out
    mi = sum(c[0] for c in area) / len(area)
    mk = sum(c[1] for c in area) / len(area)
    order_ = sorted(free, key=lambda c: ((c[0] - mi) ** 2 + (c[1] - mk) ** 2, c))
    fits, tried, looked = [], 0, 0
    limit = max(1, int(limit or 8))
    # why the places tried were not taken, counted: "nothing fits" with no more said left a farm's designer
    # (a cow turned round) and a garden's (a leaf part) guessing
    why = collections.Counter()
    in_way = collections.Counter()
    why_said = {}
    room = [0]                  # the most headroom over two free studs side by side, in plates
    fig_kw = {k: v for k, v in (figure or {}).items()
              if k in ("torso", "legs", "head", "hands", "hips", "headgear", "headgear_color", "head_part",
                       "torso_part", "sitting", "arms")}
    if figure and set(figure) - set(fig_kw):
        out["figure_not_used"] = sorted(set(figure) - set(fig_kw))
    if str(part).lower() in ("minifig", "figure"):
        # the feet take the cell and the next across the way it looks; the figure stands about twelve plates tall
        # (turns=[90] tried 0, 90, 180 and 270 and gave a castle's designer face 270 - round 31)
        faces_ = [int(t) % 360 for t in turns if int(t) % 90 == 0] if turns else [0, 90, 180, 270]
        for pass_ in ((0, 1) if under else (0,)):
            if len(fits) >= limit:
                break
            stand_ = free if pass_ == 0 else free | set(under)
            for c in (order_ if pass_ == 0 else
                      sorted(stand_, key=lambda c: ((c[0] - mi) ** 2 + (c[1] - mk) ** 2, c))):
                for face in faces_ or [0, 90, 180, 270]:
                    other = (c[0] + 1, c[1]) if face in (0, 180) else (c[0], c[1] + 1)
                    lift_ = sorted({under[q] for q in (c, other) if q in under and q not in free})
                    if pass_ == 1 and not lift_:
                        continue                                    # (tried in the first pass)
                    tried += 1
                    if other not in stand_ or c not in stand_:
                        why["feet_not_on_two_free_studs"] += 1
                        continue
                    over = [L for L in range(level + 1, level + 12) if g.filled_in(L, (c, other))]
                    if over:
                        why["something_over_it_within_12_plates"] += 1
                        room[0] = max(room[0], min(over) - level)
                        continue
                    looked += 1
                    r = json.loads(M.minifig(cell=[c[0], c[1]], level=level, face=face, model=model or "",
                                             dry_run=True, **fig_kw))
                    if r.get("error"):
                        if looked == 1:
                            return dict(out, error=r["error"])          # (the figure asked for: wrong anywhere)
                        # (wrong at this place only: the next is tried)
                        why["figure_would_not_go_there"] += 1
                        why_said.setdefault("figure_would_not_go_there", str(r["error"])[:200])
                        continue
                    v = r.get("verdict") or {}
                    coll_ = [c_ for c_ in (r.get("collisions") or []) if not (
                        isinstance(c_, dict) and (c_.get("a") in lift_ or c_.get("b") in lift_))]
                    joined_ = {k_: n_ for k_, n_ in (r.get("joined") or {}).items() if k_ not in lift_}
                    ok_ = v.get("ok") if (not lift_ and "ok" in v) else (not coll_ and bool(joined_))
                    if not ok_:
                        why["placed_on_trial_not_ok"] += 1
                        for c_ in (coll_ or v.get("collisions") or [])[:4]:
                            o_ = c_.get("with") or c_.get("b") or c_.get("part") if isinstance(c_, dict) else c_
                            if o_:
                                in_way[str(o_).split(".")[0]] += 1
                        continue
                    row = dict(cell=[c[0], c[1]], face=face, looks_toward=r.get("looks_toward"))
                    if r.get("arms"):
                        row["arms"] = {k: v_ for k, v_ in r["arms"].items() if k in ("right", "left")}
                    if lift_:
                        cs_ = [[q[0], q[1]] for q in (c, other) if q in under and q not in free]
                        row["unpave"] = cs_
                        row["then"] = (f"unpave({cs_}, level={level}) - the tiles on those studs come off, what "
                                       f"of them reaches beyond laid again - then minifig(cell={[c[0], c[1]]}, "
                                       f"level={level}, face={face}, ...)")
                    fits.append(row)
                    break
                if len(fits) >= limit:
                    break
    else:
        try:
            name = s._part_name(str(part))
        except Exception as e:
            return dict(error=str(e).strip("'\""))
        pn = name.removesuffix(".dat")
        P = Poses(M, s, model)
        sz0 = P.size(pn, 0)
        if sz0 is None:
            return dict(error=f"{pn} cannot be put on the grid: {P.base(pn, 0).get('error')}")
        tl = [int(x) for x in turns] if turns else [0, 90, 180, 270]
        f = s.lib.flat(name)
        id_of_ = lambda c_: str(c_.get("part") if isinstance(c_, dict) else c_).split(".")[0]
        for pass_ in ((0, 1) if under else (0,)):
            if len(fits) >= limit:
                break
            stand_ = free if pass_ == 0 else free | set(under)
            for c in (order_ if pass_ == 0 else
                      sorted(stand_, key=lambda c: ((c[0] - mi) ** 2 + (c[1] - mk) ** 2, c))):
                for t_ in tl:
                    sz = P.size(pn, t_)
                    base_ = [(c[0] + x, c[1] + z) for x in range(sz[0]) for z in range(sz[1])] if sz else []
                    lift_cells = [q for q in base_ if q in under and q not in free]
                    lift_ = sorted({under[q] for q in lift_cells})
                    if pass_ == 1 and not lift_:
                        continue                                    # (tried in the first pass)
                    tried += 1
                    if sz is None:
                        why["turn_not_on_the_grid"] += 1
                        continue
                    if not all(q in stand_ for q in base_):
                        why["its_base_not_all_on_free_studs"] += 1
                        why_said.setdefault("its_base", f"{sz0[0]} x {sz0[1]} studs")
                        continue
                    m = P.matrix(pn, t_, c[0], c[1], level)
                    fc = filled_cells(f, m, name=name, studs_up=None)
                    gone_ = set(lift_cells)
                    hit_ = [L for L, cs in fc.items() if L >= level and g.filled_in(L, cs) - (gone_ if L == level else set())]
                    if hit_:
                        why["its_reach_runs_into_parts"] += 1
                        continue
                    looked += 1
                    r = json.loads(M.place_on_grid(pn, str(color or "16"), cell=[c[0], c[1]], level=level, turn=t_,
                                                   model=model or "", dry_run=True))
                    w = r.get("would") or {}
                    if r.get("error"):
                        why["refused"] += 1
                        why_said.setdefault("refused", str(r["error"])[:300])
                        continue
                    coll_ = [c_ for c_ in (w.get("collide_with") or []) if id_of_(c_) not in lift_]
                    if coll_:
                        why["placed_on_trial_collides"] += 1
                        for c_ in coll_:
                            in_way[id_of_(c_)] += 1
                            if isinstance(c_, dict) and c_.get("why"):
                                why_said.setdefault("a_collision", c_["why"][:300])
                        continue
                    join_ = w.get("join")
                    if isinstance(join_, dict):
                        join_ = {k_: v_ for k_, v_ in join_.items() if k_ not in lift_}
                    elif isinstance(join_, list):
                        join_ = [x for x in join_ if id_of_(x) not in lift_]
                    # (a submodel standing on what is outside it - a park, a storey on the street's baseplate: the
                    # trial is in the submodel alone, and every place on those studs "joined nothing" - round 35)
                    held_out_ = not join_ and bool(base_) and all(q in g.outside_free.get(level, ()) for q in base_)
                    if not join_ and not held_out_:
                        why["placed_on_trial_joins_nothing"] += 1
                        continue
                    row = dict(cell=[c[0], c[1]], turn=t_, occupies=r.get("occupies"))
                    for k_ in ("covers", "reaches_past_its_base", "faces", "top_level"):
                        if r.get(k_):
                            row[k_] = r[k_]
                    if held_out_:
                        row["held_in_the_scene"] = (f"on the studs of what {g.mname} stands on in {s.main}: "
                                                    f"joined there, not in {g.mname} itself")
                    if lift_:
                        cs_ = [[q[0], q[1]] for q in lift_cells]
                        row["unpave"] = cs_
                        row["then"] = (f"unpave({cs_}, level={level}) - the tiles on those studs come off, what of "
                                       f"them reaches beyond laid again - then place_on_grid('{pn}', ..., "
                                       f"cell={[c[0], c[1]]}, level={level}, turn={t_})")
                    fits.append(row)
                    break
                if len(fits) >= limit:
                    break
    out.update(fits=fits, cells_and_turns_tried=tried, placed_on_trial=looked)
    if not fits:
        out["none"] = ("nothing fits there at this level: every free stud is too near a part (its reach counted) "
                       "or nothing would hold it - another level=, a bigger area, or plan(level) to see what is there")
        if why:
            out["why_not"] = dict(why.most_common())
            top_ = why.most_common(1)[0][0]
            words_ = dict(
                its_base_not_all_on_free_studs=f"its base ({why_said.get('its_base', '')}) finds no free studs "
                                               f"enough together in these cells",
                its_reach_runs_into_parts="what it reaches out to (leaves, a back, arms) runs into parts there",
                placed_on_trial_collides="placed on trial it runs into the parts named in `in_the_way`",
                placed_on_trial_joins_nothing="placed on trial it is joined to nothing: what is under it takes no "
                                              "stud of it (part_info says what it goes on)",
                refused="the placing tool refuses it: `refused`",
                turn_not_on_the_grid="the turns asked for do not stand on the grid",
                feet_not_on_two_free_studs="a figure's feet want two free studs side by side (an inside 1 stud "
                                           "deep, or studs taken)",
                something_over_it_within_12_plates=(
                    f"something is over the spot within a figure's height: {room[0]} plates of room at most over "
                    f"two free studs side by side, and a figure stands 12 (a roof or a floor too low: raise it, or "
                    f"stand the figure where nothing is over it)"),
                placed_on_trial_not_ok="placed on trial the figure runs into something or stands on nothing",
                figure_would_not_go_there="minifig() refuses the figure there: `figure_would_not_go_there`")
            out["none"] = f"nothing fits there at level {level}: most often, {words_.get(top_, top_)}"
        # (said as `why` too: the designers of a tram stop and a garden read `why` or nothing, and guessed)
        out["why"] = out["none"]
        if in_way:
            names_ = {}
            for i_, _ in in_way.most_common(5):
                try:
                    names_[i_] = s.find(i_, model).name.removesuffix(".dat")
                except Exception:
                    names_[i_] = "?"
            out["in_the_way"] = [dict(id=i_, part=names_[i_], times=n_) for i_, n_ in in_way.most_common(5)]
        for k_ in ("refused", "a_collision", "figure_would_not_go_there"):
            if why_said.get(k_):
                out[k_] = why_said[k_]
    return out


# ------------------------------------------------------------------ paving
def _cover(cells: set, sizes: list, along_i: bool = True) -> list[tuple[int, int, int, int]]:
    """Rectangles (i, k, a, b: a cells along i, b along k) of the given sizes - each either way round - that fill
    the cells exactly: the first cell left in scanning order is the corner of the largest one that fits there.
    along_i: scan rows of i (rectangles lie long along i where they can); else columns."""
    left = set(cells)
    out = []
    order = sorted(cells, key=(lambda c: (c[1], c[0])) if along_i else (lambda c: (c[0], c[1])))
    sizes = sorted({(min(a, b), max(a, b)) for a, b in sizes}, key=lambda ab: (-ab[0] * ab[1], -ab[1]))
    for c in order:
        if c not in left:
            continue
        got = None
        for a, b in sizes:
            for u, v in (((b, a), (a, b)) if along_i else ((a, b), (b, a))):
                r = [(c[0] + x, c[1] + z) for x in range(u) for z in range(v)]
                if all(q in left for q in r):
                    got = (c[0], c[1], u, v, r)
                    break
            if got:
                break
        if got is None:
            got = (c[0], c[1], 1, 1, [c])
        left -= set(got[4])
        out.append(got[:4])
    return out


def _cover_held(cells: set, sizes: list, held: set, tries: int = 12, seed: int = 7):
    """An exact cover of the cells by rectangles of the sizes (either way round), each holding on where it can:
    taking in a held cell (something under it or on it). First each cell that holds on nothing - those furthest
    from a held one first - gets the largest rectangle that also takes in a held cell; the rest is covered as
    _cover does, by scan orders and shuffled ones, the cover with fewest rectangles holding nothing and then
    fewest rectangles kept. Returns (rectangles (i, k, a, b), how many hold nothing)."""
    sz = sorted({(min(a, b), max(a, b)) for a, b in sizes}, key=lambda ab: (-ab[0] * ab[1], -ab[1]))
    cells = set(cells)
    held = set(held) & cells

    def containing(c, left):
        for a, b in sz:
            for u, v in {(a, b), (b, a)}:
                for x0 in range(u):
                    for z0 in range(v):
                        i0, k0 = c[0] - x0, c[1] - z0
                        r = [(i0 + x, k0 + z) for x in range(u) for z in range(v)]
                        if all(q in left for q in r):
                            yield (i0, k0, u, v, r)

    def far(c):
        return min((abs(c[0] - h[0]) + abs(c[1] - h[1]) for h in held), default=0)
    rng = random.Random(seed)
    best = None
    for t in range(max(2, tries)):
        left = set(cells)
        out = []
        loose_cells = sorted(cells - held, key=lambda c: (-far(c), rng.random() if t else 0, c))
        for c in loose_cells:
            if c not in left:
                continue
            opts = [f for f in containing(c, left) if any(q in held for q in f[4])]
            if opts:
                f = max(opts, key=lambda f: (sum(1 for q in f[4] if q not in held), len(f[4]), rng.random() if t else 0))
                left -= set(f[4])
                out.append(f)
        if t < 2:
            order = sorted(left, key=(lambda c: (c[1], c[0])) if t == 0 else (lambda c: (c[0], c[1])))
        else:
            order = list(left)
            rng.shuffle(order)
        along_i = t % 2 == 0
        for c in order:
            if c not in left:
                continue
            fits = []
            for a, b in sz:
                for u, v in (((b, a), (a, b)) if along_i else ((a, b), (b, a))):
                    r = [(c[0] + x, c[1] + z) for x in range(u) for z in range(v)]
                    if all(q in left for q in r):
                        fits.append((c[0], c[1], u, v, r))
            got = next((f for f in fits if any(q in held for q in f[4])), fits[0] if fits else (c[0], c[1], 1, 1, [c]))
            left -= set(got[4])
            out.append(got)
        loose = sum(1 for f in out if not any(q in held for q in f[4]))
        score = (loose, len(out))
        if best is None or score < best[0]:
            best = (score, [f[:4] for f in out])
    return best[1], best[0][0]


def _runs_in_row(cells_row: list[int]) -> list[tuple[int, int]]:
    """Runs of consecutive numbers: [(start, length)]."""
    out, cur = [], None
    for x in sorted(cells_row):
        if cur and x == cur[0] + cur[1]:
            cur[1] += 1
        else:
            if cur:
                out.append(tuple(cur))
            cur = [x, 1]
    if cur:
        out.append(tuple(cur))
    return out


def _split_run(n: int, lens: list[int], first: int | None = None) -> list[int]:
    """A run of n cells in pieces of the given lengths (largest first, or `first` to start with)."""
    out = []
    if first and first < n and first in lens:
        out.append(first)
        n -= first
    lens = sorted(set(lens), reverse=True)
    while n > 0:
        L = next((x for x in lens if x <= n), 1)
        out.append(L)
        n -= L
    return out


STYLES = ("random", "slabs", "running", "planks", "basket", "checker", "cobbles", "stones", "fewest")


def paving(M, s, cells, colors=None, style="random", level=None, sizes=None, border=None, leave=None, seed=0,
           share=0.5, along="", model=None, step=0, dry_run=False) -> dict:
    if style not in STYLES:
        return dict(error=f"style is one of {list(STYLES)}")
    try:
        area = _area(cells)
    except Exception:
        return dict(error="cells=[[i0, k0], [i1, k1]]: the rectangle to pave (or a list of rectangles)")
    if not area:
        return dict(error="cells=[[i0, k0], [i1, k1]] is needed")
    g = Ground(s, model)
    if level is None:
        level = g.best_level(area)
        if level is None:
            return dict(error="no free studs in these cells to pave on (plan(level) shows what is there)")
    level = int(level)
    free_all = g.free(level, area)
    free = free_all - _area(leave)
    if not free:
        return dict(error=f"no free studs at level {level} in these cells", free_studs_by_level=
                    {str(lv): len(g.free(lv, area)) for lv in sorted(g.free_studs) if g.free(lv, area)})
    cols = _weights(s, colors, "Light_Bluish_Grey")
    rng = random.Random(seed)
    P = Poses(M, s, model)
    i0 = min(c[0] for c in area)
    k0 = min(c[1] for c in area)
    i1 = max(c[0] for c in area)
    k1 = max(c[1] for c in area)
    if along not in ("", "x", "z"):
        return dict(error='along is "x" or "z" (the way rows run)')
    long_i = (along == "x") if along else (i1 - i0) >= (k1 - k0)
    tiles = dict(TILES)
    tiles.update(BIG_TILES)
    if style in ("cobbles", "stones"):
        tiles.update({("round",) + k: v for k, v in ROUND_TILES.items()})
    plan, skipped = [], []
    laid_as: dict = {}                                   # (a, b, colour) not made -> the sizes laid in its place
    taken = set()
    not_made: set = set()

    def size_ok(a, b, col, rnd=False):
        key = (("round",) if rnd else ()) + (min(a, b), max(a, b))
        p = tiles.get(key)
        return p if p and _made(M, s, p, col) else None

    # a colour no tile is made in: said at once, with the nearest colours that have tiles
    no_tile = [c for c, _ in cols if not any(_made(M, s, p_, c) for p_ in tiles.values())]
    nearest = {}
    if no_tile:
        by = s.lib.colours.by_code
        for c in no_tile:
            me = by.get(c)
            if me is None:
                continue
            cand = [k for k, v in by.items() if k != c and (v.alpha < 255) == (me.alpha < 255)
                    and _made(M, s, tiles[(1, 1)], k)]
            cand.sort(key=lambda k: sum((x - y) ** 2 for x, y in zip(by[k].rgb, me.rgb)))
            nearest[_colour_name(s, c)] = [_colour_name(s, k) for k in cand[:4]]
        if len(no_tile) == len(cols):
            return dict(error=f"no tile is made in {', '.join(_colour_name(s, c) for c in no_tile)}: nothing to lay",
                        nearest_colours_with_tiles=nearest)
        cols = [(c, w) for c, w in cols if c not in no_tile]

    def put(i, k, a, b, col, rnd=False):
        """One tile over cells i..i+a-1, k..k+b-1 - or smaller ones where this size is not made in the colour."""
        p = size_ok(a, b, col, rnd)
        if p is None:
            if a * b == 1:
                skipped.append((i, k))
                return
            # the sizes asked for that are made in the colour, else the largest tiles that fit (a 6 x 6 slab of 1 x 1
            # tiles, 36 a slab, was what sizes=[[6, 6]] laid where no 6 x 6 tile was known: the museum's floor)
            req = [ab for ab in (sizes_ or []) if size_ok(ab[0], ab[1], col)]
            fit = [ab for ab in sorted({k_ for k_ in tiles if len(k_) == 2}, key=lambda ab: (-ab[0] * ab[1], ab))
                   if min(ab) <= min(a, b) and max(ab) <= max(a, b) and size_ok(ab[0], ab[1], col)]
            got_ = _cover({(i + x, k + z) for x in range(a) for z in range(b)}, (req + fit) or [(1, 1)])
            if not rnd and (min(a, b), max(a, b)) in asked:
                laid_as.setdefault((min(a, b), max(a, b), col), set()).update(
                    f"{min(u, v)} x {max(u, v)}" for _, _, u, v in got_)
            for (x, z, u, v) in got_:
                put(x, z, u, v, col)
            return
        t = P.turn_for(p, a, b)
        if t is None:
            skipped.append((i, k))
            return
        plan.append((p, col, P.matrix(p, t, i, k, level)))
        for x in range(a):
            for z in range(b):
                taken.add((i + x, k + z))

    sizes_ = [tuple(int(v) for v in ab) for ab in sizes] if sizes else None
    asked = {(min(ab), max(ab)) for ab in (sizes_ or [])} | ({(2, 2)} if style == "slabs" and not sizes_ else set())
    # the border first: 1 x N tiles round the edge of the rectangle, in its own colour
    if border:
        bcol = s._color(border.get("color", "Dark_Bluish_Grey")) if isinstance(border, dict) else s._color(border)
        bw = int(border.get("width", 1)) if isinstance(border, dict) else 1
        ring = {c for c in free if c[0] < i0 + bw or c[0] > i1 - bw or c[1] < k0 + bw or c[1] > k1 - bw}
        lens = [n for n in (8, 6, 4, 3, 2, 1) if size_ok(1, n, bcol)]
        # rows along x on the two long... every side: runs along x for the k-edges, along z for the i-edges
        rows_x = {}
        for (i, k) in ring:
            if k < k0 + bw or k > k1 - bw:
                rows_x.setdefault(k, []).append(i)
        for k, xs in rows_x.items():
            for st, n in _runs_in_row(xs):
                x = st
                for L in _split_run(n, lens):
                    put(x, k, L, 1, bcol)
                    x += L
        rows_z = {}
        for (i, k) in ring - taken:
            rows_z.setdefault(i, []).append(k)
        for i, zs in rows_z.items():
            for st, n in _runs_in_row(zs):
                z = st
                for L in _split_run(n, lens):
                    put(i, z, 1, L, bcol)
                    z += L
    rest = free - taken
    if style in ("random", "cobbles"):
        if style == "cobbles":
            menu = sizes_ and [(("sq", a, b), 1.0) for a, b in sizes_] or \
                [(("round", 1, 1), 3.0), (("sq", 1, 1), 2.0), (("sq", 1, 2), 2.0), (("round", 2, 2), 0.6), (("sq", 2, 2), 0.6)]
        else:
            menu = [(("sq", a, b), float(a * b) ** 0.5) for a, b in (sizes_ or [(2, 2), (1, 2), (1, 1), (2, 4), (1, 4), (1, 3)])]
        for c in sorted(rest, key=lambda c: (c[1], c[0]) if long_i else (c[0], c[1])):
            if c in taken:
                continue
            col = _pick(rng, cols)
            order = sorted(menu, key=lambda mw: -rng.random() ** (1.0 / max(mw[1], 1e-6)))
            done = False
            for (kind, a, b), _w in order:
                rnd = kind == "round"
                if not size_ok(a, b, col, rnd):
                    continue
                for u, v in (((a, b), (b, a)) if rng.random() < 0.5 else ((b, a), (a, b))):
                    r = [(c[0] + x, c[1] + z) for x in range(u) for z in range(v)]
                    if all(q in rest and q not in taken for q in r):
                        put(c[0], c[1], u, v, col, rnd)
                        done = True
                        break
                if done:
                    break
            if not done:
                put(c[0], c[1], 1, 1, col)
    elif style == "slabs":
        a, b = (sizes_[0] if sizes_ else (2, 2))
        for i in range(i0, i1 + 1, a):
            for k in range(k0, k1 + 1, b):
                r = [(i + x, k + z) for x in range(a) for z in range(b)]
                if all(q in rest for q in r):
                    put(i, k, a, b, _pick(rng, cols))
        # what is left at the edges and round what stands there: the largest tiles no larger than a slab (a strip
        # four wide beside 6 x 6 slabs was laid in 1 x 2 tiles)
        edge = [ab for ab in sorted({k_ for k_ in tiles if len(k_) == 2}, key=lambda ab: (-ab[0] * ab[1], ab))
                if min(ab) <= min(a, b) and max(ab) <= max(a, b)] or [(1, 2), (1, 1)]
        for (i, k, u, v) in _cover(rest - taken, edge + [(1, 1)], long_i):
            put(i, k, u, v, _pick(rng, cols))
    elif style in ("running", "planks"):
        L0 = max(sizes_[0]) if sizes_ else (2 if style == "running" else 4)
        lens_all = [1, 2, 3, 4, 6, 8]
        prev_joints: set = set()
        rows = {}
        for (i, k) in rest:
            rows.setdefault(k if long_i else i, []).append(i if long_i else k)
        for n_row, r in enumerate(sorted(rows)):
            joints = set()
            for st, n in _runs_in_row(rows[r]):
                pos = st
                if style == "running":
                    off = (L0 // 2) if (r - (k0 if long_i else i0)) % 2 else 0
                    pieces = _split_run(n, [L0] + [x for x in lens_all if x < L0], first=off or None)
                else:
                    pieces, left = [], n
                    # (the lengths asked for, longest first - sizes=[[1, 8], [1, 6], ...] laid the same 2 to 6
                    # long planks as none: "fewer, longer tiles" was what it was asked for)
                    plank = sorted({max(ab) for ab in sizes_}, reverse=True) if sizes_ else None
                    while left > 0:
                        # the plank's colour first, then a length made in it: a 1 x 8 tile has never been made
                        # in Medium Nougat, and a floor of it with sizes=[[1, 8], [1, 6], [1, 4]] came out cut
                        # into short pieces, about four studs long (`not_made` says which)
                        col_ = _pick(rng, cols)
                        if plank:
                            choices = [x for x in plank if x <= left and size_ok(1, x, col_)] or \
                                [x for x in plank if x <= left] or [left]
                        else:
                            choices = [x for x in (2, 3, 4, 6) if x <= left and size_ok(1, x, col_)] or \
                                [x for x in (2, 3, 4, 6) if x <= left] or [left]
                            rng.shuffle(choices)
                        for x in plank or ():
                            if x <= left and not size_ok(1, x, col_):
                                not_made.add((x, col_))
                        L = next((x for x in choices if (pos + sum(L_ for L_, _ in pieces) + x) not in prev_joints
                                  or x == left), choices[0])
                        pieces.append((L, col_))
                        left -= L
                for L in pieces:
                    L, col = L if isinstance(L, tuple) else (L, _pick(rng, cols))
                    if long_i:
                        put(pos, r, L, 1, col)
                    else:
                        put(r, pos, 1, L, col)
                    pos += L
                    joints.add(pos)
            prev_joints = joints
    elif style == "basket":
        for i in range(i0, i1 + 1, 2):
            for k in range(k0, k1 + 1, 2):
                blk = [(i + x, k + z) for x in range(2) for z in range(2)]
                col = _pick(rng, cols)
                if all(q in rest for q in blk):
                    if ((i - i0) // 2 + (k - k0) // 2) % 2 == 0:
                        put(i, k, 2, 1, col)
                        put(i, k + 1, 2, 1, col)
                    else:
                        put(i, k, 1, 2, col)
                        put(i + 1, k, 1, 2, col)
        for (i, k, u, v) in _cover(rest - taken, [(1, 2), (1, 1)], long_i):
            put(i, k, u, v, _pick(rng, cols))
    elif style == "checker":
        a = int(sizes_[0][0]) if sizes_ else 1
        two = [c for c, _w in cols][:2] if len(cols) > 1 else [cols[0][0], s._color("White")]
        for i in range(i0, i1 + 1, a):
            for k in range(k0, k1 + 1, a):
                r = [(i + x, k + z) for x in range(a) for z in range(a)]
                if all(q in rest for q in r):
                    put(i, k, a, a, two[((i - i0) // a + (k - k0) // a) % 2])
        for (i, k, u, v) in _cover(rest - taken, [(1, 1)], long_i):
            put(i, k, u, v, two[((i - i0) + (k - k0)) % 2])
    elif style == "fewest":
        # as few tiles as cover it: at each cell left the largest tile made in the colour that fits there, both
        # scanning orders tried (a museum's hall floor round its exhibits: 530 small tiles asked as 6 x 6 slabs, 158
        # at best by hand - round 32)
        want_ = {(min(ab), max(ab)) for ab in sizes_} if sizes_ else None
        col0 = max(cols, key=lambda cw: cw[1])[0]
        szs = [k_ for k_ in tiles if len(k_) == 2 and (want_ is None or k_ in want_) and size_ok(k_[0], k_[1], col0)]
        best_ = None
        for along_ in (long_i, not long_i):
            cov = _cover(rest - taken, szs + [(1, 1)], along_)
            if best_ is None or len(cov) < len(best_):
                best_ = cov
        for (i, k, u, v) in best_ or []:
            put(i, k, u, v, _pick(rng, cols))
    elif style == "stones":
        want = int(round(max(0.0, min(1.0, float(share))) * len(rest)))
        cand = sorted(rest)
        rng.shuffle(cand)
        laid = 0
        for c in cand:
            if laid >= want:
                break
            col = _pick(rng, cols)
            big = [(c[0] + x, c[1] + z) for x in range(2) for z in range(2)]
            near = {(q[0] + dx, q[1] + dz) for q in big for dx in (-1, 0, 1) for dz in (-1, 0, 1)}
            if rng.random() < 0.6 and all(q in rest for q in big) and not (near & taken) and size_ok(2, 2, col, True):
                put(c[0], c[1], 2, 2, col, True)
                laid += 4
            elif c in rest and not ({(c[0] + dx, c[1] + dz) for dx in (-1, 0, 1) for dz in (-1, 0, 1)} & taken) \
                    and size_ok(1, 1, col, True):
                put(c[0], c[1], 1, 1, col, True)
                laid += 1
    by_col_ = {}
    for _p, col_, _m in plan:
        # (tiles and cells by colour: an observatory's builder compared part totals to see what was laid - round 35)
        n_ = _colour_name(s, col_)
        by_col_[n_] = by_col_.get(n_, 0) + 1
    out = dict(style=style, level=level, top_level=level + 1, cells_paved=len(taken), free_cells=len(free),
               parts=len(plan), by_part=_part_counts(s, plan),
               by_colour=dict(sorted(by_col_.items(), key=lambda kv: -kv[1])))
    if nearest:
        out["no_tile_in"] = dict(colours=nearest, what="no tile is made in these colours: the others given were "
                                                     "laid in their place (the nearest colours that have tiles here)")
    if not_made:
        out["not_made"] = dict(sizes=sorted(f"1 x {x} in {_colour_name(s, c)}" for x, c in not_made),
                               what="planks of these lengths have never been made in these colours: shorter ones "
                                    "were laid there (colours= without them, or sizes= they are made in)")
    big_ = [(a, b, c) for (a, b, c) in laid_as if a > 1]
    if big_:
        out["not_made_so_laid_as"] = dict(
            sizes={f"{a} x {b} in {_colour_name(s, c)}": sorted(laid_as[(a, b, c)]) for a, b, c in big_[:8]},
            what="no tile of these sizes is made in these colours: each was laid as the largest tiles that are (sizes= "
                 "of another size, or a colour it is made in - colours(<part>) says which)")
    n_cells = max(1, len(taken))
    if len(plan) >= 100 and len(plan) / n_cells > 0.45:
        out["many_small_tiles"] = (
            f"{len(plan)} tiles for {len(taken)} cells: larger ones lay it with fewer parts - style='fewest' (the "
            f"largest tiles made in the colour wherever they fit), style='slabs' with "
            f"sizes=[[2, 4]], [[4, 4]], [[6, 6]] or [[8, 16]] (a square, a floor), "
            + ("sizes=[[2, 2]] for a checker of 2 x 2 squares, " if style == "checker" else "")
            + "or style='random' with sizes=[[2, 4], [2, 6], [4, 4]]. Tiles are often the largest share of a scene's "
              "parts (the official modulars: 14-22% of theirs)")
    left_open = sorted(free - taken)
    if left_open and style != "stones":
        out["left_open"] = dict(n=len(left_open), cells=[list(c) for c in left_open[:20]],
                                why="no tile of a size that fits is made in the colour picked there")
    # a map of the pattern: each tile's cells by its colour's initial (upper case at its corner)
    if (i1 - i0) <= 64 and (k1 - k0) <= 64:
        lab = {}
        for part, col, m in plan:
            nm = _colour_name(s, col)
            lab[col] = lab.get(col) or next((ch for ch in nm.replace("_", "") if ch.isalpha() and ch.lower() not in
                                             {v.lower() for v in lab.values()}), "?")
        cellcol = {}
        for n_, (part, col, m) in enumerate(plan):
            # (the cells each tile fills, from its shape where it lies; tile by tile in upper and lower case, so
            # that the tiles' outlines show where two of one colour lie side by side)
            f = s.lib.flat(part + ".dat")
            fc = filled_cells(f, m, name=part + ".dat", studs_up=False, levels=[level])
            for c in fc.get(level, set()):
                cellcol[c] = lab[col].upper() if n_ % 2 else lab[col].lower()
        rows = []
        for k in range(k0, k1 + 1):
            rows.append(f"k={k:>3} " + "".join(cellcol.get((i, k), "o" if (i, k) in free_all else ".") for i in range(i0, i1 + 1)))
        out["map"] = rows
        out["legend"] = dict({v: _colour_name(s, c) for c, v in lab.items()},
                             o="a free stud left open", **{".": "no free stud there",
                                                           "case": "upper and lower case by turns, tile by tile"})
    from .style import tiled_over
    if dry_run:
        out["dry_run"] = "nothing was laid"
        tw = tiled_over(s, adding=len(plan))
        return dict(tw, **out) if tw else out
    if not plan:
        return dict(error="nothing to lay", **out)
    ids = _lay(s, plan, model, step)
    rep = _report(s, out, ids, model)
    tw = tiled_over(s) if isinstance(rep, dict) and "error" not in rep else None
    if tw:
        if rep.get("warning") and tw.get("warning"):
            tw["warning"] = rep.pop("warning") + "; " + tw["warning"]
        rep = dict(tw, **rep)
    return rep


def _tiles_at(s, model, area: set | None = None) -> list:
    """The tiles lying flat in a model (not inside its submodels): (ref, level, cells) each - a part with no
    stud on top, at most a plate thick, square to the grid, its outline whole cells."""
    scope = s.doc().scope
    mdl = s.model(model or None)
    out, seen = [], {}
    for r in mdl.refs:
        name = r.name if isinstance(r.name, str) else ""
        if not name.lower().endswith(".dat") or s._is_sticker(name):
            continue
        if name not in seen:
            f = scope.flat(name) if scope.file(name) is not None else s.lib.flat(name)
            fl = scope.file(name) or s.lib.file(name)
            ok = None
            if f is not None and len(f.tris):
                lo, hi = f.bbox()
                title = (getattr(fl, "title", "") or "").lstrip("~")
                if title.startswith("Tile") and float(hi[1] - lo[1]) <= 8.5:
                    ok = (np.asarray(lo, float), np.asarray(hi, float))
            seen[name] = ok
        box = seen[name]
        if box is None:
            continue
        R = np.asarray(r.m, float)[:3, :3]
        if abs(abs(R[1, 1]) - 1.0) > 1e-3 or R[1, 1] < 0:
            continue                                            # (not lying flat, face up)
        lo, hi = box
        cs = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        w = cs @ R.T + np.asarray(r.m, float)[:3, 3]
        wl, wh = w.min(0), w.max(0)
        lv = -float(wh[1]) / 8.0
        if abs(lv - round(lv)) > 0.06:
            continue
        i0, i1 = float(wl[0]) / 20.0, float(wh[0]) / 20.0
        k0, k1 = float(wl[2]) / 20.0, float(wh[2]) / 20.0
        if max(abs(v - round(v)) for v in (i0, i1, k0, k1)) > 0.02:
            continue                                            # (its outline is not whole cells: off the grid)
        cells = {(i, k) for i in range(int(round(i0)), int(round(i1))) for k in range(int(round(k0)), int(round(k1)))}
        if area is not None and not (cells & area):
            continue
        out.append((r, int(round(lv)), cells))
    return out


def unpave(M, s, cells, level=None, model=None, step=0, dry_run=False) -> dict:
    """Take the tiles off an area, so that its studs are free again (for a stall, a bench, a figure, a tree
    put later); a tile partly in the area goes too, and its cells outside it are tiled again in its colour."""
    try:
        area = _area(cells)
    except Exception:
        return dict(error="cells=[[i0, k0], [i1, k1]]: the area to take the tiles off (or a list of rectangles)")
    if not area:
        return dict(error="cells=[[i0, k0], [i1, k1]] is needed")
    found = _tiles_at(s, model, area)
    if not found:
        return dict(error="no tiles lie in these cells (plan(level) shows what is there)")
    by_lv = collections.Counter(lv for _r, lv, _c in found)
    if level is None:
        level = max(by_lv, key=lambda lv: (by_lv[lv], lv))
    level = int(level)
    found = [x for x in found if x[1] == level]
    if not found:
        return dict(error=f"no tiles lie at level {level} in these cells", tiles_by_level={str(k): v for k, v in sorted(by_lv.items())})
    P = Poses(M, s, model)
    plan, gone = [], collections.Counter()
    for r, _lv, cs in found:
        gone[f"{str(r.name).removesuffix('.dat')} {_colour_name(s, r.color)}"] += 1
        rest = cs - area
        if not rest:
            continue
        # its cells outside the area tiled again in its colour: the largest tiles made in it that fit
        sizes = [ab for ab in TILES if _made(M, s, TILES[ab], r.color)] or [(1, 1)]
        for (i, k, a, b) in _cover(rest, sizes):
            p = TILES.get((min(a, b), max(a, b)))
            t = P.turn_for(p, a, b) if p else None
            if t is None:
                for x in range(a):
                    for z in range(b):
                        plan.append(("3070b", r.color, P.matrix("3070b", 0, i + x, k + z, level)))
                continue
            plan.append((p, r.color, P.matrix(p, t, i, k, level)))
    freed = set().union(*(cs for _r, _lv, cs in found)) & area
    out = dict(level=level, taken_off=sum(gone.values()), by_part=dict(gone.most_common()), cells_cleared=len(freed))
    if plan:
        out["tiled_again"] = dict(n=len(plan), by_part=_part_counts(s, plan),
                                  why="tiles reaching out of the area: taken off whole, their cells outside it "
                                      "tiled again in their colour")
    if dry_run:
        out["dry_run"] = "nothing was taken off"
        out["would_take_off"] = [r.id for r, _lv, _c in found][:60]
        return out
    with s.one_step():
        s._snapshot()
        for r, _lv, _c in found:
            s.remove(r.id, model or None)
        ids = [s._add_raw(_present_number(s, part) + ".dat", col, m, model or None, step or None)
               for part, col, m in plan]
        out["removed"] = [r.id for r, _lv, _c in found][:60]
        out = _report(s, out, ids, model)
    g = Ground(s, model)
    out["free_studs_now"] = len(g.free(level, area))
    return out


# ------------------------------------------------------------------ scatter
def _parse_parts(s, parts, renamed: dict | None = None) -> list[tuple[str, int, float]]:
    """[(part, colour, weight)] from "part:colour[:weight]" specs (or dicts, or lists); renamed: filled with the
    old numbers among them and the numbers they go in under now."""
    out = []
    for p in parts or []:
        if isinstance(p, str):
            bits = p.split(":")
            part, col, w = bits[0], (bits[1] if len(bits) > 1 else "16"), float(bits[2]) if len(bits) > 2 else 1.0
        elif isinstance(p, dict):
            part, col, w = str(p["part"]), str(p.get("color", "16")), float(p.get("weight", 1.0))
        else:
            part, col, w = str(p[0]), str(p[1]) if len(p) > 1 else "16", float(p[2]) if len(p) > 2 else 1.0
        now = s._part_name(part).removesuffix(".dat")
        if renamed is not None and now != part.removesuffix(".dat"):
            renamed[part] = now
        out.append((now, s._color(col), w))
    return out


def _no_stud_holds(s, P, part: str) -> str:
    """'' when the part, set on studs where the grid puts it, is joined to one of them; else why it is not - what
    holes its data has. (Scattered flowers no stud holds - a stem with no hole, 3741; a flower head whose one
    hole takes a bar, 3742; a 2 x 2 flower whose data has no hole at all, 98262 - lay loose or ran into the studs
    under them, `placed` said nothing of it, and three designers found them in check afterwards.)"""
    from .connect import find_joints
    from .document import Instance
    from .session import _what
    g = P.base(part, 0)
    occ = g.get("occupies") or [[0, 0], [0, 0]]
    insts = []
    for i in range(int(occ[0][0]), int(occ[1][0]) + 1):
        for k in range(int(occ[0][1]), int(occ[1][1]) + 1):
            m = np.eye(4)
            m[:3, 3] = [20.0 * i + 10.0, -8.0, 20.0 * k + 10.0]      # a 1 x 1 plate on each cell it takes, level 0
            insts.append(Instance("3024.dat", 16, m, (("probe", len(insts)),), 0, len(insts)))
    n = len(insts)
    name = s._part_name(part)
    insts.append(Instance(name, 16, P.matrix(part, 0, 0, 0, 1), (("probe", n),), 0, n))
    try:
        js, _w = find_joints(insts, s.an.cdb, s.doc().scope, only=[n])
    except Exception:
        return ""
    if any(n in (j.a, j.b) for j in js):
        return ""
    try:
        holes = sorted({_what(c) for c in (s.an.cdb.of(name, s.doc().scope) or []) if not c.male})
    except Exception:
        holes = []
    if not holes:
        return "its data has no hole for a stud to go into"
    why = f"no stud goes into it: its holes are {', '.join(holes)}"
    if "bar hole" in holes:
        why += " (a bar hole takes a bar or a stem's end, not a stud: put it on a stem by attach)"
    return why


def scatter(M, s, parts, cells, level=None, count=0, share=0.3, spacing=0, seed=0, model=None, step=0,
            dry_run=False) -> dict:
    renamed = {}
    try:
        menu = _parse_parts(s, parts, renamed)
    except KeyError as e:
        return dict(error=str(e))
    if not menu:
        return dict(error='parts: what to scatter - "part:colour" (or "part:colour:weight") each, or {"part", '
                          '"color", "weight"}')
    P = Poses(M, s, model)
    # parts no stud holds are left out before anything is laid (they would lie loose wherever they went)
    left_out = {}
    for part, _c, _w in menu:
        if part not in left_out and P.size(part, 0) is not None:
            why = _no_stud_holds(s, P, part)
            if why:
                left_out[part] = why
    if left_out:
        menu = [x for x in menu if x[0] not in left_out]
        lo_ = [dict(part=p, why=w) for p, w in left_out.items()]
        if not menu:
            return dict(error="none of these parts sits on a stud, so scattered they would lie loose - flowers "
                              "and plants that do: 33291, 24866, 32607, 6255, 3062b", left_out=lo_)
    try:
        area = _area(cells)
    except Exception:
        return dict(error="cells=[[i0, k0], [i1, k1]]: where to scatter (or a list of rectangles)")
    g = Ground(s, model)
    if level is None:
        level = g.best_level(area)
        if level is None:
            return dict(error="no free studs in these cells (plan(level) shows what is there)")
    level = int(level)
    free = g.free(level, area)
    if not free:
        return dict(error=f"no free studs at level {level} in these cells")
    rng = random.Random(seed)
    # which turns each part takes: one that stands on one stud turns freely (in steps of 15 degrees here)
    turns = {}
    for part, _c, _w in menu:
        sz = P.size(part, 0)
        if sz is None:
            return dict(error=f"{part} cannot be put on the grid: {P.base(part, 0).get('error')}")
        turns[part] = list(range(0, 360, 15)) if sz == (1, 1) else [0, 90, 180, 270]
        if sz == (1, 1):
            # the turns that keep its shape inside its own cell, where it has some: a flower plate with tabs (33291)
            # put at a quarter turn spread its tabs into the four cells round it, and none of them took one
            # after it at any turn; the sets turn it 45 degrees beside another
            f_ = s.lib.flat(part + ".dat")
            own = [t for t in turns[part]
                   if all(cs <= {(0, 0)} for L, cs in filled_cells(f_, P.matrix(part, t, 0, 0, 0),
                                                                   name=part + ".dat", studs_up=None).items())]
            if own:
                turns[part] = own
    target = int(count) if count else int(round(max(0.0, min(1.0, float(share))) * len(free)))
    foot_ = {}
    past_edge = [0]
    why_room = collections.Counter()

    def on_footprint(cs) -> bool:
        """Whether something fills each of these cells below the level scattered on: the model's ground, as seen
        from above. Worked out over the cells asked about - the area and two cells round it at once, a cell
        further out alone - not over 40 levels of the whole scene (round 35: a campus of 29,568 parts)."""
        todo = [c for c in cs if c not in foot_]
        if todo:
            if not foot_:
                todo = list(set(todo) | {(c[0] + a, c[1] + b) for c in free for a in range(-2, 3)
                                         for b in range(-2, 3)})
            got = set()
            for L in range(level - 40, level):
                got |= g.filled_in(L, todo)
            for c in todo:
                foot_[c] = c in got
        return all(foot_[c] for c in cs)
    cand = sorted(free)
    rng.shuffle(cand)
    used = set()                 # base cells taken
    taken: dict[int, set] = {}   # cells the scattered parts' shapes fill, by level
    plan, refused = [], 0
    weights = [((p, c), w) for p, c, w in menu]
    for c in cand:
        if len(plan) >= target:
            break
        if spacing and any((c[0] + dx, c[1] + dz) in used for dx in range(-spacing, spacing + 1)
                           for dz in range(-spacing, spacing + 1)):
            continue
        part, col = _pick(rng, weights)
        ok = False
        # every turn in a shuffled order before the cell is given up (three tries at random: a 1 x 1 round plate
        # with tabs, 33291, fits beside another only turned near 45 degrees - as the sets have them, 128 pairs of
        # 128 - and half the flowers asked for found no room, none on a 1 x 2 box against a wall)
        tl_ = list(turns[part])
        rng.shuffle(tl_)
        for t in tl_:
            sz = P.size(part, t)
            if sz is None:
                continue
            base = [(c[0] + x, c[1] + z) for x in range(sz[0]) for z in range(sz[1])]
            if not all(q in free and q not in used for q in base):
                continue
            m = P.matrix(part, t, c[0], c[1], level)
            f = s.lib.flat(part + ".dat")
            fc = filled_cells(f, m, name=part + ".dat", studs_up=None)
            clash = False
            for L, cs in fc.items():
                if L < level:
                    continue
                # (what an earlier one reaches into counts, its own cell too: a petal plate's petals come 0.9 LDU
                # past its cell, into the round plate beside it)
                if cs & taken.get(L, set()) or g.filled_in(L, cs):
                    clash = True
                    why_room["a part there" if g.filled_in(L, cs) else "one scattered already"] += 1
                    break
                # (nor out over the edge of the model, where nothing is under it: a farm's designer took nine
                # flowers off again, their leaves past the baseplate's edge and the model wider than asked)
                if not on_footprint(cs):
                    clash = True
                    past_edge[0] += 1
                    break
            if clash:
                continue
            for L, cs in fc.items():
                taken.setdefault(L, set()).update(cs)
            used.update(base)
            plan.append((part, col, m))
            ok = True
            break
        if not ok:
            refused += 1
    out = dict(level=level, free_studs=len(free), placed=len(plan), by_part=_part_counts(s, plan))
    if renamed:
        # (coal scattered as 4073 went in as 6141, and a clean-up that looked for 4073 found 17 of 40)
        out["renumbered"] = dict(renamed, what="old numbers: laid under the number LDraw gives each now - "
                                               "list_parts(part=...) and bom() find them under it")
    if left_out:
        out = dict(left_out=[dict(part=p, why=w) for p, w in left_out.items()], **out)
    if len(plan) < target:
        out["fewer_than_asked"] = (f"{target} asked, {len(plan)} found room: the rest would have stood in a part or "
                                   f"in one already scattered (their leaves count) - a lower share, fewer big plants, "
                                   f"or more cells")
    if past_edge[0]:
        out["kept_off_the_edge"] = (f"{past_edge[0]} places tried left out: the part's leaves would have hung "
                                    f"out past the edge of the model, over nothing")
    made_check(M, s, menu, out)
    if not plan:
        # what was in the way, said (a cafe's and a gym's builders heard "nothing found room" over planters under a
        # sill band, and looked for it - round 35): the parts over these cells within two bricks up, above the
        # studs scattered on
        try:
            is_ = [c_[0] for c_ in free]
            ks_ = [c_[1] for c_ in free]
            box_ = [[min(is_) * 20.0 + 1.0, -8.0 * (level + 6), min(ks_) * 20.0 + 1.0],
                    [(max(is_) + 1) * 20.0 - 1.0, -8.0 * level - 5.0, (max(ks_) + 1) * 20.0 - 1.0]]
            got_ = s.parts_in(box=box_, model=model, limit=12)
            over_ = [r_["id"] for r_ in (got_.get("parts") or []) if isinstance(r_, dict)][:12]
        except Exception:
            over_ = []
        why_ = {k_: v_ for k_, v_ in why_room.items() if v_}
        if past_edge[0]:
            why_["past the edge"] = past_edge[0]
        if why_:
            out["tries_refused"] = why_
        if over_:
            out["in_the_way"] = dict(parts=over_, what="the parts over these cells within two bricks up: the "
                                                       "plants would have stood in them - list_parts(near=...) "
                                                       "says where each is")
    if dry_run:
        out["dry_run"] = "nothing was placed"
        out["would_place"] = [dict(part=p, at=[round(float(v), 1) for v in m[:3, 3]]) for p, _c, m in plan[:40]]
        return out
    if not plan:
        over_ = (out.get("in_the_way") or {}).get("parts") or []
        return dict(error="nothing found room" + (f" - in the way, within two bricks over these cells: "
                                                  f"{', '.join(over_)}" if over_ else ""), **out)
    with s.one_step():
        ids = _lay(s, plan, model, step)
        return _report(s, out, ids, model, drop_loose=True)


def made_check(M, s, menu, out) -> bool:
    bad = [f"{p} in {_colour_name(s, c)}" for p, c, _w in menu if not _made(M, s, p, c)]
    if bad:
        out["colours_never_made"] = bad
    return not bad


# ------------------------------------------------------------------ trees
TREES = {
    # (part, turn step, colour role) from the trunk's top up
    "round": [("2417", 0, "leaf"), ("3062b", None, "trunk"), ("2417", 130, "leaf"), ("3062b", None, "trunk"),
              ("2423", 250, "leaf"), ("2423", 40, "leaf"), ("32607", 160, "leaf")],
    "small": [("2423", 0, "leaf"), ("2423", 120, "leaf"), ("2423", 240, "leaf"), ("32607", 60, "leaf")],
    "pine": [("3471", 0, "leaf")],
    "cone": [("2435", 0, "leaf")],
    "bush": [("6255", 0, "leaf"), ("6255", 140, "leaf"), ("32607", 70, "leaf")],
    # flat pads of leaves in layers up a bare trunk, each turned another way: the pine of a Chinese or Japanese
    # garden, a cedar, a willow's tiers
    "layered": [("2417", 0, "leaf"), ("3062b", None, "trunk"), ("3062b", None, "trunk"), ("2417", 165, "leaf"),
                ("3062b", None, "trunk"), ("2423", 290, "leaf"), ("3062b", None, "trunk"), ("2423", 70, "leaf"),
                ("32607", 220, "leaf")],
    "bamboo": [],
}


def _on_stud(s, part: str, turn: float, cell, level: float, conns=None):
    """The pose that sets a part's stud hole (the one on its own vertical axis through the origin, else its
    first) on the stud of `cell` whose top is at `level`, turned `turn` degrees about it - any turn.
    conns: the part's connectors (part space) when the caller has them already."""
    rows = [r for r in (conns if conns is not None else s.connectors(part + ".dat"))
            if r["what"] in ("stud hole", "square socket") and abs(r["axis"][1]) > 0.9]
    if not rows:
        raise KeyError(f"{part} has no stud hole underneath")
    h = min(rows, key=lambda r: (abs(r["at"][0]) + abs(r["at"][2]), -r["at"][1]))
    mouth = np.array([h["at"][0], h["at"][1] + h["length"] / 2.0, h["at"][2]], float)
    a = np.radians(turn)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    m = np.eye(4)
    m[:3, :3] = R
    m[:3, 3] = np.array([20.0 * cell[0] + 10.0, -8.0 * level, 20.0 * cell[1] + 10.0]) - R @ mouth
    return m


def _stack_height(s, part: str, conns=None) -> float | None:
    """How many plates up a part's stud on its own axis stands (what goes on it goes there), or None."""
    conns = conns if conns is not None else s.connectors(part + ".dat")
    rows = [r for r in conns if r["what"] == "stud" and r["axis"][1] < -0.9
            and abs(r["at"][0]) < 1 and abs(r["at"][2]) < 1]
    holes = [r for r in conns if r["what"] in ("stud hole", "square socket") and abs(r["axis"][1]) > 0.9]
    if not rows or not holes:
        return None
    h = min(holes, key=lambda r: (abs(r["at"][0]) + abs(r["at"][2]), -r["at"][1]))
    mouth_y = h["at"][1] + h["length"] / 2.0
    stud_base_y = rows[0]["at"][1] + rows[0]["length"] / 2.0
    return round((mouth_y - stud_base_y) / 8.0, 3)


def tree(M, s, cell, kind="round", level=None, height=0, trunk_color="Reddish_Brown", leaf_color="Green", seed=0,
         model=None, step=0, dry_run=False, near=2, _ran=None) -> dict:
    # _ran: {cell: what the tree ran into there once placed} - the cells given up, the next one tried (below)
    asked_ = dict(cell=cell, kind=kind, level=level, height=height, trunk_color=trunk_color, leaf_color=leaf_color,
                  seed=seed, model=model, step=step, dry_run=dry_run, near=near)
    if kind not in TREES:
        return dict(error=f"kind is one of {list(TREES)}")
    if not cell or len(cell) != 2:
        return dict(error="cell=[i, k]: the stud the tree stands on")
    c0 = (int(cell[0]), int(cell[1]))
    try:
        near = max(0, min(int(near or 0), 6))
    except (TypeError, ValueError):
        return dict(error="near: how many studs from the cell the tree may stand instead (0: that cell or nothing)")
    g = Ground(s, model)
    c0_free = True

    def covering(c):
        # what stands on a cell: the parts whose boxes take in its middle, the highest first
        hits = []
        for kk, f, lo, hi in g._boxes:
            if lo[0] - 0.5 <= 20 * c[0] + 10 <= hi[0] + 0.5 and lo[2] - 0.5 <= 20 * c[1] + 10 <= hi[2] + 0.5:
                hits.append((float(lo[1]), g.owners[kk].split(".")[0]))
        seen = []
        for _y, o in sorted(hits):
            if o not in seen:
                seen.append(o)
        return seen[:4]
    if level is None:
        lvls = [lv for lv in g.free_studs if g.free(lv, [c0])]
        if lvls:
            level = max(lvls)
        else:
            # (the stud asked for is taken - a flower on it, a wall: the level most free studs round it are at)
            sq = [(c0[0] + a, c0[1] + b) for a in range(-near, near + 1) for b in range(-near, near + 1)]
            level = g.best_level(sq) if near else None
            if level is None:
                return dict(error=f"no free stud at cell {list(c0)}" + (f" or within {near} studs of it" if near else "")
                                  + " (plan(level) shows the free studs)", taken_by=covering(c0))
            c0_free = False
    level = float(level)
    if c0_free and abs(level - round(level)) < 1e-6:
        # (a level given: is the stud there free? A street block's tree was planted 2 LDU into the tile over it,
        # where "stud taken" was looked for - round 32. The nearest free stud round it, as with no level given)
        try:
            fr_ = g.free(int(round(level)), [c0])
        except Exception:
            fr_ = None
        if fr_ is not None and c0 not in fr_:
            c0_free = False
            if not near:
                return dict(error=f"no free stud at cell {list(c0)} at level {int(round(level))}: it is taken or "
                                  f"covered (near=0 keeps the tree there or nowhere; plan({int(round(level))}) shows "
                                  f"the free studs)", taken_by=covering(c0))
    # the cells it may stand on: the one asked for, then those round it, nearest first, with a free stud at this level
    cells = [c0] if c0_free else []
    if near and abs(level - round(level)) < 1e-6:
        ring = sorted((a * a + b * b, round(math.atan2(b, a), 6), (c0[0] + a, c0[1] + b))
                      for a in range(-near, near + 1) for b in range(-near, near + 1) if a or b)
        free_here = g.free(int(round(level)), [q for _d, _t, q in ring])
        cells += [q for _d, _t, q in ring if q in free_here]
    if _ran:
        cells = [q for q in cells if q not in _ran]
    rng = random.Random(seed)
    tcol, lcol = s._color(trunk_color), s._color(leaf_color)
    base_turn = rng.choice(range(0, 360, 15))
    seq = []
    if kind == "bamboo":
        n = int(height) or 6
        for k in range(n):
            if k >= 2 and k % 2 == 0 or k == n - 1:
                seq.append(("30176", (base_turn + 137 * k) % 360, lcol))
            else:
                seq.append(("3062b", 0, lcol))
    else:
        n = int(height) if height else {"round": 3, "small": 2, "pine": 1, "cone": 1, "bush": 0, "layered": 2}[kind]
        seq += [("3062b", 0, tcol)] * n
        recipe = list(TREES[kind])
        if kind in ("round", "layered") and n > 3:
            # a taller tree has a taller crown, not the same crown on a longer pole: a layer of 6 x 5 leaves
            # more under it for every two bricks of trunk past three
            extra = (n - 2) // 2
            seq[-extra * 2:] = []
            for e_ in range(extra):
                recipe = [("2417", 95 + 120 * e_, "leaf"), ("3062b", None, "trunk")] + recipe
        for part, dt, role in recipe:
            t = 0 if dt is None else (base_turn + dt + rng.choice((-15, 0, 15))) % 360
            seq.append((part, t, tcol if role == "trunk" else lcol))
    bx = _base_extent(s, model)

    def past_of(plan_) -> float:
        # how far (LDU) the farthest part reaches past the base the scene stands on (half an LDU let through, as
        # review() lets them since round 31: let through 2, a sports day's trees stood with leaves 1 to 1.4 LDU
        # past the base, and review() named them - round 34)
        if bx is None:
            return 0.0
        worst = 0.0
        for part, _col, m in plan_:
            p = s._hull(part + ".dat")
            if len(p):
                w = p @ m[:3, :3].T + m[:3, 3]
                lo, hi = w.min(0), w.max(0)
                worst = max(worst, bx[0] - lo[0], hi[0] - bx[1], bx[2] - lo[2], hi[2] - bx[3])
        return max(0.0, float(worst) - 0.5)

    conns_of: dict = {}               # (each part's connectors, asked once: the turns are tried a dozen times)

    def conns(part):
        if part not in conns_of:
            conns_of[part] = s.connectors(part + ".dat")
        return conns_of[part]

    def stack(c, turns):
        plan_, lv_, notes_, clash_ = [], level, [], set()
        for k, (part, t, col) in enumerate(seq):
            m = _on_stud(s, part, turns[k], c, lv_, conns=conns(part))
            plan_.append((part, col, m))
            # (its leaves are not to be in what stands round it: a wall, a lamp, the next tree)
            fc = filled_cells(s.lib.flat(part + ".dat"), m, name=part + ".dat", studs_up=None)
            for L, cs in fc.items():
                if L >= int(np.floor(level)):
                    hit = g.filled_in(L, cs)
                    if L == int(np.floor(level)):
                        hit -= {c}
                    clash_ |= {(L,) + q for q in hit}
            h = _stack_height(s, part, conns=conns(part))
            if h is None:
                if k != len(seq) - 1:
                    notes_.append(f"{part} has no stud on top: the tree ends there")
                lv_ = None
                break
            lv_ += h
        return plan_, lv_, notes_, clash_, past_of(plan_)

    def at(c):
        got_ = stack(c, [t for _p, t, _c in seq])
        tries = 0
        while (got_[3] or got_[4] > 0) and tries < 12:
            # other turns of the leaves, until the crown is in nothing and over the base
            tries += 1
            r_ = random.Random(seed * 1000 + tries)
            alt = [t if (p_ in ("3062b",) or t == 0 and k_ == 0 and kind in ("pine", "cone")) else (t + r_.choice(range(0, 360, 15))) % 360
                   for k_, (p_, t, _c) in enumerate(seq)]
            got = stack(c, alt)
            if (len(got[3]), got[4]) < (len(got_[3]), got_[4]):
                got_ = got
        return got_

    def owners_of(clash_):
        owners = set()
        for (L, i, k) in sorted(clash_)[:40]:
            for kk, f, lo, hi in g._boxes:
                if lo[0] - 0.5 <= 20 * i + 10 <= hi[0] + 0.5 and lo[2] - 0.5 <= 20 * k + 10 <= hi[2] + 0.5 and \
                        lo[1] - 0.5 <= -8 * L - 4 <= hi[1] + 0.5:
                    owners.add(g.owners[kk].split(".")[0])
        return sorted(owners)

    first, c, over = None, None, None
    for q in cells:
        got = at(q)
        if first is None and q == c0:
            first = got
        if not got[3]:
            if got[4] <= 0:
                c = q
                plan, lv, notes, clash, past = got
                break
            # (its crown would reach past the base here: a cell further in, if one has room - three designers of
            # round 30 turned leaves back over the baseplate by hand. Else the one it reaches least past from.)
            if over is None or got[4] < over[1][4] - 5.0:
                over = (q, got)
    if c is None and over is not None:
        c, (plan, lv, notes, clash, past) = over
    if c is None and _ran:
        return dict(error=f"the {kind} tree ran into what stands round it once placed - at {', '.join(str(list(q)) for q in _ran)}"
                          f", and no other cell within {near} studs of {list(c0)} has room: another cell, a smaller kind, "
                          f"or room first", ran_into=[dict(cell=list(q), **v) for q, v in _ran.items()])
    if c is None and not c0_free and not cells:
        return dict(error=f"no free stud at cell {list(c0)} at level {level:g}, nor within {near} studs of it (plan("
                          f"{int(level)}) shows the free studs)", taken_by=covering(c0))
    if c is None:
        clash0 = (first or at(c0))[3]
        tail = f" - nor on any free stud within {near} studs of it" if near else ""
        return dict(error=f"the {kind} tree at cell {list(c0)} would be in what stands round it - its leaves reach "
                          f"over {len({(i, k) for _L, i, k in clash0})} cells that are taken (whatever way they are "
                          f"turned){tail}: another cell, a smaller kind, or room first",
                    in_the_way=owners_of(clash0)[:12])
    made = [f"{p} in {_colour_name(s, col)}" for p, col, _m in plan if not _made(M, s, p, col)]
    out = dict(kind=kind, cell=list(c), level=level, parts=len(plan), by_part=_part_counts(s, plan))
    if c != c0:
        out["moved_from"] = list(c0)
        out["moved_by_studs"] = round(math.hypot(c[0] - c0[0], c[1] - c0[1]), 2)
        f0 = None if c0 in (_ran or {}) else first or at(c0)
        out["why_moved"] = (f"no free stud at the cell asked for (on it: {', '.join(covering(c0))})" if not c0_free else
                            f"at the cell asked for it ran into {', '.join(_ran[c0]['parts'])} once placed (their shapes "
                            f"{_ran[c0]['depth']:g} LDU into each other where the cells they fill did not show it): "
                            "taken out again" if f0 is None else
                            f"at the cell asked for its leaves would reach {f0[4] / 20.0:.1f} studs past the base; "
                            "near=0 keeps it there (turned as far in as it goes)" if not f0[3] else
                            "its crown had no room at the cell asked for (in the way: "
                            + ", ".join(owners_of(f0[3])[:6]) + "); near=0 keeps it there or nowhere")
    if lv is not None:
        out["top_level"] = lv
    if made:
        out["colours_never_made"] = sorted(set(made))
    if notes:
        out["notes"] = notes
    # (the room it takes, crown and all, and how far it reaches past its stud's cell: a seaside inn's designer
    # wanted it before planting - two crowns reached over a row kept bare, round 34)
    tk_ = s.space_of([(p + ".dat", m) for p, _col, m in plan], own=[list(c), list(c)])
    if tk_:
        out["takes"] = tk_
    if dry_run:
        out["dry_run"] = "nothing was placed"
        return out
    # (its shapes run into what stands round it where the cells they fill did not show it - a pine's crown 0.9 LDU
    # into a site tree's leaves turned 30 degrees, twice in the campus's merge, which undid them by hand: round 35):
    # taken out again in the same change, and the next cell with room tried - three in all
    with s.one_step():
        ids = _lay(s, plan, model, step)
        out = _report(s, out, ids, model)
        mine_ = set(ids)
        hit_ = [x for x in out.get("collisions") or []
                if (str(x["a"]).split(".")[0] in mine_) != (str(x["b"]).split(".")[0] in mine_)]
        if not hit_:
            if _ran:
                out["ran_into"] = [dict(cell=list(q), **v) for q, v in _ran.items()]
            return out
        met = sorted({str(x["b"] if str(x["a"]).split(".")[0] in mine_ else x["a"]) for x in hit_})
        ran = dict(_ran or {})
        ran[c] = dict(parts=met[:6], depth=round(max(float(x.get("depth") or 0.0) for x in hit_), 1))
        for i_ in ids:
            s.remove(i_, model or None)
        if not near or len(ran) >= 3:
            return dict(error=f"the {kind} tree ran into what stands round it once placed - at "
                              f"{', '.join(str(list(q)) for q in ran)}: taken out again"
                              + ("; near=0 keeps it there or nowhere" if not near else "")
                              + " (another cell, a smaller kind, or room first)",
                        ran_into=[dict(cell=list(q), **v) for q, v in ran.items()])
        return tree(M, s, _ran=ran, **asked_)


# ------------------------------------------------------------------ terrain
def terrain(M, s, heights, cell=None, level=None, color="Dark_Tan", top_color="Green", top="plates", slopes=True,
            slope_color="", model=None, step=0, dry_run=False, edges="keep") -> dict:
    if not heights or not all(isinstance(r, (list, tuple)) for r in heights):
        return dict(error="heights: rows of plates (one row a k, one number an i), e.g. [[0, 3, 3], [3, 6, 3]]")
    if edges not in ("keep", "slope"):
        return dict(error='edges is "keep" (no slope along the map\'s outer edge) or "slope" (outside the map is '
                          'taken as height 0: the ground falls away there)')
    ci, ck = (int(cell[0]), int(cell[1])) if cell else (0, 0)
    H = {}
    in_map = set()
    for r, row in enumerate(heights):
        for q, v in enumerate(row):
            in_map.add((ci + q, ck + r))
            try:
                v = int(round(float(v or 0)))
            except Exception:
                return dict(error=f"heights[{r}][{q}] is not a number")
            if v > 0:
                H[(ci + q, ck + r)] = v
    if not H:
        return dict(error="every height is 0: nothing to raise")
    if top not in ("plates", "tiles"):
        return dict(error='top is "plates" (studs to build on) or "tiles" (smooth)')
    g = Ground(s, model)
    if level is None:
        level = g.best_level(H)
        if level is None:
            return dict(error="no free studs under these cells to build on: give level=")
    L0 = int(level)
    on_studs = g.free(L0, H)
    body, topc = s._color(color), s._color(top_color or color)
    scol = s._color(slope_color) if slope_color else topc
    P = Poses(M, s, model)
    h = lambda c: H.get(c, 0)
    # slopes where the ground drops: a 45-degree slope over the edge cell and the one behind it (a drop of a
    # brick or more), a 1 x 1 cheese slope over the edge cell (a drop of two plates)
    slope_at: set = set()
    plan_slopes = []
    if slopes:
        s45 = "3040b" if _made(M, s, "3040b", scol) else None
        s31 = "54200" if _made(M, s, "54200", scol) else None
        for c in sorted(H, key=lambda c: (-H[c], c[1], c[0])):
            Hc = H[c]
            # (beside the map: no drop unless edges="slope" - the map's edge is most often the base's edge, a
            # border or a wall, and a slope there left a trench along it)
            lows = [(name, d, Hc - h((c[0] + d[0], c[1] + d[1]))) for name, d in DIRS.items()
                    if edges == "slope" or (c[0] + d[0], c[1] + d[1]) in in_map]
            lows = [x for x in lows if x[2] >= 2]
            if len(lows) != 1:
                continue
            name, d, drop = lows[0]
            back = (c[0] - d[0], c[1] - d[1])
            if s45 and drop >= 3 and Hc >= 3 and h(back) == Hc and \
                    not any((x, L) in slope_at for x in (c, back) for L in range(Hc - 3, Hc)):
                part = s45
                t = next((t_ for t_ in (0, 90, 180, 270)
                          if (P.base(part, t_).get("faces") or {}).get("slope_looks_toward") == name), None)
                if t is None:
                    continue
                corner = (min(c[0], back[0]), min(c[1], back[1]))
                plan_slopes.append((part, scol, P.matrix(part, t, corner[0], corner[1], L0 + Hc - 3)))
                for x in (c, back):
                    for L in range(Hc - 3, Hc):
                        slope_at.add((x, L))
            elif s31 and Hc >= 2 and h(back) >= Hc and not any((c, L) in slope_at for L in (Hc - 2, Hc - 1)):
                part = s31
                t = next((t_ for t_ in (0, 90, 180, 270)
                          if (P.base(part, t_).get("faces") or {}).get("slope_looks_toward") == name), None)
                if t is None:
                    continue
                plan_slopes.append((part, scol, P.matrix(part, t, c[0], c[1], L0 + Hc - 2)))
                slope_at.add((c, Hc - 2))
                slope_at.add((c, Hc - 1))
    def wanted(c, L):
        return L < h(c) and (c, L) not in slope_at

    occ: set = set()
    plan = []
    Hmax = max(H.values())
    tile_top = top == "tiles"
    bricks_b = {k: v for k, v in BRICKS.items() if _made(M, s, v, body)}
    plates_b = {k: v for k, v in PLATES.items() if _made(M, s, v, body)}
    plates_t = {k: v for k, v in (TILES if tile_top else PLATES).items() if _made(M, s, v, topc)}
    for need_ in (plates_b, plates_t):
        if (1, 1) not in need_:
            return dict(error=f"no 1 x 1 {'tile' if need_ is plates_t and tile_top else 'plate'} is made in "
                              f"{_colour_name(s, topc if need_ is plates_t else body)}: another colour")

    def place_rects(cells_, table, L, along_i, height):
        for (i, k, a, b) in _cover(cells_, list(table), along_i):
            part = table[(min(a, b), max(a, b))]
            t = P.turn_for(part, a, b)
            if t is None:
                for x in range(a):
                    for z in range(b):
                        place_rects({(i + x, k + z)}, {(1, 1): table[(1, 1)]}, L, along_i, height)
                continue
            col = topc if table is plates_t else body
            plan.append((part, col, P.matrix(part, t, i, k, L0 + L)))
            for x in range(a):
                for z in range(b):
                    for d in range(height):
                        occ.add(((i + x, k + z), L + d))
    for L in range(Hmax):
        need = {c for c in H if wanted(c, L) and (c, L) not in occ}
        if not need:
            continue
        tops = {c for c in need if L == h(c) - 1}
        rest = need - tops
        brick = {c for c in rest if bricks_b and all(wanted(c, L + d) and (c, L + d) not in occ and L + d < h(c) - 1
                                                      for d in (0, 1, 2))}
        if brick:
            place_rects(brick, bricks_b, L, (L // 3) % 2 == 0, 3)
        place_rects(rest - brick, plates_b, L, L % 2 == 0, 1)
        if tops:
            place_rects(tops, plates_t, L, L % 2 == 1, 1)
    plan += plan_slopes
    out = dict(cells=len(H), level=L0, highest=L0 + Hmax, parts=len(plan), by_part=_part_counts(s, plan),
               slopes=len(plan_slopes))
    off = sorted(set(H) - on_studs)
    if off:
        out["not_on_free_studs"] = dict(n=len(off), cells=[list(c) for c in off[:20]],
                                        what=f"cells of the ground with no free stud at level {L0} under them: "
                                             f"the parts there hold on only by their neighbours")
    out["tops"] = "the top of the ground at cell c is level + heights there (where a slope is, no stud)"
    if dry_run:
        out["dry_run"] = "nothing was laid"
        return out
    ids = _lay(s, plan, model, step)
    return _report(s, out, ids, model)


# ------------------------------------------------------------------ stairs
# (a floor's plates and tiles - "Plate 16 x 16 with Underside Ribs", slab()'s largest, was left in the stairs' way
# and run into: round 32's street block and museum)
_FLOOR_TITLE = re.compile(r"^(plate|tile)\s+\d+\s*x\s*\d+(\s+with\s+(groove|underside ribs|bottom tubes|underside "
                          r"details))?$", re.I)


def _frame_in_main(s, model, path: bool = False):
    """The 4x4 taking `model`'s own coordinates to the main model's, when it stands there once (the main model
    itself: the identity); None when it stands nowhere or more than once. path=True: (4x4, the id path of its
    placing in the main model - "p45", "p45.p12" - or "" for the main model itself)."""
    mname = s._model_name(model) if model else s.main
    if mname == s.main:
        return (np.eye(4), "") if path else np.eye(4)
    found = []

    def walk(m, F, depth, ids):
        if depth > 8 or len(found) > 1:
            return
        for r in s.models[m].refs:
            sub = s._model_name(r.name) if isinstance(r.name, str) else None
            if sub in s.models:
                G = F @ np.asarray(r.m, float)
                if sub == mname:
                    found.append((G, ".".join(ids + [r.id])))
                else:
                    walk(sub, G, depth + 1, ids + [r.id])
    walk(s.main, np.eye(4), 0, [])
    got = found[0] if len(found) == 1 else (None, None)
    return got if path else got[0]


def stairs(M, s, cell, toward, to_level, level=None, width=2, color="Reddish_Brown", treads="tiles", tread_color="",
           rise=0, tread=1, headroom=14, opening=True, model=None, step=0, dry_run=False) -> dict:
    if toward not in DIRS:
        return dict(error='toward: the way the stairs climb - "+x", "-x", "+z" or "-z"')
    if not cell or len(cell) != 2:
        return dict(error="cell=[i, k]: the first step's cell (of the cells it takes across, the one with the "
                          "lowest i or k)")
    try:
        W, T, HR = int(width), int(tread), int(headroom)
        F1 = float(to_level)
        rt = int(rise) if rise else 3
    except (TypeError, ValueError):
        return dict(error="width (studs), tread (studs), headroom (plates), rise (plates) and to_level are numbers")
    if abs(F1 - round(F1)) > 1e-6:
        return dict(error="to_level: a whole number of plates (the top of the floor the stairs go up to)")
    F1 = int(round(F1))
    if not 1 <= W <= 10:
        return dict(error="width: 1 to 10 studs")
    if T not in (1, 2):
        return dict(error="tread: 1 or 2 studs deep")
    if treads not in ("tiles", "studs"):
        return dict(error='treads: "tiles" (smooth, as stairs in the sets are) or "studs"')
    if not 2 <= rt <= 6:
        return dict(error="rise: 2 to 6 plates a step (3, a brick, is the sets' usual)")
    ci, ck = int(cell[0]), int(cell[1])
    di, dk = DIRS[toward]
    along_i = di != 0
    mname = s._model_name(model) if model else s.main

    def at(r, c):                       # row r up the stairs, column c across them
        return (ci + di * r, ck + c) if along_i else (ci + c, ck + dk * r)
    depth = T + 1                       # (each step lies on the one below by one row of studs)
    g = Ground(s, model)
    foot = [at(r, c) for r in range(depth) for c in range(W)]
    if level is None:
        # the floor at their foot is under the one they go up to: a fire station's builder whose upper floor was
        # laid already got "from level 33 to 33 is 0 plates" - the free studs of that floor over the foot counted
        # (round 37's City trial)
        level = g.best_level(foot, below=F1 - 1)
        if level is None:
            level = g.best_level(foot)          # (a floor a plate under to_level, or at it: a step - said below)
        if level is None:
            return dict(error=f"no free studs under the first step's cells {[list(foot[0]), list(foot[-1])]} to "
                              f"stand it on: give level= (the floor's top)")
    if abs(float(level) - round(float(level))) > 1e-6:
        return dict(error="level: a whole number of plates")
    F0 = int(round(float(level)))
    R = F1 - F0
    if R < 2:
        return dict(error=f"from level {F0} to {F1} is {R} plate{'s' if R != 1 else ''}: a step, not stairs "
                          f"(to_level is the top of the floor they go up to)")
    n = max(1, int(round(R / rt)))
    tiles = treads == "tiles"
    while n > 1 and (R + n - 1) // n > 6:
        n += 1
    base, extra = divmod(R, n)
    rises = [base + 1] * extra + [base] * (n - extra)           # (the taller ones at the foot)
    if tiles and rises[0] < 2:
        return dict(error="with tiles on the treads a step rises 2 plates at least: rise=2 or more, or "
                          "treads=\"studs\"")
    col = s._color(color)
    tcol = s._color(tread_color) if tread_color else col
    bricks_c = {k: v for k, v in BRICKS.items() if _made(M, s, v, col)}
    plates_c = {k: v for k, v in PLATES.items() if _made(M, s, v, col)}
    tiles_c = {k: v for k, v in TILES.items() if _made(M, s, v, tcol)}

    def widths(table):
        return sorted({(b if a == depth else a) for (a, b) in table if depth in (a, b)})
    pw, bw = widths(plates_c), widths(bricks_c)
    if 1 not in pw:
        return dict(error=f"no 1 x {depth} plate is made in {_colour_name(s, col)}: another colour")
    if tiles and (1, 1) not in tiles_c:
        return dict(error=f"no 1 x 1 tile is made in {_colour_name(s, tcol)}: another tread_color, or "
                          f"treads=\"studs\"")
    P = Poses(M, s, model)
    plan = []

    def lay(table, rows, cols, lv):
        cs = [at(r, c) for r in rows for c in cols]
        i0, k0 = min(x for x, _ in cs), min(z for _, z in cs)
        a, b = (len(rows), len(cols)) if along_i else (len(cols), len(rows))
        part = table[(min(a, b), max(a, b))]
        t = P.turn_for(part, a, b)
        if t is None:
            raise ValueError(f"{part} has no turn that takes {a} x {b} cells")
        plan.append((part, tcol if table is tiles_c else col, P.matrix(part, t, i0, k0, lv)))

    vols = {}                           # row -> [(lowest level, level above the highest)] the stairs need free
    b_ = F0
    treads_at = []
    for j in range(n):
        h = rises[j] - (1 if (tiles and j == 0) else 0)
        rows = list(range(j * T, j * T + depth))
        lv = b_
        nb = h // 3 if bw and all(w_ in bw for w_ in _split_run(W, bw)) else 0
        c0 = 0
        for _ in range(nb):
            c0 = 0
            for w_ in _split_run(W, bw):
                lay(bricks_c, rows, list(range(c0, c0 + w_)), lv)
                c0 += w_
            lv += 3
        for _ in range(h - 3 * nb):
            c0 = 0
            for w_ in _split_run(W, pw):
                lay(plates_c, rows, list(range(c0, c0 + w_)), lv)
                c0 += w_
            lv += 1
        e_ = b_ + h
        top = rows if j == n - 1 else rows[:-1]
        if tiles:
            cells_ = {at(r, c) for r in top for c in range(W)}
            for (i, k, a, b) in _cover(cells_, list(tiles_c), not along_i):
                part = tiles_c[(min(a, b), max(a, b))]
                t = P.turn_for(part, a, b)
                if t is None:
                    for x in range(a):
                        for z in range(b):
                            plan.append((tiles_c[(1, 1)], tcol, P.matrix(tiles_c[(1, 1)], 0, i + x, k + z, e_)))
                    continue
                plan.append((part, tcol, P.matrix(part, t, i, k, e_)))
        t_ = e_ + (1 if tiles else 0)
        treads_at.append(t_)
        for r in rows:
            vols.setdefault(r, []).append((b_, e_ + (1 if tiles and r in top else 0)))
        if j < n - 1:
            for r in top:
                vols[r].append((t_, t_ + HR))
        b_ = e_
    assert treads_at[-1] == F1, (treads_at, F1)
    run = n * T + 1
    foot_rows = [[list(at(0, 0)), list(at(0, W - 1))], [list(at(run - 1, 0)), list(at(run - 1, W - 1))]]
    cs_all = [at(r, c) for r in range(run) for c in range(W)]
    out = dict(steps=n, rises=rises, from_level=F0, to_level=F1, run_studs=run, width=W,
               cells=[[min(x for x, _ in cs_all), min(z for _, z in cs_all)],
                      [max(x for x, _ in cs_all), max(z for _, z in cs_all)]],
               first_and_last_rows=foot_rows, tread_levels=treads_at, parts=len(plan),
               by_part=_part_counts(s, plan))

    # what stands in the stairs' way or over the treads (a person needs `headroom` plates over each), in the
    # model they stand in and - when that model stands once in the main one - in every other part of it
    Mx, at_path = _frame_in_main(s, model, path=True)
    gw = Ground(s, None) if Mx is not None else g
    Mi = np.linalg.inv(Mx) if Mx is not None else np.eye(4)
    boxes = []                          # (row, lo, hi) in the stairs' model's coordinates
    for r, ivs in vols.items():
        cs = [at(r, c) for c in range(W)]
        x0, x1 = 20 * min(x for x, _ in cs) + 0.5, 20 * (max(x for x, _ in cs) + 1) - 0.5
        z0, z1 = 20 * min(z for _, z in cs) + 0.5, 20 * (max(z for _, z in cs) + 1) - 0.5
        for lo_l, hi_l in ivs:
            # (the studs of what a step stands on reach 4 LDU into its bottom: no collision)
            boxes.append((r, np.array([x0, -8.0 * hi_l + 0.5, z0]), np.array([x1, -8.0 * lo_l - 4.2, z1])))
    lo_all = np.min([b[1] for b in boxes], axis=0)
    hi_all = np.max([b[2] for b in boxes], axis=0)
    hits = {}                           # owner -> rows
    over_ = {}                          # owner -> its box, for all over the stairwell's plan
    for kk, f, lo, hi in gw._boxes:
        ins = gw.insts[kk]
        Tm = Mi @ np.asarray(ins.m, float)
        lo_f, hi_f = f.bbox()
        cs8 = np.array([[x, y, z] for x in (lo_f[0], hi_f[0]) for y in (lo_f[1], hi_f[1]) for z in (lo_f[2], hi_f[2])])
        w8 = cs8 @ Tm[:3, :3].T + Tm[:3, 3]
        blo, bhi = w8.min(0), w8.max(0)
        if not (bhi[0] < lo_all[0] or blo[0] > hi_all[0] or bhi[2] < lo_all[2] or blo[2] > hi_all[2]):
            over_[gw.owners[kk]] = (blo, bhi)
        if np.any(bhi < lo_all) or np.any(blo > hi_all):
            continue
        near_ = [b for b in boxes if not (np.any(bhi < b[1]) or np.any(blo > b[2]))]
        if not near_:
            continue
        pts = surface_points(f, ins.part)
        if not len(pts):
            continue
        Wp = pts @ Tm[:3, :3].T + Tm[:3, 3]
        rows_hit = set()
        for r, blo_, bhi_ in near_:
            if np.any(np.all((Wp >= blo_) & (Wp <= bhi_), axis=1)):
                rows_hit.add(r)
        if rows_hit:
            hits.setdefault(gw.owners[kk], set()).update(rows_hit)
    def row_for(owner, rows_hit):
        try:
            sub, ref, Fo = s.locate(owner, None) if Mx is not None else s.locate(owner, model)
        except Exception:
            sub, ref, Fo = None, None, None
        f_ = s.doc().scope.file(ref.name) if ref is not None else None
        for _ in range(4):          # ("~Moved to 3023b": the part it is now says what it is - a plate, cut too)
            if f_ is None or not f_.alias_of:
                break
            f_ = s.doc().scope.file(f_.alias_of) or f_
        title = " ".join((f_.title if f_ else "").lstrip("~=_ ").split())
        Rm = np.asarray(ref.m, float)[:3, :3] if ref is not None else None
        flat_ = ref is not None and _FLOOR_TITLE.match(title or "") and abs(abs(float(Rm[1, 1])) - 1) < 1e-3 \
            and owner.count(".") <= 1
        row = dict(id=owner, part=str(ref.name).removesuffix(".dat") if ref is not None else "?", what=title[:40],
                   rows=sorted(rows_hit))
        if flat_:
            row.update(model=sub, _ref=ref, _F=Fo)
        return row, flat_

    cut, in_way = [], []
    for owner, rows_hit in sorted(hits.items(), key=lambda kv: kv[0]):
        row, flat_ = row_for(owner, rows_hit)
        (cut if flat_ else in_way).append(row)
    # what lies on a floor part cut here, over the cells cut from under it, is cut there too, and so on up: a
    # tile a plate higher than the headroom over the stairwell's first row was left lying over the hole cut in
    # the plate under it (a fire station's floor, on every rebuild - round 34). Anything else standing there
    # is named in the way.
    def on_cells(b, x, z):
        return b[0][0] < 20 * x + 10 < b[1][0] and b[0][2] < 20 * z + 10 < b[1][2]
    by_id = {r["id"]: r for r in cut}
    seen_ = set(by_id) | {r["id"] for r in in_way}
    front = list(cut)
    while front:
        nxt = []
        for lw in front:
            bl = over_.get(lw["id"])
            if bl is None:
                continue
            for up, bu in over_.items():
                if up == lw["id"] or not (bl[0][1] - 0.6 <= bu[1][1] <= bl[0][1] + 4.6):
                    continue                # (its bottom is not on this part's top)
                rows_ = {r for r in lw["rows"]
                         if any(on_cells(bu, x, z) and on_cells(bl, x, z) for x, z in (at(r, c) for c in range(W)))}
                if not rows_:
                    continue
                if up in by_id:
                    more = rows_ - set(by_id[up]["rows"])
                    if more:
                        by_id[up]["rows"] = sorted(set(by_id[up]["rows"]) | more)
                        nxt.append(by_id[up])
                    continue
                if up in seen_:
                    continue
                seen_.add(up)
                row, flat_ = row_for(up, rows_)
                if flat_:
                    by_id[up] = row
                    cut.append(row)
                    nxt.append(row)
                else:
                    row["on_the_floor_cut_under_it"] = lw["id"]
                    in_way.append(row)
        front = nxt
    # the opening: each floor part's cells over the rows it is in the way of, cut out; the rest of it laid again
    relay = []
    if cut:
        for row in cut:
            ref, sub, Fo = row.pop("_ref"), row["model"], row.pop("_F")
            # (the frame of the part's own model, in the stairs' model's coordinates)
            Gi = np.linalg.inv(Mi @ Fo if Mx is not None else Fo)
            fl = s.doc().scope.flat(ref.name)
            lo_f, hi_f = fl.bbox()
            m_ = np.asarray(ref.m, float)
            cs8 = np.array([[x, y, z] for x in (lo_f[0], hi_f[0]) for y in (lo_f[1], hi_f[1]) for z in (lo_f[2], hi_f[2])])
            w8 = cs8 @ m_[:3, :3].T + m_[:3, 3]
            blo, bhi = w8.min(0), w8.max(0)
            mine = {(i, k) for i in range(int(np.floor(blo[0] / 20 + 0.02)), int(np.ceil(bhi[0] / 20 - 0.02)))
                    for k in range(int(np.floor(blo[2] / 20 + 0.02)), int(np.ceil(bhi[2] / 20 - 0.02)))}
            # (the cells of the rows it is in the way of, in its own model's coordinates)
            hole = set()
            for r in row["rows"]:
                for c in range(W):
                    x, z = at(r, c)
                    p = Gi @ np.array([20.0 * x + 10, 0.0, 20.0 * z + 10, 1.0])
                    hole.add((int(np.floor(p[0] / 20)), int(np.floor(p[2] / 20))))
            hole &= mine
            keep = mine - hole
            on_grid = all(abs(v / 20 - round(v / 20)) < 0.02 for v in (blo[0], bhi[0], blo[2], bhi[2]))
            tile_ = row["what"].lower().startswith("tile")
            table = {k: v for k, v in (TILES if tile_ else PLATES).items() if _made(M, s, v, ref.color)}
            if not on_grid or (keep and (1, 1) not in table):
                row["not_cut"] = ("off the stud grid" if not on_grid else
                                  f"no 1 x 1 {'tile' if tile_ else 'plate'} is made in its colour to lay the rest")
                continue
            lvl = int(round(-bhi[1] / 8.0))
            Ps = Poses(M, s, sub)
            n0 = len(relay)
            # (plates side by side do not hold each other: each piece laid again is to take in a cell where
            # something stands under the floor or on it - a wall, a beam - or it would come away)
            Fp = np.asarray(Fo, float)
            held = set()
            for (i, k) in keep:
                pw_ = Fp @ np.array([20.0 * i + 10, -8.0 * lvl, 20.0 * k + 10, 1.0])
                Lw = int(round(-pw_[1] / 8.0))
                cw = (int(np.floor(pw_[0] / 20)), int(np.floor(pw_[2] / 20)))
                if cw in gw.filled(Lw - 1) or cw in gw.filled(Lw + 1):
                    held.add((i, k))
            rects, loose_n = _cover_held(keep, list(table), held)
            if loose_n:
                row["laid_again_holding_nothing"] = loose_n
            for (i, k, a, b) in rects:
                part = table[(min(a, b), max(a, b))]
                t = Ps.turn_for(part, a, b)
                if t is None:
                    for x in range(a):
                        for z in range(b):
                            relay.append((sub, ref.step, table[(1, 1)], ref.color,
                                          Ps.matrix(table[(1, 1)], 0, i + x, k + z, lvl)))
                    continue
                relay.append((sub, ref.step, part, ref.color, Ps.matrix(part, t, i, k, lvl)))
            row["hole"] = [list(c) for c in sorted(hole)]
            row["laid_again"] = len(relay) - n0
    cut_ok = [r for r in cut if "not_cut" not in r]
    in_way += [dict(id=r["id"], part=r["part"], what=r["what"], rows=r["rows"], not_cut=r["not_cut"])
               for r in cut if "not_cut" in r]
    if cut_ok:
        out["opening" if opening else "floor_over_the_stairs"] = [
            dict(id=r["id"], part=r["part"], model=r["model"], hole=r["hole"], laid_again=r["laid_again"],
                 **({"laid_again_holding_nothing": r["laid_again_holding_nothing"]}
                    if r.get("laid_again_holding_nothing") else {}))
            for r in cut_ok]
        if not opening:
            out["floor_over_the_stairs_what"] = ("floor plates and tiles in the stairs' way or over the treads: "
                                                 "opening=True cuts them out and lays the rest again")
        else:
            # (the opening as one: a guest house's designer read it off a top-down picture to put a railing
            # round it, round 34)
            hole_ = sorted({tuple(c_) for r in cut_ok for c_ in r["hole"]})
            if hole_:
                i0_, i1_ = min(c_[0] for c_ in hole_), max(c_[0] for c_ in hole_)
                k0_, k1_ = min(c_[1] for c_ in hole_), max(c_[1] for c_ in hole_)
                whole_ = len(hole_) == (i1_ - i0_ + 1) * (k1_ - k0_ + 1)
                out["opening_cells"] = dict(
                    cells=[[i0_, k0_], [i1_, k1_]], n=len(hole_),
                    what=(f"the floor is open over cells [{i0_}, {k0_}] to [{i1_}, {k1_}]" +
                          ("" if whole_ else " (not all of them: `opening` lists each part's cells)") +
                          " - a railing goes round it on the cells next to it"))
    if in_way:
        out["in_the_way"] = in_way[:30]
        out["in_the_way_what"] = (f"parts in the stairs or less than {HR} plates over a tread (a person "
                                  f"going up), by the rows of the stairs counted from the foot - left as they are")
    if Mx is None and mname != s.main:
        out["checked_in"] = (f"{mname} only: it does not stand once in {s.main}, so the floors of the "
                             f"other submodels were not looked at")
    if dry_run:
        out["dry_run"] = "nothing was laid or cut"
        if cut_ok and opening:
            out["would_cut"] = [r["id"] for r in cut_ok]
        return out
    # each floor cut, by itself, before and after: a floor that lifts off is its own submodel, and the strips
    # left of a two-layer slab cut through can be held only by the walls of another (a fire station's upper
    # floor fell in three pieces by itself - lift_off() said so, stairs() did not: round 37's City trial)
    subs_cut = sorted({r.get("model") for r in cut_ok if r.get("model")}) if opening and cut_ok else []
    before_ = {}
    for sub_ in subs_cut:
        try:
            before_[sub_] = s.check(sub_)
        except Exception:
            pass
    with s.one_step():
        if opening and cut_ok:
            for r in sorted(cut_ok, key=lambda r: -len(r["id"])):
                s.remove(r["id"], None if Mx is not None else model)
            for sub, stp, part, c_, m_ in relay:
                s._add_raw(part + ".dat", c_, m_, sub, stp)
        ids = _lay(s, plan, model, step)
    if opening and cut_ok:
        out["cut"] = [r["id"] for r in cut_ok]
    fell_ = []
    for sub_, b_ in before_.items():
        try:
            a_ = s.check(sub_)
        except Exception:
            continue
        if a_["pieces"] > b_["pieces"]:
            fell_.append(dict(model=sub_, pieces_by_itself=a_["pieces"], were=b_["pieces"],
                              loose=[p_[:8] for p_ in a_.get("loose", [])[:6]]))
    if fell_:
        out["floor_falls_apart"] = fell_
        out["warning"] = (f"the opening leaves {fell_[0]['model']} in {fell_[0]['pieces_by_itself']} pieces by "
                          f"itself (it was {fell_[0]['were']}): strips of the floor cut through, held by nothing of "
                          f"their own - lift_off() finds them loose. undo(), lay that floor again with the opening "
                          f"left in it (slab(..., leave=[`opening_cells`' cells])), then stairs(..., opening=False)")
    out = _report(s, out, ids, model)
    if Mx is not None and mname != s.main:
        # (the stairs in a floor's submodel and the floor above in its own: what they run into there, and the
        # whole model's pieces - a check of the one submodel sees neither)
        chk = s.check(None, every=True)
        mine = {f"{at_path}.{i}" for i in ids}
        more = [dict(a=c["a"], b=c["b"], depth=c.get("depth")) for c in chk.get("collisions", [])
                if (c["a"] in mine) != (c["b"] in mine)]
        if more:
            out["collisions"] = (out.get("collisions") or []) + [c for c in more if c not in out.get("collisions", [])]
            out["collisions"] = out["collisions"][:20]
        pcs = chk.get("pieces")
        out["pieces_in_the_whole_model"] = len(pcs) if isinstance(pcs, list) else pcs
        if (out["pieces_in_the_whole_model"] or 0) > 1:
            out["loose_in_the_whole_model"] = [dict(n=len(p_), ids=list(p_[:12])) for p_ in (chk.get("loose") or [])[:6]]
    return out


# ------------------------------------------------------------------ slab
def _slab_pieces(layers_rects) -> int:
    """How many pieces plates in layers make: a plate holds the plates of the layers next to it that it overlaps."""
    parent = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    at = []
    for L, rects in enumerate(layers_rects):
        m = {}
        for n, (i, k, a, b) in enumerate(rects):
            parent[(L, n)] = (L, n)
            for x in range(a):
                for z in range(b):
                    m[(i + x, k + z)] = (L, n)
        at.append(m)
    for L in range(len(at) - 1):
        for c, p in at[L].items():
            q = at[L + 1].get(c)
            if q is not None:
                ra, rb = find(p), find(q)
                if ra != rb:
                    parent[ra] = rb
    return len({find(x) for x in parent})


_BAND_WIDTHS = (16, 8, 6, 4, 2, 1)


def _strip_lengths(tb, w: int) -> list[int]:
    """The lengths a plate of the table covers along a strip w studs wide (laid along it, or across it)."""
    out = set()
    for a, b in tb:
        if a == w:
            out.add(b)
        if b == w:
            out.add(a)
    return sorted(out)


def _band_widths(extent: int, W: int, widths, at_start: bool) -> list[int]:
    """Strips across `extent` rows: as many W wide as fit, the rest in narrower ones - at the start or the end."""
    n, r = divmod(extent, W)
    rest = []
    for w in sorted((w for w in widths if w < W), reverse=True):
        while r >= w:
            rest.append(w)
            r -= w
    return (rest + [W] * n) if at_start else ([W] * n + rest)


def _cover_run(u0: int, n: int, lens, w: int, bad: set, prev: set) -> list[tuple[int, int]]:
    """Plates along a run of n whole columns of a strip w wide, from u0: fewest plates, no seam where the strip
    layer across it has a seam of its own (bad), seams off those of the strip before (prev, a running bond).
    A column no plate of the strip's width fits is left (to narrower strips). [(start, length)]"""
    inf = float("inf")
    f = [0.0] + [inf] * n
    ch = [0] * (n + 1)
    for x in range(1, n + 1):
        f[x], ch[x] = f[x - 1] + 2.5, 0
        for ln in lens:
            if ln > x:
                break
            st = x - ln
            c = f[st] + 1.0 + (0.3 if ln * w <= 2 else 0.1 if ln * w <= 4 else 0.0)
            if st > 0:
                c += (1.5 if u0 + st in bad else 0.0) + (0.2 if u0 + st in prev else 0.0)
            if c < f[x] - 1e-9:
                f[x], ch[x] = c, ln
    out, x = [], n
    while x > 0:
        if ch[x] == 0:
            x -= 1
            continue
        out.append((u0 + x - ch[x], ch[x]))
        x -= ch[x]
    return out[::-1]


def _fill_strip(C: set, vb: int, w: int, widths, lens, bad: set, prev: set):
    """Plates for the cells C ((u, v), v in vb..vb+w-1) of one strip: w wide along the columns it has whole,
    the rest in narrower strips. Returns [(u, v, along u, along v)], the seams."""
    plates, seams = [], set()
    full = sorted({u for (u, v) in C if v == vb and all((u, vb + r) in C for r in range(w))})
    covered = set()
    runs, s0 = [], None
    for j, u in enumerate(full):
        if s0 is None:
            s0 = u
        if j + 1 == len(full) or full[j + 1] != u + 1:
            runs.append((s0, u - s0 + 1))
            s0 = None
    for u0, n in runs:
        for st, ln in _cover_run(u0, n, lens.get(w, []), w, bad, prev):
            plates.append((st, vb, ln, w))
            covered |= {(st + x, vb + r) for x in range(ln) for r in range(w)}
            if st > u0:
                seams.add(st)
    rest = C - covered
    if rest:
        smaller = [x for x in widths if x < w]
        v = vb
        for sw in _band_widths(w, smaller[0], smaller, False):
            part = {c for c in rest if v <= c[1] < v + sw}
            if part:
                p2, s2 = _fill_strip(part, v, sw, widths, lens, bad, prev)
                plates += p2
                seams |= s2
            v += sw
    return plates, seams


def _slab_layout(want: set, tabs, nl: int, W: int, flip: int, at_start: int) -> list[list]:
    """Layers of plates over the cells: each laid in strips (W studs wide where the area allows), the long plates
    of one layer across those of the next, and no seam of one over a strip's edge in the next - so the layers
    lock together the way a builder laps them. [[(i, k, along i, along k)] per layer]"""
    plans = []
    for L in range(nl):
        along_i = (L + flip) % 2 == 0
        vs = [c[1] if along_i else c[0] for c in want]
        widths = [w for w in _BAND_WIDTHS if _strip_lengths(tabs[L][1], w)]
        WW = max([w for w in widths if w <= W] or [1])
        bw = _band_widths(max(vs) - min(vs) + 1, WW, widths, bool((at_start + L // 2) % 2))
        starts, v = [], min(vs)
        for w in bw:
            starts.append(v)
            v += w
        plans.append((along_i, starts, bw, widths))
    lays = []
    for L in range(nl):
        along_i, starts, bw, widths = plans[L]
        bad = set()
        for L2 in (L - 1, L + 1):
            if 0 <= L2 < nl and plans[L2][0] != along_i:
                bad |= set(plans[L2][1][1:])
        lens = {w: _strip_lengths(tabs[L][1], w) for w in widths}
        cells = {(c[0], c[1]) if along_i else (c[1], c[0]) for c in want}
        out, prev = [], set()
        for vb, w in zip(starts, bw):
            C = {c for c in cells if vb <= c[1] < vb + w}
            if not C:
                prev = set()
                continue
            ps, prev = _fill_strip(C, vb, w, widths, lens, bad, prev)
            out += [(u, v, lu, lv) if along_i else (v, u, lv, lu) for (u, v, lu, lv) in ps]
        lays.append(out)
    return lays


def slab(M, s, cells, color="Light_Bluish_Grey", level=None, layers=2, top_color="", leave=None, seed=0,
         model=None, step=0, dry_run=False) -> dict:
    try:
        area = _area(cells)
    except Exception:
        return dict(error="cells=[[i0, k0], [i1, k1]]: the area (or a list of rectangles)")
    if not area:
        return dict(error="cells=[[i0, k0], [i1, k1]] is needed")
    try:
        nl = int(layers)
    except (TypeError, ValueError):
        return dict(error="layers: 1, 2 or 3 plates")
    if not 1 <= nl <= 3:
        return dict(error="layers: 1, 2 or 3 plates (2: the seams of one cross the other's, so it holds as one)")
    g = Ground(s, model)
    if level is None:
        level = g.best_level(area)
        if level is None:
            return dict(error="no free studs under these cells: give level= (the slab's underside) where it spans "
                              "over nothing")
    if abs(float(level) - round(float(level))) > 1e-6:
        return dict(error="level: a whole number of plates (the slab's underside)")
    L0 = int(round(float(level)))
    want = area - _area(leave)
    # (what stands in the area at the slab's height - a trunk, a post - is gone round)
    taken = set()
    for L in range(L0, L0 + nl):
        taken |= g.filled_in(L, want)
    want -= taken
    if not want:
        return dict(error="every cell of the area is taken at that height")
    col = s._color(color)
    tcol = s._color(top_color) if top_color else col
    tabs = []
    for L in range(nl):
        c_ = tcol if L == nl - 1 else col
        tb = {k: v for k, v in SLAB_PLATES.items() if _made(M, s, v, c_)}
        if (1, 1) not in tb:
            return dict(error=f"no 1 x 1 plate is made in {_colour_name(s, c_)}: another colour")
        tabs.append((c_, tb))
    P = Poses(M, s, model)

    def planned(want):
        tried, seen = [], set()
        for W in _BAND_WIDTHS[:-1]:
            for flip in (0, 1):
                for at_start in (0, 1):
                    lays = _slab_layout(want, tabs, nl, W, flip, at_start)
                    key = tuple(tuple(sorted(x)) for x in lays)
                    if key in seen:
                        continue
                    seen.add(key)
                    pcs = _slab_pieces(lays) if nl > 1 else 1
                    n = sum(len(x) for x in lays)
                    small = sum(1 for x in lays for (_, _, a, b) in x if a * b <= 2)
                    tried.append(((pcs, n, small, W, flip, at_start), lays))
        tried.sort(key=lambda x: x[0])
        good = [x for x in tried if x[0][0] == tried[0][0][0]]
        (pcs, n_parts, *_), lays = good[int(seed or 0) % len(good)]
        plan, cells_of = [], []
        for L, rects in enumerate(lays):
            c_, tb = tabs[L]
            for (i, k, a, b) in rects:
                part = tb[(min(a, b), max(a, b))]
                t = P.turn_for(part, a, b)
                if t is None:
                    for x in range(a):
                        for z in range(b):
                            plan.append((tb[(1, 1)], c_, P.matrix(tb[(1, 1)], 0, i + x, k + z, L0 + L)))
                            cells_of.append({(i + x, k + z)})
                    continue
                plan.append((part, c_, P.matrix(part, t, i, k, L0 + L)))
                cells_of.append({(i + x, k + z) for x in range(a) for z in range(b)})
        return plan, cells_of, pcs
    plan, cells_of, pcs = planned(want)
    rests = g.free(L0, want)
    out = dict(cells=len(want), level=L0, layers=nl, top_level=L0 + nl, parts=len(plan), by_part=_part_counts(s, plan),
               rests_on_studs=len(rests))
    if nl > 1:
        out["holds_together"] = pcs == 1
    elif len(plan) > 1:
        # one layer of plates side by side holds together only where something lies across their seams - a
        # bakery's floor, tiled less, left three plates loose by the stairwell, and the reply had said nothing
        # (round 37)
        out["holds_together"] = False
        out["one_layer"] = (f"{len(plan)} plates side by side, not joined to one another: each holds by what it "
                            f"stands on or by what lies across its seams (walls, tiles, a plate) - check() names "
                            f"any left loose; layers=2 ties them")
    if nl > 1 and pcs > 1:
        out["pieces_of_its_own"] = pcs
        out["pieces_what"] = ("its plates make more than one piece - the area narrows to a stud's width somewhere, "
                              "or a layer more would tie it: layers=3")
    if not rests:
        out["rests_on_nothing"] = ("no free stud at level %d under it: it is held only by what is put on it or round "
                                   "it" % L0)
    if taken:
        out["gone_round"] = dict(n=len(taken), cells=[list(c) for c in sorted(taken)[:20]],
                                 what="cells where something stands at the slab's height: left open round it")
    if dry_run:
        out["dry_run"] = "nothing was laid"
        return out
    ids = _lay(s, plan, model, step)
    # what runs into a part that was there - a worm hung 1.5 LDU over the studs, its gear chamber open under it
    # (the fair's #9: only check() caught it) - is gone round: those cells left open, the rest laid again
    went_round = set()

    def footprint(o):
        # the cells under a part that was there (by its box), None for one inside a placed submodel
        if "." in o:
            return None
        try:
            r_ = s.find(o, model or None, hint=False)
            lo, hi = s.doc().scope.flat(r_.name).bbox()
            cs = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            cs = cs @ np.asarray(r_.m, float)[:3, :3].T + np.asarray(r_.m, float)[:3, 3]
            x0, x1 = cs[:, 0].min() + 0.5, cs[:, 0].max() - 0.5
            z0, z1 = cs[:, 2].min() + 0.5, cs[:, 2].max() - 0.5
            return {(i, k) for i in range(int(np.floor(x0 / 20)), int(np.floor(x1 / 20)) + 1)
                    for k in range(int(np.floor(z0 / 20)), int(np.floor(z1 / 20)) + 1)}
        except Exception:
            return None
    for _ in range(3):
        mine = set(ids)
        bad = set()
        for c in s.check(model or None, every=True).get("collisions", []):
            a_, b_ = c["a"].split(".")[0], c["b"].split(".")[0]
            if (a_ in mine) == (b_ in mine):
                continue
            x, o = (a_, c["b"]) if a_ in mine else (b_, c["a"])
            cx = cells_of[ids.index(x)]
            got = cx & (footprint(o) or set())
            if not got and c.get("at"):
                got = cx & {(int(np.floor(c["at"][0] / 20)), int(np.floor(c["at"][2] / 20)))}
            bad |= got or cx
        if not bad:
            break
        for x in ids:
            s.remove(x, model or None)
        want -= bad
        went_round |= bad
        if not want:
            return dict(error="every cell of the area runs into something at that height", cells=len(went_round))
        plan, cells_of, pcs = planned(want)
        ids = [s._add_raw(_present_number(s, part) + ".dat", col_, m_, model or None, step or None)
               for part, col_, m_ in plan]
    if went_round:
        out.update(cells=len(want), parts=len(plan), by_part=_part_counts(s, plan),
                   rests_on_studs=len(g.free(L0, want)))
        out["gone_round_what_it_ran_into"] = dict(
            n=len(went_round), cells=[list(c) for c in sorted(went_round)[:20]],
            what="cells where a plate of the slab ran into a part there (one hung low over the studs): left open")
        if nl > 1:
            out["holds_together"] = pcs == 1
    return _report(s, out, ids, model)


# ------------------------------------------------------------------ chassis
# A car's running gear as the sets lay it (corpus/omr: data/wheel_arches.json): the wheel holders under a spine of
# 2-wide plates, the mudguards standing on it over them as high as the sets put them, the rims and tyres on the
# holders' pins, plates between the mudguards and a deck over it all. A street block's car went out with open
# wheels - its 3788 one plate too low, the tyres 2 LDU into the arches - and a station's taxi took a dozen tries
# (round 32).
CAR_KITS = {
    # holder: its plate's top under the part's origin (LDU); guard: the mudguard; the rims and tyres, and how high
    # the mudguard stands over the holder, from the official sets
    "classic": dict(holder="4600", holder_top=0.0, guard="3788"),
    "modern": dict(holder="6157", holder_top=8.0, guard="3788"),
    # (round 35: a bus or a truck 6 studs wide - two 4488s back to back at each axle, each with one pin, the 50745
    # over each wheel hanging from what is laid on its studs: 7641's bus, 3221's truck; the tyre the 2010s ones have)
    "wide": dict(holder="4488", holder_top=0.0, guard="50745", tyre="87697", width=6),
}
GUARDS = {"3788": dict(middle_bottom=16.0),     # (its middle's underside under its origin: it stands on the spine)
          "50745": dict(top=0.0)}               # (its top face at its origin: what is laid on its studs holds it)


def _kit_table():
    import json as _json
    from pathlib import Path as _P
    try:
        return _json.loads((_P(__file__).parent / "data" / "wheel_arches.json").read_text())
    except Exception:
        return {}


def _wheel_colours(M, s, color, guard_color, deck_color, rim_color, tyre_color, holder, guard, rim, tyre):
    """(body, mudguard, deck, rim, tyre, holder colours, notes): the rim in the colour it was made in most unless
    asked, the holder in the body's colour if it was made so, else black or grey; a note for each colour never
    made."""
    col = s._color(color)
    gcol = s._color(guard_color or color)
    dcol = s._color(deck_color or color)
    if rim_color:
        rcol = s._color(rim_color)
    else:
        made_ = _cat(M, s).colours_of(rim) or {}
        pref = [s._color(c_) for c_ in ("Light_Bluish_Grey", "White", "Flat_Silver", "Black")]
        rcol = next((c_ for c_ in pref if made_.get(c_)), None)
        if rcol is None:
            rcol = max(made_, key=lambda c_: made_[c_]) if made_ else pref[0]
    tcol = s._color(tyre_color or "Black")
    hcol = col if _made(M, s, holder, col) else next(
        (c for c in (s._color("Black"), s._color("Dark_Bluish_Grey"), s._color("Light_Bluish_Grey"))
         if _made(M, s, holder, c)), col)
    notes = []
    for p_, c_, what in ((guard, gcol, "guard_color"), (rim, rcol, "rim_color"), (tyre, tcol, "tyre_color")):
        if not _made(M, s, p_, c_):
            notes.append(f"{p_} was never made in {_colour_name(s, c_)} ({what}): colours('{p_}') says which")
    return col, gcol, dcol, rcol, tcol, hcol, notes


def _chassis_wide(M, s, cells, level, color, guard_color, axles, rim_color, tyre_color, deck, deck_color, model,
                  step, dry_run) -> dict:
    """chassis(kit="wide"): a bus's or a truck's running gear 6 studs wide, as the official 6-wide ones are laid
    (7641's bus, 3221's truck): at each axle two 4488 holders back to back under the middle four studs, each its
    one pin out; the rims and tyres the sets put on them; a 50745 mudguard over each wheel, its top as high over
    the holders' as the sets put it (four plates: data/wheel_arches.json), held by what is laid on its studs; a
    spine of 2-wide plates up the middle, tied 4 wide over each axle on its first level; plates between the
    mudguards on the level of their tops; a 6-wide deck over it all."""
    K = CAR_KITS["wide"]
    try:
        (a0, b0), (a1, b1) = [[int(v) for v in c] for c in cells]
    except Exception:
        return dict(error="cells=[[i0, k0], [i1, k1]]: the vehicle's footprint, 6 studs wide and 8 or more long")
    i0, i1, k0, k1 = min(a0, a1), max(a0, a1), min(b0, b1), max(b0, b1)
    ni, nk = i1 - i0 + 1, k1 - k0 + 1
    if ni == 6 and nk >= 8:
        W, along = np.array([1.0, 0.0, 0.0]), "z"
    elif nk == 6 and ni >= 8:
        W, along = np.array([0.0, 0.0, 1.0]), "x"
    else:
        return dict(error=f"the footprint is {ni} x {nk}: kit=\"wide\" is 6 studs wide and 8 or more long (a bus, "
                          f"a truck); a car 4 wide: kit=\"classic\" or \"modern\"")
    n = nk if along == "z" else ni
    T = _kit_table()
    holder, guard = K["holder"], K["guard"]
    hk = [x for x in (((T.get("wheels") or {}).get(holder) or {}).get("kits") or []) if x.get("tyre") == K["tyre"]]
    if not hk:
        return dict(error=f"no {K['tyre']} tyres known on the holder {holder} (data/wheel_arches.json)")
    w_ = hk[0]
    rim, tyre = w_["rim"], w_["tyre"]
    below = ((T.get("arches") or {}).get(guard) or {}).get(holder, {}).get("below_top") or {}
    if not below:
        return dict(error=f"no height known for the mudguard {guard} over {holder}")
    below_top = float(max(below.items(), key=lambda kv: kv[1])[0])
    col, gcol, dcol, rcol, tcol, hcol, notes = _wheel_colours(M, s, color, guard_color, deck_color, rim_color,
                                                              tyre_color, holder, guard, rim, tyre)
    # the axles: each holder pair takes two rows, its mudguard the row before them and the row after, so the
    # first axle is a row in or more, the last three from the end, and two of them four rows apart or more
    if axles:
        rows = sorted(int(a) for a in axles)
    else:
        rows = [2, n - 4] if n >= 12 else [1, n - 3]
    if not rows or rows[0] < 1 or rows[-1] > n - 3 or any(b - a < 4 for a, b in zip(rows, rows[1:])):
        return dict(error=f"axles={rows}: each axle takes two rows of the {n} along the vehicle and its mudguards the "
                          f"rows on either side - from 1 to {n - 3}, and 4 rows apart or more")
    h = int(level)
    yo_h = -8.0 * (h + 1) - K["holder_top"]                 # (the holders' origin: their top)
    yo_g = yo_h - below_top                                  # (the mudguards': their top, as high as the sets put it)
    Lt = -(yo_g - GUARDS[guard]["top"]) / 8.0 - 1.0          # (the level whose top the mudguards' tops are level with)
    if abs(Lt - round(Lt)) > 1e-6 or round(Lt) < h + 2:
        return dict(error=f"the mudguard {guard} would not have its top on a level's over {holder}")
    Lt = int(round(Lt))

    def cell_of(u, w):
        """(i, k) of the cell u rows along the vehicle and w columns across it."""
        return (i0 + w, k0 + u) if along == "z" else (i0 + u, k0 + w)

    def centre(u):
        """An axle's middle in x and z: across, between columns 2 and 3; along, between rows u and u + 1."""
        a, b = cell_of(u + 1, 3)
        return np.array([20.0 * a, 0.0, 20.0 * b])

    def pose(R, p):
        m_ = np.eye(4)
        m_[:3, :3] = R
        m_[:3, 3] = p
        return m_

    def facing(f):
        ez = f * 1.0
        ey = np.array([0.0, 1.0, 0.0])
        return np.column_stack([np.cross(ey, ez), ey, ez])

    def pin_out(side):
        """A 4488 turned so that its one pin (its own +x) points out on that side."""
        ex = side * W
        ey = np.array([0.0, 1.0, 0.0])
        return np.column_stack([ex, ey, np.cross(ex, ey)])
    plan, roles = [], []
    r_tyre = 25.0
    try:
        bb = s.lib.flat(tyre + ".dat").bbox()
        r_tyre = float(bb[1][1] - bb[0][1]) / 2.0
    except Exception:
        pass
    for u in rows:
        c = centre(u)
        for side in (1.0, -1.0):
            ho = c + side * 20.0 * W                          # (the holder's middle: two columns out)
            plan.append((holder, hcol, pose(pin_out(side), ho + np.array([0.0, yo_h, 0.0]))))
            roles.append("holders")
            plan.append((guard, gcol, pose(facing(-side * W), c + side * 40.0 * W + np.array([0.0, yo_g, 0.0]))))
            roles.append("mudguards")
            p_r = ho + np.array([0.0, yo_h + float(w_["pin_below_top"]), 0.0]) + side * float(w_["out"]) * W
            plan.append((rim, rcol, pose(facing(int(w_["rim_faces_out"]) * side * W), p_r)))
            roles.append("rims")
            plan.append((tyre, tcol, pose(facing(int(w_["tyre_faces_out"]) * side * W),
                                          p_r + side * float(w_.get("tyre_out", 0.0)) * W)))
            roles.append("tyres")
    P = Poses(M, s, model)

    def plates(cells_, lv, colr, sizes_=None):
        """Plates over the cells at a level, the largest made in the colour first, laid long along the vehicle."""
        sz = [ab for ab in (sizes_ or sorted(SLAB_PLATES)) if max(ab) <= n and min(ab) <= 6
              and _made(M, s, SLAB_PLATES[ab], colr)]
        out_ = []
        for (ci, ck, a, b) in _cover(set(cells_), sz + [(1, 1)], along == "x"):
            p_ = SLAB_PLATES.get((min(a, b), max(a, b)), "3024")
            t = P.turn_for(p_, a, b)
            if t is None:
                return None
            out_.append((p_, colr, P.matrix(p_, t, ci, ck, lv)))
        return out_
    axle_rows = {u + d for u in rows for d in (0, 1)}
    guard_rows = {u + d for u in rows for d in (-1, 0, 1, 2)}
    spine = [cell_of(u, w) for u in range(n) for w in (2, 3)]
    tie = [cell_of(u, w) for u in sorted(axle_rows) for w in (1, 4)]
    spine_levels = list(range(h + 1, Lt))
    for j, lv in enumerate(spine_levels):
        got = plates(spine + (tie if j == 0 else []), lv, col,
                     None if j == 0 else [(2, L) for L in (16, 14, 12, 10, 8, 6, 4, 3, 2)])
        if got is None:
            return dict(error=f"no plate of the spine in {_colour_name(s, col)}")
        plan += got
        roles += ["spine"] * len(got)
    between = [cell_of(u, w) for u in range(n) for w in range(6) if u not in guard_rows or w in (2, 3)]
    got = plates(between, Lt, col)
    if got is None:
        return dict(error=f"no plate between the mudguards in {_colour_name(s, col)}")
    plan += got
    roles += ["between"] * len(got)
    if deck:
        got = plates([cell_of(u, w) for u in range(n) for w in range(6)], Lt + 1, dcol)
        if got is None:
            return dict(error=f"no plate of the deck in {_colour_name(s, dcol)}")
        plan += got
        roles += ["deck"] * len(got)
    ground = yo_h + float(w_["pin_below_top"]) + r_tyre               # (the tyres' bottom: +y is down)
    top = Lt + 2 if deck else Lt + 1
    out = dict(kit="wide", holder=holder, rim=rim, tyre=tyre, mudguard=guard, along=along, axles=rows,
               wheelbase_studs=rows[-1] - rows[0],
               levels=dict(holders=h, spine=spine_levels, between_the_mudguards=Lt, mudguard_tops=Lt + 1,
                           deck=Lt + 1 if deck else None),
               top_level=top,
               mudguard_over_holder_ldu=below_top,
               as_the_sets=(f"{guard} {below_top:g} LDU over the top of {holder} as in {below.get(str(int(below_top)))} "
                            f"official uses; {rim} rims and {tyre} tyres on its pin as in {w_['n']}; two {holder} back "
                            f"to back at each axle, as 7641's bus and 3221's truck"),
               tyres_bottom_y=round(ground, 2),
               parts=len(plan), by_part=_part_counts(s, plan))
    lv_ = -ground / 8.0
    if abs(lv_ - round(lv_)) < 0.05:
        out["stands_on_level"] = int(round(lv_))
        out["stands"] = (f"its tyres reach level {int(round(lv_))}'s floor: built over a road whose top is that level, "
                         f"it stands on the road")
    else:
        out["stands"] = (f"its tyres' bottom is at y = {ground:g}, between levels: build the vehicle in a submodel "
                         f"(new_submodel) and place it with add_part('<the submodel>', at=[x, {-ground:g} - 8*R, z]) "
                         f"where the road's top is level R - its tyres then rest on the road (drive_out says whether "
                         f"it drives off)")
        out["submodel_at_y"] = f"{-ground:g} - 8*R"
    if not deck:
        notes.append(f"the mudguards hang from what is laid on their studs at level {Lt + 1}: lay the body's first "
                     f"plates over them")
    if notes:
        out["note"] = "; ".join(notes)
    if dry_run:
        return out
    ids = _lay(s, plan, model, step)
    by_role: dict = {}
    for i_, r_ in zip(ids, roles):
        by_role.setdefault(r_, []).append(i_)
    out["ids_by_role"] = by_role
    return _report(s, out, ids, model)


def chassis(M, s, cells, level=0, color="Black", guard_color="", kit="classic", axles=None, rim_color="",
            tyre_color="Black", deck=True, deck_color="", model=None, step=0, dry_run=False) -> dict:
    if kit not in CAR_KITS:
        return dict(error=f"kit is one of {sorted(CAR_KITS)}: classic (4600 wheel holders, 4624 rims, 3641 tyres - "
                          f"the 1990s town cars), modern (6157 holders, 51719 rims, 50951 tyres - the 2000s ones), "
                          f"wide (6 studs wide: two 4488 at each axle, 87697 tyres, 50745 mudguards - a bus, a truck)")
    if kit == "wide":
        return _chassis_wide(M, s, cells, level, color, guard_color, axles, rim_color, tyre_color, deck, deck_color,
                             model, step, dry_run)
    try:
        (a0, b0), (a1, b1) = [[int(v) for v in c] for c in cells]
    except Exception:
        return dict(error="cells=[[i0, k0], [i1, k1]]: the car's footprint, 4 studs wide and 5 or more long")
    i0, i1, k0, k1 = min(a0, a1), max(a0, a1), min(b0, b1), max(b0, b1)
    ni, nk = i1 - i0 + 1, k1 - k0 + 1
    if ni == 4 and nk >= 5:
        W, along = np.array([1.0, 0.0, 0.0]), "z"          # (W: across the car; it runs along k)
    elif nk == 4 and ni >= 5:
        W, along = np.array([0.0, 0.0, 1.0]), "x"
    else:
        return dict(error=f"the footprint is {ni} x {nk}: a chassis is 4 studs wide and 5 or more long (a body "
                          f"wider than 4 overhangs it from the deck up)")
    n = nk if along == "z" else ni
    K = CAR_KITS[kit]
    T = _kit_table()
    holder, guard = K["holder"], K["guard"]
    hk = ((T.get("wheels") or {}).get(holder) or {}).get("kits") or []
    hk = [x for x in hk if x.get("tyre")]
    if not hk:
        return dict(error=f"no wheels known for the holder {holder} (data/wheel_arches.json)")
    w_ = hk[0]
    rim, tyre = w_["rim"], w_["tyre"]
    below = ((T.get("arches") or {}).get(guard) or {}).get(holder, {}).get("below_top") or {}
    if not below:
        return dict(error=f"no height known for the mudguard {guard} over {holder}")
    below_top = float(max(below.items(), key=lambda kv: kv[1])[0])
    col = s._color(color)
    gcol = s._color(guard_color or color)
    dcol = s._color(deck_color or color)
    if rim_color:
        rcol = s._color(rim_color)
    else:                                                   # (the rim in the colour it was made in most)
        made_ = _cat(M, s).colours_of(rim) or {}
        pref = [s._color(c_) for c_ in ("Light_Bluish_Grey", "White", "Flat_Silver", "Black")]
        rcol = next((c_ for c_ in pref if made_.get(c_)), None)
        if rcol is None:
            rcol = max(made_, key=lambda c_: made_[c_]) if made_ else pref[0]
    tcol = s._color(tyre_color or "Black")
    hcol = col if _made(M, s, holder, col) else next(
        (c for c in (s._color("Black"), s._color("Dark_Bluish_Grey"), s._color("Light_Bluish_Grey"))
         if _made(M, s, holder, c)), col)
    notes = []
    for p_, c_, what in ((guard, gcol, "guard_color"), (rim, rcol, "rim_color"), (tyre, tcol, "tyre_color")):
        if not _made(M, s, p_, c_):
            notes.append(f"{p_} was never made in {_colour_name(s, c_)} ({what}): colours('{p_}') says which")
    # where the axles go: each holder's two rows, counted from the footprint's low end along the car
    if axles:
        rows = sorted(int(a) for a in axles)
    else:
        rows = [1, n - 3] if n >= 8 else [0, n - 2]
    if len(rows) < 2 or rows[0] < 0 or rows[-1] > n - 2 or any(b - a < 3 for a, b in zip(rows, rows[1:])):
        return dict(error=f"axles={rows}: each holder takes two rows of the {n} along the car (0 .. {n - 2}), "
                          f"and the wheels want a row between them (3 or more apart)")
    h = int(level)
    yo_h = -8.0 * (h + 1) - K["holder_top"]                 # (the holder's origin)
    yo_g = yo_h - below_top                                  # (the mudguard's: as high over it as the sets put it)
    Lm = -(yo_g + GUARDS[guard]["middle_bottom"]) / 8.0      # (the level the mudguard's middle stands at)
    if abs(Lm - round(Lm)) > 1e-6:
        return dict(error=f"the mudguard {guard} would not stand on a level over {holder}")
    Lm = int(round(Lm))
    spine_levels = list(range(h + 1, Lm))
    R_h = np.eye(3) if along == "z" else np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])

    def cell_of(u, w):
        """(i, k) of the cell u rows along the car and w columns across it."""
        return (i0 + w, k0 + u) if along == "z" else (i0 + u, k0 + w)

    def centre(u):
        """The middle of an axle's 2 x 2 (rows u, u+1; the middle two columns) in x and z."""
        a, b = cell_of(u, 1)
        c_, d_ = cell_of(u + 1, 2)
        return np.array([10.0 * (a + c_) + 10.0, 0.0, 10.0 * (b + d_) + 10.0])

    def pose(R, p):
        m = np.eye(4)
        m[:3, :3] = R
        m[:3, 3] = p
        return m

    def facing(f):
        ez = f * 1.0
        ey = np.array([0.0, 1.0, 0.0])
        ex = np.cross(ey, ez)
        return np.column_stack([ex, ey, ez])
    plan, roles = [], []
    r_tyre = 18.0
    try:
        bb = s.lib.flat(tyre + ".dat").bbox()
        r_tyre = float(bb[1][1] - bb[0][1]) / 2.0
    except Exception:
        pass
    for u in rows:
        c = centre(u)
        plan.append((holder, hcol, pose(R_h, c + np.array([0.0, yo_h, 0.0]))))
        roles.append("holders")
        plan.append((guard, gcol, pose(R_h, c + np.array([0.0, yo_g, 0.0]))))
        roles.append("mudguards")
        for side in (1.0, -1.0):
            p_r = c + np.array([0.0, yo_h + float(w_["pin_below_top"]), 0.0]) + side * float(w_["out"]) * W
            plan.append((rim, rcol, pose(facing(int(w_["rim_faces_out"]) * side * W), p_r)))
            roles.append("rims")
            plan.append((tyre, tcol, pose(facing(int(w_["tyre_faces_out"]) * side * W),
                                          p_r + side * float(w_.get("tyre_out", 0.0)) * W)))
            roles.append("tyres")
    P = Poses(M, s, model)

    def plates(cells_, lv, colr, sizes_=None):
        """Plates over the cells at a level, the largest made in the colour first, laid long along the car."""
        sz = [ab for ab in (sizes_ or sorted(SLAB_PLATES)) if max(ab) <= n and min(ab) <= 4
              and _made(M, s, SLAB_PLATES[ab], colr)]
        out_ = []
        for (ci, ck, a, b) in _cover(set(cells_), sz + [(1, 1)], along == "x"):
            p_ = SLAB_PLATES.get((min(a, b), max(a, b)), "3024")
            t = P.turn_for(p_, a, b)
            if t is None:
                return None
            out_.append((p_, colr, P.matrix(p_, t, ci, ck, lv)))
        return out_
    axle_rows = {u + d for u in rows for d in (0, 1)}
    spine = [cell_of(u, w) for u in range(n) for w in (1, 2)]
    for j, lv in enumerate(spine_levels):
        got = plates(spine, lv, col, [(2, L) for L in (16, 14, 12, 10, 8, 6, 4, 3, 2)] if j % 2 == 0 else
                     [(2, L) for L in (2, 3, 4, 6, 8, 10, 12, 14, 16)][::-1][1:] + [(2, 16)])
        if got is None:
            return dict(error=f"no plate of the spine in {_colour_name(s, col)}")
        plan += got
        roles += ["spine"] * len(got)
    filler = [cell_of(u, w) for u in range(n) for w in range(4) if u not in axle_rows]
    got = plates(filler, Lm, col)
    if got is None:
        return dict(error=f"no plate between the mudguards in {_colour_name(s, col)}")
    plan += got
    roles += ["between"] * len(got)
    if deck:
        dk = [cell_of(u, w) for u in range(n) for w in range(4) if u not in axle_rows or w in (1, 2)]
        got = plates(dk, Lm + 1, dcol)
        if got is None:
            return dict(error=f"no plate of the deck in {_colour_name(s, dcol)}")
        plan += got
        roles += ["deck"] * len(got)
    ground = yo_h + float(w_["pin_below_top"]) + r_tyre               # (the tyres' bottom: +y is down)
    top = Lm + 2 if deck else Lm + 1
    out = dict(kit=kit, holder=holder, rim=rim, tyre=tyre, mudguard=guard, along=along, axles=rows,
               wheelbase_studs=rows[-1] - rows[0],
               levels=dict(holders=h, spine=spine_levels, between_the_mudguards=Lm, mudguard_tops=Lm + 1,
                           deck=Lm + 1 if deck else None),
               top_level=top,
               mudguard_over_holder_ldu=below_top,
               as_the_sets=(f"{guard} {below_top:g} LDU over the top of {holder} as in {below.get(str(int(below_top)))} "
                            f"official uses; {rim} rims and {tyre} tyres on its pins as in {w_['n']}"),
               tyres_bottom_y=round(ground, 2),
               parts=len(plan), by_part=_part_counts(s, plan))
    lv_ = -ground / 8.0
    if abs(lv_ - round(lv_)) < 0.05:
        out["stands_on_level"] = int(round(lv_))
        out["stands"] = (f"its tyres reach level {int(round(lv_))}'s floor (where a part at level {int(round(lv_))} "
                         f"stands): built over a road whose top is that level, it stands on the road - holders at "
                         f"level R + {h - int(round(lv_))} for a road at level R")
    else:
        out["stands"] = (f"its tyres' bottom is at y = {ground:g}, between levels: build the car in a submodel "
                         f"(new_submodel) and place it with add_part('<the submodel>', at=[x, {-ground:g} - 8*R, z]) "
                         f"where the road's top is level R - its tyres then rest on the road (drive_out says whether "
                         f"it drives off)")
        out["submodel_at_y"] = f"{-ground:g} - 8*R"
    if notes:
        out["note"] = "; ".join(notes)
    if dry_run:
        return out
    ids = _lay(s, plan, model, step)
    by_role: dict = {}
    for i_, r_ in zip(ids, roles):
        by_role.setdefault(r_, []).append(i_)
    out["ids_by_role"] = by_role
    return _report(s, out, ids, model)
