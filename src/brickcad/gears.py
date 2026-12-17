"""Toothed parts and where they mesh.

A gear's teeth are a ring about its axis: so many teeth, at the pitch radius 1.25 LDU per tooth (LEGO's module
is 1 mm), over a stretch of the axis. Two rings mesh when they stand where official models put meshing gears:
parallel axes at the sum of the pitch radii, crossing axes with the two rings running through each other, a
worm at pitch distance across a gear's plane, a rack with its pitch line touching the pitch circle. The rules
are calibrated on every pair of toothed parts that sit close together in 355 official models:
the mesh-collision test cannot do this, it only sees badly phased gears.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from .ldraw import base_name

MODULE_R = 1.25                 # pitch radius per tooth, LDU
TOOTH = 2.5 * math.pi           # circular pitch: one tooth along the pitch circle or a rack, 7.854 LDU
_TEETH = re.compile(r"(\d+)\s+(?:Tooth|Teeth)", re.I)
# titles that do not say how many teeth
_TEETH_OF = {"2855": [56], "48168": [56], "73071": [28], "32072": [4]}
_KNOB = {"32072"}
# rings the geometry test cannot tell from the part's other round features: (teeth, from, to, tip radius) along
# the axis the test finds (6573: +z; its cage has 16-fold circles inside the 16-tooth ring's tip window)
_RINGS = {"6573": [(16, -35.0, -25.0, 21.66), (24, 25.0, 35.0, 32.4)]}
PAR_LO, PAR_HI = -2.7, 2.2      # centre distance minus pitch distance, parallel axes (official: -2.1 .. +1.6)
NEAR = 7.0                      # this far off the pitch distance is "nearly meshing": worth a word
NEAR_RACK = 8.5                 # ... a pinion over its rack: a plate's height too (the rear steering of 8880 is
#                                 drawn so - 18 LDU over the pitch line where 10 mesh - and nothing said a word)


@dataclass
class Ring:
    n: int                      # teeth (worm: starts)
    s0: float                   # stretch of the axis the teeth cover, from the part's centre
    s1: float
    r_tip: float
    r_pitch: float
    depth: float = 5.2          # tooth height (how far below the tip another gear's teeth reach)


# Two gears on axles at right angles: their pitch circles touch where each is the other's pitch radius away from
# the point the axles cross in. Measured on the official models (799
# such meshes in 310 models): that pitch point lies within the gear's own teeth along its axle in all but one -
# 3 LDU in from the toothed face on bevels, crowns and differentials, mid width on spur gears - and a gear with
# teeth on one face only always has the other axle crossing on the same side.
CROSS_TOL = 3.0             # LDU the pitch point may lie outside a spur gear's teeth (the models' own scatter: 2.5)
CROSS_DEV = 3.5             # LDU a bevel may sit from its clean place along its axle (the models: 0 in 1,310 of
#                             1,407, never over 3; a crown gear, with its long straight teeth, up to 5)
PITCH_IN = 3.0              # LDU from a toothed face to its pitch plane
# the side (along the part's gear axis) on which the other axle crosses a one-faced gear; 0: either, as measured
FACE = {"6589": -1, "4143": -1, "87407": -1, "32198": 1, "3650a": -1, "3650b": -1, "3650c": -1, "99010": -1,
        "18938": 1, "62821": -1, "73071": -1, "65414c01": 0}


@dataclass
class Toothed:
    kind: str                           # gear | worm | rack
    axis: np.ndarray                    # part space, unit (rack: the direction it runs)
    center: np.ndarray                  # part space: a point on the axis (rack: on the pitch line, mid length)
    rings: list = field(default_factory=list)
    lead: float = 0.0                   # worm: LDU the thread advances per turn, positive right-handed
    normal: np.ndarray | None = None    # rack: out of the teeth
    half: float = 0.0                   # rack: half the toothed length
    width: float = 0.0                  # rack: half the teeth's width
    title: str = ""
    face: int = 0                       # gear with teeth on one face: the side another axle crosses on (FACE)


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _perp(a):
    e = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    return e / np.linalg.norm(e)


def _cyl(P, a, c):
    """axial position, radius and angle of points about the line (c, a)."""
    v = P - c
    s = v @ a
    q = v - np.outer(s, a)
    e1 = _perp(a)
    e2 = np.cross(a, e1)
    return s, np.linalg.norm(q, axis=1), np.arctan2(q @ e2, q @ e1)


def _rot(a, th):
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def _sym_score(P, a, c, n) -> float:
    """Share of the part's outer points that land on the part again when it is turned one tooth about (c, a)."""
    from scipy.spatial import cKDTree
    _, r, _ = _cyl(P, a, c)
    if not len(r) or r.max() < 1e-6:
        return 0.0
    Q = P[r >= 0.75 * r.max()]
    if len(Q) < 8:
        return 0.0
    if len(Q) > 1500:
        Q = Q[:: len(Q) // 1500 + 1]
    Q2 = (Q - c) @ _rot(a, 2 * math.pi / n).T + c
    d, _ = cKDTree(P).query(Q2)
    return float((d < 0.3).mean())


def _gear_axis(P, pk, n):
    """The axis the teeth go round. The part's nearest cylinder connector is the usual answer; a differential's
    is the pin its bevel gears sit on, so: the candidate about which the part repeats tooth by tooth."""
    a0, c0 = _unit(pk.axis), np.asarray(pk.center, float)
    best = (_sym_score(P, a0, c0, n), a0, c0)
    if best[0] >= 0.9:
        return a0, c0
    mid = (P.min(0) + P.max(0)) / 2
    for k in range(3):
        a = np.zeros(3); a[k] = 1.0
        for c in (np.zeros(3), mid):
            sc = _sym_score(P, a, c, n)
            if sc > best[0] + 1e-6:
                best = (sc, a, c - a * (c @ a))
    return best[1], best[2]


def _lead(s, r, phi) -> tuple[float, int]:
    """Lead (signed: positive right-handed) and number of starts of a worm's thread, from its crest points:
    on a crest the angle about the axis runs 2 pi per lead."""
    sel = r >= r.max() - 0.5
    s, phi = s[sel], phi[sel]
    if len(s) < 20:
        return TOOTH, 1
    # the thread has to carry a gear one tooth per start, so the lead is a whole number of teeth: which one, and
    # which hand, is what the crest points say (4716, 32905 and 27938 all fit one start, right-handed, at 0.7;
    # every other candidate is below 0.04)
    best = (0.0, TOOTH, 1)
    for k in (1, 2, 3, 4):
        for sg in (1.0, -1.0):
            L = sg * TOOTH * k
            sc = float(abs(np.exp(1j * k * (phi - 2 * np.pi * s / L)).mean()))
            if sc > best[0] + 0.05:
                best = (sc, L, k)
    return best[1], best[2]


RACK_PITCH = 2.0                # a rack's pitch line lies this far below its tooth tips


def _rack(tris, title):
    """A rack: the side whose outline goes up and down along the length at tooth spacing (tip, root, tip ...);
    the outline is taken from the faces, not the corner points (studs, tubes and holes put points anywhere)."""
    if "housing" in title.lower():
        return None
    P = tris.reshape(-1, 3)
    lo, hi = P.min(0), P.max(0)
    k = int(np.argmax(hi - lo))
    d = np.zeros(3); d[k] = 1.0
    res = 0.5
    nb = int(math.ceil((hi[k] - lo[k]) / res)) + 1
    i0 = np.clip(((tris[:, :, k].min(1) - lo[k]) / res).astype(int), 0, nb - 1)
    i1 = np.clip(((tris[:, :, k].max(1) - lo[k]) / res).astype(int), 0, nb - 1)
    best = None
    for j in range(3):
        if j == k:
            continue
        for sg in (1.0, -1.0):
            top = (sg * tris[:, :, j]).max(1)
            env = np.full(nb, -np.inf)
            for a, b, t in zip(i0, i1, top):
                seg = env[a:b + 1]
                np.maximum(seg, t, out=seg)
            # tip and root height from the middle of the length (end caps and lugs may stand higher than the
            # teeth: 64781's tips are 2.5 LDU below its ends)
            mid = env[nb // 5: nb - nb // 5]
            mid = mid[np.isfinite(mid)]
            if not len(mid):
                continue
            vals, counts = np.unique(np.round(mid, 1), return_counts=True)
            common = vals[counts >= 0.08 * len(mid)]          # tips and roots each take a good share of it
            # ... and so may the plain ends of a short rack (87761: 10.0 at the ends, tips at 7.5, roots at
            # 2.5): the pair of levels the outline switches between at tooth spacing
            for lo_l, hi_l in zip(common[:-1], common[1:]):
                if hi_l - lo_l < 2.0:
                    continue
                up = env >= (hi_l + lo_l) / 2
                edges = np.where(up[1:] != up[:-1])[0]
                # teeth: the outline crosses tip height twice per tooth, evenly
                if len(edges) < 8:
                    continue
                per = float(np.median(np.diff(edges[::2]))) * res
                if abs(per - TOOTH) > 1.0:
                    continue
                if best is None or len(edges) > best[0]:
                    best = (len(edges), j, sg, float(hi_l), edges, env)
    if best is None:
        return None
    _, j, sg, ext, edges, env = best
    n = np.zeros(3); n[j] = sg
    w = np.cross(d, n)
    x0, x1 = lo[k] + edges[0] * res, lo[k] + (edges[-1] + 1) * res
    # the teeth's width: the part's points at tip height
    tipp = P[sg * P[:, j] >= ext - 0.3]
    y = tipp @ w
    c = d * (x0 + x1) / 2 + n * (ext - RACK_PITCH) + w * (y.max() + y.min()) / 2
    return Toothed("rack", d, c, [], normal=n, half=float(x1 - x0) / 2 + TOOTH / 2,
                   width=float(y.max() - y.min()) / 2, title=title)


def toothed(pk, flat, title: str, num: str) -> Toothed | None:
    """What kind of toothed part this is, from its geometry and what its title says. None: no teeth that mesh."""
    if flat is None or not len(flat.tris):
        return None
    if pk.kind == "rack":
        return _rack(flat.tris, title)
    P = np.unique(np.round(flat.tris.reshape(-1, 3), 3), axis=0)
    if pk.axis is None:
        return None
    if pk.kind == "worm":
        a, c = _unit(pk.axis), np.asarray(pk.center, float)
        s, r, phi = _cyl(P, a, c)
        lead, k = _lead(s, r, phi)
        return Toothed("worm", a, c, [Ring(k, float(s.min()), float(s.max()), float(r.max()), float(r.max()) - 2.7)],
                       lead=lead, title=title)
    low = title.lower()
    teeth = _TEETH_OF.get(num) or [int(x) for x in _TEETH.findall(title)]
    if not teeth or "gearbox" in low or "ring quarter" in low:
        return None
    a, c = _gear_axis(P, pk, teeth[0])
    s, r, _ = _cyl(P, a, c)
    from scipy.spatial import cKDTree
    tree = cKDTree(P)
    rings = []
    for n in teeth:
        if num in _KNOB:
            rp, lo, hi, depth = 20.0, 28.5, 31.0, 12.0
        else:
            rp = MODULE_R * n
            lo, hi, depth = rp - 0.6, rp + 4.4, 5.2
        sel = (r >= lo) & (r <= hi)
        if sel.sum() < 2 * n:
            continue
        # tooth points come round again one tooth on; a cage or a hub at the same radius does not (6573's cage
        # sits inside its 16-tooth ring's tip window)
        dd, _ = tree.query((P[sel] - c) @ _rot(a, 2 * math.pi / n).T + c)
        idx = np.where(sel)[0][dd < 0.3]
        sel = np.zeros(len(P), bool)
        sel[idx] = True
        if sel.sum() < 2 * n:
            continue
        ss = np.sort(s[sel])
        # stretches of the axis with tip-height points (a spur gear has them on its two faces only; a
        # differential has a ring at each end)
        cuts = np.where(np.diff(ss) > 21.0)[0]
        for run in np.split(ss, cuts + 1):
            if len(run) < 2 * n:
                continue
            # nothing of the part may stand outside the teeth there (a cage round a smaller gear cannot mesh)
            there = (s >= run[0] - 1e-6) & (s <= run[-1] + 1e-6)
            if r[there].max() > hi + 1.5:
                continue
            rings.append(Ring(n, float(run[0]), float(run[-1]), float(r[sel & there].max()), rp, depth))
    if num in _RINGS:
        rings = [Ring(n, s0, s1, rt, MODULE_R * n) for n, s0, s1, rt in _RINGS[num]]
    if not rings:
        return None
    face = FACE.get(num, 0)
    if num not in FACE and len(rings) == 1 and "double" not in low and "differential" not in low and \
            ("bevel" in low or "turntable" in low):
        # one not measured: the toothed face of a bevel gear is the one further from the part's middle (true of
        # all those measured; a differential's ring gear faces inwards, and is left open)
        mid = (rings[0].s0 + rings[0].s1) / 2
        face = 1 if mid > 0.5 else -1 if mid < -0.5 else 0
    return Toothed("gear", a, c, rings, title=title, face=face)


class Gears:
    """Toothed-part data per part file, cached."""

    def __init__(self, an):
        self.an = an
        self._cache: dict = {}

    def of(self, ins, scope) -> Toothed | None:
        key = scope.key(ins.part) if scope is not None else ins.part
        if key in self._cache:
            return self._cache[key]
        out = None
        pk = self.an.kind_of(ins, scope)
        if pk.kind in ("gear", "worm", "rack"):
            flat = scope.flat(ins.part) if scope is not None else self.an.lib.flat(ins.part)
            try:
                out = toothed(pk, flat, self.an.title_of(ins, scope), base_name(ins.part)[:-4])
            except Exception:
                out = None
        self._cache[key] = out
        return out

    def phase(self, ins, scope, n: int) -> float | None:
        """Where the teeth of the part's n-tooth ring stand about its axis: the angle (radians, counter-clockwise
        about the part's own axis, from _perp(axis)) of the middle of one tooth - another every 2 pi / n.
        None when the tips do not stand out n-fold (a worm, a knob wheel, a ring the outline hides)."""
        key = (scope.key(ins.part) if scope is not None else ins.part, "phase", n)
        if key in self._cache:
            return self._cache[key]
        out = None
        g = self.of(ins, scope)
        ring = next((r for r in g.rings if r.n == n), None) if g is not None and g.kind == "gear" else None
        if ring is not None and n >= 6:
            flat = scope.flat(ins.part) if scope is not None else self.an.lib.flat(ins.part)
            P = flat.tris.reshape(-1, 3) - g.center
            a = _unit(g.axis)
            s = P @ a
            rad = P - np.outer(s, a)
            r = np.linalg.norm(rad, axis=1)
            # (the ring's own tips only: a housing that stands wider beside it has corners out there too -
            # the 16-tooth end of the old differential, whose phase was "not known" for that)
            tip = (s >= ring.s0 - 0.5) & (s <= ring.s1 + 0.5) & (r >= ring.r_tip - 0.8) & (r <= ring.r_tip + 0.8)
            e1 = _perp(a)
            e2 = np.cross(a, e1)
            if tip.sum() >= n:
                th = np.arctan2(rad[tip] @ e2, rad[tip] @ e1)
                z = np.exp(1j * n * th).mean()
                if abs(z) > 0.6:                      # the tips really come n times round
                    out = float(np.angle(z) / n)
            if out is None:
                # a single bevel gear: its rim is round, its teeth are ridges on one face - their crests are
                # the points that stand furthest out along the axis, at one end of the ring or the other
                # (looked at band by band of radius: the face has round edges in it too, which would blur them)
                best = 0.8
                for lo_, hi_ in ((ring.s0 - 2.5, ring.s0 + 0.6), (ring.s1 - 0.6, ring.s1 + 2.5)):
                    for r0_, r1_ in ((0.97, 1.05), (0.85, 0.97), (0.7, 0.85), (0.5, 0.7)):
                        crest = (s >= lo_) & (s <= hi_) & (r >= r0_ * ring.r_tip) & (r < r1_ * ring.r_tip)
                        if crest.sum() >= n:
                            th = np.arctan2(rad[crest] @ e2, rad[crest] @ e1)
                            z = np.exp(1j * n * th).mean()
                            if abs(z) > best:
                                best, out = abs(z), float(np.angle(z) / n)
        self._cache[key] = out
        return out

    def rack_teeth(self, ins, scope) -> float | None:
        """Where a rack's teeth stand along it: the place (LDU along the part's own run, from its centre) of the
        middle of one tooth - another every TOOTH. None when its tips do not come at tooth spacing."""
        key = (scope.key(ins.part) if scope is not None else ins.part, "rack teeth")
        if key in self._cache:
            return self._cache[key]
        out = None
        g = self.of(ins, scope)
        if g is not None and g.kind == "rack":
            flat = scope.flat(ins.part) if scope is not None else self.an.lib.flat(ins.part)
            P = flat.tris.reshape(-1, 3) - g.center
            d, n = _unit(g.axis), _unit(g.normal)
            s, h = P @ d, P @ n
            w = P @ np.cross(d, n)
            tip = (np.abs(h - RACK_PITCH) <= 0.35) & (np.abs(s) <= g.half) & (np.abs(w) <= g.width + 0.5)
            if tip.sum() >= 6:
                z = np.exp(2j * np.pi * s[tip] / TOOTH).mean()
                if abs(z) > 0.5:
                    out = float(np.angle(z) * TOOTH / (2 * np.pi))
        self._cache[key] = out
        return out

    def thread(self, ins, scope) -> float | None:
        """Where a worm's thread stands: phi0 such that its crest runs phi = 2 pi s / lead + phi0 (s along the
        part's own axis from its centre, phi counter-clockwise about it from _perp(axis)). None when the crest
        points do not lie on one thread."""
        key = (scope.key(ins.part) if scope is not None else ins.part, "thread")
        if key in self._cache:
            return self._cache[key]
        out = None
        g = self.of(ins, scope)
        if g is not None and g.kind == "worm" and abs(g.lead) > 1e-6:
            flat = scope.flat(ins.part) if scope is not None else self.an.lib.flat(ins.part)
            s, r, phi = _cyl(flat.tris.reshape(-1, 3), _unit(g.axis), g.center)
            sel = r >= r.max() - 0.5
            k = max(1, int(g.rings[0].n))
            z = np.exp(1j * k * (phi[sel] - 2 * np.pi * s[sel] / g.lead)).mean()
            if abs(z) > 0.5:
                out = float(np.angle(z) / k)
        self._cache[key] = out
        return out


def _rack_phase(m, instances, scope, gears: "Gears") -> dict | None:
    """A gear on a rack as placed: is a tooth of the gear over a gap of the rack? `off` in tooth pitches;
    `turn_a` the turn of the gear that seats them, `slide_b` the shift of the rack along `along_b` that does
    (a rack is not turned)."""
    A, B = instances[m.a], instances[m.b]
    ga, gb = gears.of(A, scope), gears.of(B, scope)
    if ga is None or gb is None or ga.kind != "gear" or gb.kind != "rack":
        return None
    pa, pr = gears.phase(A, scope, m.na), gears.rack_teeth(B, scope)
    if pa is None or pr is None:
        return None
    RA, RB = A.m[:3, :3], B.m[:3, :3]
    aa = _unit(ga.axis)
    uA = _unit(RA @ aa)
    cA = RA @ ga.center + A.m[:3, 3]
    d, n = _unit(RB @ gb.axis), _unit(RB @ gb.normal)
    cB = RB @ gb.center + B.m[:3, 3]
    ring = next((r for r in ga.rings if r.n == m.na), None)
    if ring is None:
        return None
    e = -n                                                # from the gear's axle toward the rack
    e = _unit(e - uA * float(e @ uA))
    v = RA.T @ e
    e1 = _perp(aa)
    e2 = np.cross(aa, e1)
    th = math.atan2(float(v @ e2), float(v @ e1))
    fa = ((th - pa) / (2 * math.pi / m.na)) % 1.0
    t = np.cross(uA, e)                                   # the way the gear's teeth go past the rack, turning ccw
    dt = float(d @ t)
    if abs(dt) < 0.7:
        return None
    sg = 1.0 if dt > 0 else -1.0
    s_c = float((cA + e * ring.r_pitch - cB) @ d)
    x_r = (pr - s_c) % TOOTH
    off = (((-fa * TOOTH - x_r * sg) / TOOTH) % 1.0) - 0.5
    return dict(off=round(float(off), 3), turn_a=round(float(-off * 360.0 / m.na), 2), turn_b=None,
                slide_b=round(float(off * TOOTH * sg), 2), axis_a=uA, axis_b=None, along_b=d)


def _crossed_phase(m, instances, scope, gears: "Gears") -> dict | None:
    """Two bevel (or crown and spur) gears on axles that cross: where they meet, each gear's teeth pass along
    the same line; a tooth of one has to be in a gap of the other there. `off`, `turn_a`, `turn_b` as for spur
    gears."""
    A, B = instances[m.a], instances[m.b]
    ga, gb = gears.of(A, scope), gears.of(B, scope)
    if ga is None or gb is None:
        return None
    pa, pb = gears.phase(A, scope, m.na), gears.phase(B, scope, m.nb)
    if pa is None or pb is None:
        return None
    RA, RB = A.m[:3, :3], B.m[:3, :3]
    aa, ab = _unit(ga.axis), _unit(gb.axis)
    uA, uB = _unit(RA @ aa), _unit(RB @ ab)
    cA, cB = RA @ ga.center + A.m[:3, 3], RB @ gb.center + B.m[:3, 3]
    try:
        c, _ = m.contact()
    except Exception:
        return None

    def at(R, a, u, cen, ph, n):
        d = c - cen
        d = d - u * float(d @ u)
        if np.linalg.norm(d) < 1e-6:
            return None
        e = _unit(d)
        v = R.T @ e
        e1 = _perp(a)
        e2 = np.cross(a, e1)
        th = math.atan2(float(v @ e2), float(v @ e1))
        return ((th - ph) / (2 * math.pi / n)) % 1.0, np.cross(u, e)
    ra_, rb_ = at(RA, aa, uA, cA, pa, m.na), at(RB, ab, uB, cB, pb, m.nb)
    if ra_ is None or rb_ is None:
        return None
    (fa, ta), (fb, tb) = ra_, rb_
    if abs(float(_unit(ta) @ _unit(tb))) < 0.7:
        return None                               # the teeth do not run along one line where they meet
    sg = 1.0 if float(ta @ tb) > 0 else -1.0
    off = ((-fa + sg * fb - 0.5 + 0.5) % 1.0) - 0.5
    # s_a = -fa P; s_b = -fb P sg; meshed when s_a = s_b + P/2
    return dict(off=round(float(off), 3), turn_a=round(float(-off * 360.0 / m.na), 2),
                turn_b=round(float(sg * off * 360.0 / m.nb), 2), axis_a=uA, axis_b=uB)


def _worm_phase(m, instances, scope, gears: "Gears") -> dict | None:
    """A worm and its gear as placed: does a tooth of the gear lie in the groove of the thread where they meet?
    `off` in tooth pitches (0: a tooth in the middle of the groove; 0.5: tooth on crest). The thread's crest
    is half a lead further along on the worm's other side, so two gears facing each other across one worm
    cannot both be seated with their axles at the same angle."""
    W, G = instances[m.a], instances[m.b]
    gw, gg = gears.of(W, scope), gears.of(G, scope)
    if gw is None or gg is None or gw.kind != "worm" or gg.kind != "gear":
        return None
    phi0, pg_ = gears.thread(W, scope), gears.phase(G, scope, m.nb)
    if phi0 is None or pg_ is None:
        return None
    Rw, Rg = W.m[:3, :3], G.m[:3, :3]
    aw, ag = _unit(gw.axis), _unit(gg.axis)
    uw, ug = _unit(Rw @ aw), _unit(Rg @ ag)
    cw_, cg_ = Rw @ gw.center + W.m[:3, 3], Rg @ gg.center + G.m[:3, 3]
    _, pw, pg = _crossing(cw_, uw, cg_, ug)
    if np.linalg.norm(pg - pw) < 1e-6:
        return None
    e = _unit(pg - pw)                                   # from the worm's axis toward the gear's
    starts = max(1, int(gw.rings[0].n))
    pitch_len = abs(gw.lead) / starts
    # the crest nearest the meeting point, along the worm
    v = Rw.T @ e
    e1 = _perp(aw)
    e2 = np.cross(aw, e1)
    phi_c = math.atan2(float(v @ e2), float(v @ e1))
    s_crest = gw.lead * (phi_c - phi0) / (2 * math.pi)
    s_c = float((pw - cw_) @ uw)
    x_crest = (s_crest - s_c) % pitch_len
    # the gear's tooth nearest the meeting point, along the worm
    ring = next((r for r in gg.rings if r.n == m.nb), None)
    if ring is None:
        return None
    vg = Rg.T @ (-e)
    g1 = _perp(ag)
    g2 = np.cross(ag, g1)
    th = math.atan2(float(vg @ g2), float(vg @ g1))
    pitch_ang = 2 * math.pi / m.nb
    fg = ((th - pg_) / pitch_ang) % 1.0
    P = 2 * math.pi * ring.r_pitch / m.nb
    sgn = 1.0 if float(np.cross(ug, -e) @ uw) > 0 else -1.0
    x_tooth = -fg * P * sgn
    off = (((x_tooth - x_crest) / pitch_len) % 1.0) - 0.5
    return dict(off=round(float(off), 3),
                turn_a=round(float(-360.0 * off * (1.0 if gw.lead > 0 else -1.0) / starts), 2),
                turn_b=round(float(-off * (360.0 / m.nb) * sgn * pitch_len / P), 2), axis_a=uw, axis_b=ug)


def mesh_phase(m, instances, scope, gears: "Gears") -> dict | None:
    """(A worm and its gear: see _worm_phase.) Two spur gears on parallel axles, as they are placed: do their teeth go between each other? `off` is how
    far they are from it, in tooth pitches: 0 a tooth of one in the middle of a gap of the other, 0.5 (or -0.5)
    tooth on tooth. `turn_a` / `turn_b`: the turn (degrees, counter-clockwise about `axis_a` / `axis_b`, world)
    of the one or of the other that seats them. None for other kinds of mesh."""
    if m.how == "worm":
        return None if m.nb_dir is not None else _worm_phase(m, instances, scope, gears)
    if m.how == "crossed":
        return _crossed_phase(m, instances, scope, gears)
    if m.how == "rack":
        return _rack_phase(m, instances, scope, gears)
    if m.how != "parallel":
        return None
    A, B = instances[m.a], instances[m.b]
    ga, gb = gears.of(A, scope), gears.of(B, scope)
    if ga is None or gb is None:
        return None
    pa, pb = gears.phase(A, scope, m.na), gears.phase(B, scope, m.nb)
    if pa is None or pb is None:
        return None
    RA, RB = A.m[:3, :3], B.m[:3, :3]
    uA, uB = _unit(RA @ ga.axis), _unit(RB @ gb.axis)
    cA, cB = RA @ ga.center + A.m[:3, 3], RB @ gb.center + B.m[:3, 3]
    d = cB - cA
    d = d - uA * (d @ uA)
    if np.linalg.norm(d) < 1e-6:
        return None
    e = _unit(d)

    def frac(R, g, ph, n, toward):
        v = R.T @ toward
        a = _unit(g.axis)
        e1 = _perp(a)
        e2 = np.cross(a, e1)
        th = math.atan2(float(v @ e2), float(v @ e1))
        return ((th - ph) / (2 * math.pi / n)) % 1.0
    fa, fb = frac(RA, ga, pa, m.na, e), frac(RB, gb, pb, m.nb, -e)
    sg = 1.0 if float(uA @ uB) > 0 else -1.0
    off = ((-fa - sg * fb) % 1.0) - 0.5
    return dict(off=round(float(off), 3), turn_a=round(float(-off * 360.0 / m.na), 2),
                turn_b=round(float(-sg * off * 360.0 / m.nb), 2), axis_a=uA, axis_b=uB)


@dataclass(eq=False)
class Mesh:
    a: int                      # instance indices (worm: a is the worm; rack: a is the gear, b the rack)
    b: int
    kind: str                   # gear | worm | rack
    how: str                    # parallel | crossed | worm | rack
    na: int
    nb: int
    # geometry in the two parts' own frames at the pose it was found (world coordinates then):
    oa: np.ndarray              # a point on a's axis, at the teeth
    ua: np.ndarray              # a's axis
    ob: np.ndarray              # b's axis point (rack: a point on the pitch line)
    ub: np.ndarray              # b's axis (rack: the direction it runs)
    nb_dir: np.ndarray | None = None    # rack: out of its teeth
    ra: float = 0.0             # pitch radii
    rb: float = 0.0
    lead: float = 0.0           # worm
    sa: float = 1.0             # crossed: which way along each axis the teeth lie from the crossing point
    sb: float = 1.0
    dist: float = 0.0           # crossed: how far out the contact is, along the pitch line
    deva: float = 0.0           # crossed: how far each gear sits from where a clean mesh has it, along its own
    devb: float = 0.0           # axle (LDU; positive: further from the other gear's axle, negative: nearer)
    across: bool = False        # belt: put on crossed (the two wheels turn against each other)
    label: str = ""             # belt: the name of a rubber belt noted in the model (add_belt), no part of the file

    def belt(self, Ta=None, Tb=None, other=False):
        """A chain or tread between two wheels: the points where one straight run leaves each wheel, and the
        run's direction - both wheels' rims move along it at the chain's one speed. A belt put on crossed
        (`across`) runs from one side of the first wheel to the other side of the second: they turn against
        each other. other: the second of its two runs (for a picture)."""
        mv = lambda T, p: p if T is None else T[0] @ p + T[1]
        tv = lambda T, v: v if T is None else T[0] @ v
        oa, ua, ob = mv(Ta, self.oa), tv(Ta, self.ua), mv(Tb, self.ob)
        d = ob - oa
        d = d - ua * (d @ ua)
        D = float(np.linalg.norm(d))
        dh = d / max(D, 1e-9)
        n = np.cross(ua, dh) * (-1.0 if other else 1.0)
        if self.across:
            sn = max(-1.0, min(1.0, (self.ra + self.rb) / max(D, 1e-9)))
            n2 = math.sqrt(1 - sn * sn) * n + sn * dh
            ca, cb = oa + self.ra * n2, oa + d - self.rb * n2
            return ca, cb, _unit(cb - ca)
        sn = max(-1.0, min(1.0, (self.ra - self.rb) / max(D, 1e-9)))
        n2 = math.sqrt(1 - sn * sn) * n + sn * dh
        ca, cb = oa + self.ra * n2, oa + d + self.rb * n2
        return ca, cb, _unit(cb - ca)

    def road(self, Ta=None, Tb=None):
        """Two wheels that stand on the table (how "road"): for each, the point where it touches the table and
        the way its rim runs there - with the model pushed along, both rims run on the table at one speed.
        (sa, sb: which way along each wheel's axis counts, so that both run the same way as drawn.)"""
        mv = lambda T, p: p if T is None else T[0] @ p + T[1]
        tv = lambda T, v: v if T is None else T[0] @ v
        down = np.array([0.0, 1.0, 0.0])
        out = []
        for T, o, u, r, sg in ((Ta, self.oa, self.ua, self.ra, self.sa), (Tb, self.ob, self.ub, self.rb, self.sb)):
            o, u = mv(T, np.asarray(o, float)), _unit(tv(T, np.asarray(u, float)))
            d = down - u * float(down @ u)
            n = float(np.linalg.norm(d))
            if n < 1e-3:
                out.append((o, np.zeros(3)))              # (lying flat: it runs on nothing)
                continue
            out.append((o + r * d / n, _unit(np.cross(u, down)) * sg))
        return out

    def contact(self, Ta=None, Tb=None):
        """Contact point and the direction along which the two parts' surfaces move together there, with the
        parts moved by Ta, Tb (pairs of rotation and shift; None: as found). Worm: the direction is its axis."""
        mv = lambda T, p: p if T is None else T[0] @ p + T[1]
        tv = lambda T, v: v if T is None else T[0] @ v
        oa, ua, ob, ub = mv(Ta, self.oa), tv(Ta, self.ua), mv(Tb, self.ob), tv(Tb, self.ub)
        if self.how == "parallel":
            d = ob - oa
            d = d - ua * (d @ ua)
            c = oa + d * (self.ra / (self.ra + self.rb))
            return c, _unit(np.cross(ua, d))
        if self.how == "crossed":
            X = _crossing(oa, ua, ob, ub)[0]
            va, vb = ua * self.sa, ub * self.sb
            return X + self.dist * (self.nb * va + self.na * vb), _unit(np.cross(va, vb))
        if self.how == "worm":
            if self.nb_dir is not None:                   # on a rack: where its thread is in the rack's teeth
                return oa - tv(Tb, self.nb_dir) * self.ra, ua
            _, pw, pg = _crossing(oa, ua, ob, ub)
            return pg + _unit(pw - pg) * self.rb, ua
        n = tv(Tb, self.nb_dir)                           # rack
        return oa - n * self.ra, ub


def _crossing(oa, ua, ob, ub):
    """Midpoint of the shortest segment between two lines, and its two ends."""
    d0 = ob - oa
    k = float(ua @ ub)
    den = 1 - k * k
    if den < 1e-9:
        return (oa + ob) / 2, oa, ob
    sa = (float(d0 @ ua) - k * float(d0 @ ub)) / den
    sb = (k * float(d0 @ ua) - float(d0 @ ub)) / den
    pa, pb = oa + ua * sa, ob + ub * sb
    return (pa + pb) / 2, pa, pb


def _ring_points(o, u, ring, margin=0.0):
    """Points through a ring's teeth: 72 round, three depths, five along the axis."""
    e1 = _perp(u)
    e2 = np.cross(u, e1)
    th = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    out = []
    for rr in (ring.r_tip - 0.8, ring.r_tip - 2.4, ring.r_tip - 4.0):
        for s in np.linspace(ring.s0, ring.s1, 5):
            out.append(o + u * s + rr * (np.outer(np.cos(th), e1) + np.outer(np.sin(th), e2)))
    return np.vstack(out)


def _in_ring(P, o, u, ring, margin=0.6):
    v = P - o
    s = v @ u
    r = np.linalg.norm(v - np.outer(s, u), axis=1)
    return (s >= ring.s0 - margin) & (s <= ring.s1 + margin) & (r >= ring.r_tip - ring.depth - margin) & \
        (r <= ring.r_tip + margin)


def _cross_fit(g, ring, rp: float, s_x: float) -> tuple:
    """A gear meshing at right angles with one of pitch radius rp whose axle crosses this gear's axis s_x from
    its centre. Returns (how far out of mesh it is: 0 when it is in, how far the gear sits from where a clean
    mesh has it: positive further from the other axle, whether the other axle crosses on the toothless side of a
    one-faced gear, the side the crossing is on, where the crossing would be for a clean mesh)."""
    mid = (ring.s0 + ring.s1) / 2
    side = (1.0 if s_x > mid else -1.0) if abs(s_x - mid) > 0.5 else float(g.face or 1.0)
    P = s_x - side * rp
    wrong = bool(g.face) and abs(s_x - mid) > 0.5 and side * g.face < 0
    low = (g.title or "").lower()
    if any(w in low for w in ("bevel", "crown", "turntable", "differential")):
        e = ring.s1 if side > 0 else ring.s0
        Pi = min(max(e - side * PITCH_IN, ring.s0), ring.s1)
        out = max(abs(P - Pi) - (CROSS_DEV + 2.0 if "crown" in low else CROSS_DEV), 0.0)
    else:
        Pi = mid                                            # straight teeth: anywhere along them
        out = max(ring.s0 - CROSS_TOL - P, P - ring.s1 - CROSS_TOL, 0.0)
    return out, (s_x - (Pi + side * rp)) * side, wrong, side, Pi + side * rp


def _faced(g) -> bool:
    """Teeth that can take a gear at right angles: on a cone or a face, or a knob wheel's."""
    low = (g.title or "").lower()
    return any(w in low for w in ("bevel", "crown", "turntable", "differential", "knob"))


def _pair(A, B):
    """Mesh between two toothed parts placed in the world (dicts of spec g, centre o, axis u), or a near miss.
    Returns (Mesh | None, near-miss note | None)."""
    ga, gb = A["g"], B["g"]
    if ga.kind == "rack" and gb.kind == "rack":
        return None, None
    if "rack" in (ga.kind, gb.kind):
        G, K = (A, B) if gb.kind == "rack" else (B, A)
        g, rk = G["g"], K["g"]
        d, n = K["u"], K["n"]
        w = np.cross(d, n)
        if g.kind == "worm":
            # a worm lying along a rack, its thread in the rack's teeth: one tooth of the rack for each turn (a
            # telehandler's boom, a counterweight, an outrigger run out by a worm - and held by it)
            if abs(abs(float(G["u"] @ d)) - 1.0) > 0.01 or not g.rings:
                return None, None
            wr = g.rings[0]
            v = G["o"] - K["o"]
            h, x, y = float(v @ n), float(v @ d), float(v @ w)
            if abs(y) > rk.width or abs(x) > rk.half + max(abs(wr.s0), abs(wr.s1)) - 2.0:
                return None, None
            dev = h - wr.r_pitch
            if abs(dev) <= 2.7:
                return Mesh(G["k"], K["k"], "worm", "worm", wr.n, 0, G["o"], G["u"], K["o"], d, n,
                            ra=wr.r_pitch, lead=g.lead), None
            return None, (f"{dev:+.1f} LDU from the rack's pitch line" if abs(dev) <= NEAR else None)
        if g.kind != "gear":
            return None, None
        if abs(G["u"] @ d) > 0.1 or abs(G["u"] @ n) > 0.1:
            return None, None
        best, near = None, None
        for ring in g.rings:
            v = G["o"] - K["o"]
            h, x, y = float(v @ n), float(v @ d), float(v @ w)
            sg = 1.0 if float(G["u"] @ w) > 0 else -1.0
            lo, hi = sorted((y + sg * ring.s0, y + sg * ring.s1))
            ov = min(hi, rk.width) - max(lo, -rk.width)
            if abs(x) > rk.half + 4.0 or ov < 1.5:
                continue
            dev = h - ring.r_pitch
            if -2.7 <= dev <= 2.7:
                mid = (max(lo, -rk.width) + min(hi, rk.width)) / 2
                oa = G["o"] + G["u"] * (sg * (mid - y))
                best = Mesh(G["k"], K["k"], "rack", "rack", ring.n, 0, oa, G["u"], K["o"], d, n, ring.r_pitch)
            elif abs(dev) <= NEAR_RACK:
                near = f"{dev:+.1f} LDU from the rack's pitch line" + \
                    (" - a plate's height: one plate nearer and they mesh" if abs(abs(dev) - 8.0) <= 0.3 else "")
        return best, None if best else near
    if ga.kind == "worm" and gb.kind == "worm":
        return None, None
    if "worm" in (ga.kind, gb.kind):
        W, G = (A, B) if ga.kind == "worm" else (B, A)
        wm, g = W["g"], G["g"]
        if abs(W["u"] @ G["u"]) > 0.1:
            return None, None
        _, pw, pg = _crossing(W["o"], W["u"], G["o"], G["u"])
        D = float(np.linalg.norm(pw - pg))
        sw, sg_ = float((pw - W["o"]) @ W["u"]), float((pg - G["o"]) @ G["u"])
        wr = wm.rings[0]
        near = None
        for ring in g.rings:
            if not (wr.s0 - 1.0 <= sw <= wr.s1 + 1.0 and ring.s0 - 6.0 <= sg_ <= ring.s1 + 6.0):
                continue
            dev = D - (ring.r_pitch + wr.r_pitch)
            if abs(dev) <= 2.7:
                return Mesh(W["k"], G["k"], "worm", "worm", wr.n, ring.n, pw, W["u"], pg, G["u"],
                            ra=wr.r_pitch, rb=ring.r_pitch, lead=wm.lead), None
            if abs(dev) <= NEAR:
                near = f"{dev:+.1f} LDU from meshing with the worm"
        return None, near
    near = None
    par = abs(float(A["u"] @ B["u"])) > 0.996
    # a single bevel gear has its teeth on a cone, on one face: it meshes with its axle crossing the other's
    # (two of them, or one with a double bevel) - never side by side like spur gears
    one_face = lambda g: "bevel" in (g.title or "").lower() and "double" not in (g.title or "").lower()
    for ra in ga.rings:
        for rb in gb.rings:
            if par and (one_face(ga) or one_face(gb)):
                d0 = B["o"] - A["o"]
                d = float(np.linalg.norm(d0 - A["u"] * float(d0 @ A["u"])))
                if abs(d - (ra.r_pitch + rb.r_pitch)) <= NEAR:
                    near = ("a single bevel gear does not mesh side by side: its teeth are on a cone - it wants its "
                            "axle at right angles to the other gear's (a double bevel gear meshes both ways)")
                continue
            if par:
                d0 = B["o"] - A["o"]
                ax = float(d0 @ A["u"])
                dv = d0 - A["u"] * ax
                d = float(np.linalg.norm(dv))
                if d < 1.0:
                    continue
                sg = 1.0 if float(A["u"] @ B["u"]) > 0 else -1.0
                lo, hi = sorted((ax + sg * rb.s0, ax + sg * rb.s1))
                ov = min(hi, ra.s1) - max(lo, ra.s0)
                if ov < 1.5:
                    continue
                dev = d - (ra.r_pitch + rb.r_pitch)
                if PAR_LO <= dev <= PAR_HI:
                    mid = (max(lo, ra.s0) + min(hi, ra.s1)) / 2
                    oa = A["o"] + A["u"] * mid
                    return Mesh(A["k"], B["k"], "gear", "parallel", ra.n, rb.n, oa, A["u"], oa + dv, B["u"],
                                ra=ra.r_pitch, rb=rb.r_pitch), None
                if abs(dev) <= NEAR:
                    near = (f"{abs(dev):.1f} LDU too {'far apart' if dev > 0 else 'close'} to mesh "
                            f"({ra.n} and {rb.n} teeth mesh at {ra.r_pitch + rb.r_pitch:g} LDU, these are {d:.1f} apart)")
            else:
                X, pa, pb = _crossing(A["o"], A["u"], B["o"], B["u"])
                if float(np.linalg.norm(pa - pb)) > 3.5:
                    continue
                if not (_faced(ga) or _faced(gb)):
                    continue        # two spur gears do not mesh at right angles (no official model has them so)
                P = _ring_points(A["o"], A["u"], ra)
                P = P[_in_ring(P, B["o"], B["u"], rb)]
                Q = _ring_points(B["o"], B["u"], rb)
                Q = Q[_in_ring(Q, A["o"], A["u"], ra)]
                pts = np.vstack([P, Q])
                if len(pts) < 3:
                    continue
                cm = pts.mean(0)
                ta, tb = _unit(np.cross(A["u"], cm - A["o"])), _unit(np.cross(B["u"], cm - B["o"]))
                if abs(float(ta @ tb)) < 0.8:
                    continue
                pa_, pb_ = float((cm - X) @ A["u"]), float((cm - X) @ B["u"])
                sa, sb = (1.0 if pa_ >= 0 else -1.0), (1.0 if pb_ >= 0 else -1.0)
                # teeth that reach into each other are not yet a mesh: the pitch circles have to touch, each
                # gear the other's pitch radius from the crossing (two bevels pushed 5 LDU into each other, or one
                # put on its shaft back to front, used to count)
                offa, deva, wra, _, _ = _cross_fit(ga, ra, rb.r_pitch, float((X - A["o"]) @ A["u"]))
                offb, devb, wrb, _, _ = _cross_fit(gb, rb, ra.r_pitch, float((X - B["o"]) @ B["u"]))
                if wra or wrb:
                    near = (f"{'{a}' if wra else '{b}'} has its teeth on one face, and that face is turned away from the "
                            f"other gear's axle: turn it round on its shaft")
                    continue
                if max(offa, offb) > 0.0:
                    who, dev = ("{a}", deva) if abs(deva) >= abs(devb) else ("{b}", devb)
                    if abs(dev) <= NEAR:
                        near = (f"at right angles but not in mesh: {who} sits {abs(dev):.1f} LDU too "
                                f"{'far from' if dev > 0 else 'near to'} the other gear's axle (slide it along its own)")
                    continue
                dirn = rb.n * A["u"] * sa + ra.n * B["u"] * sb
                dist = float((cm - X) @ dirn) / float(dirn @ dirn)
                return Mesh(A["k"], B["k"], "gear", "crossed", ra.n, rb.n, A["o"], A["u"], B["o"], B["u"],
                            ra=ra.r_pitch, rb=rb.r_pitch, sa=sa, sb=sb, dist=dist, deva=deva, devb=devb), None
    return None, near


def belt_wheels(instances, scope, gears: Gears) -> list:
    """The wheels a chain or tread can run round: (instance, centre, axis, the radius its links' speed is taken
    at, teeth) for every gear and every tread sprocket."""
    an = gears.an
    wheels = []
    for k, ins in enumerate(instances):
        if ins.role != "part":
            continue
        g = gears.of(ins, scope)
        pk = an.kind_of(ins, scope)
        if g is not None and g.kind == "gear":
            R, t = ins.m[:3, :3], ins.m[:3, 3]
            ring = max(g.rings, key=lambda r_: r_.r_pitch)
            wheels.append((k, R @ g.center + t, _unit(R @ g.axis), ring.r_pitch, ring.n))
        elif pk.kind == "sprocket" and pk.axis is not None:
            R, t = ins.m[:3, :3], ins.m[:3, 3]
            # a tread sprocket turns by its teeth, one link to a tooth: its radius here is the one that many
            # links make round it (the rim less 2 LDU gave 49 and 30 for 10 and 6 teeth: 1.633 turns of the
            # small one for one of the large, where the teeth make it 5/3)
            from .tread import SPROCKET_TEETH, WIDE_PITCH
            nt = SPROCKET_TEETH.get(base_name(ins.part).removesuffix(".dat").lower(), 0)
            wheels.append((k, R @ pk.center + t, _unit(R @ pk.axis),
                           nt * WIDE_PITCH / (2 * math.pi) if nt else max(pk.r_out - 2.0, 4.0), nt))
    return wheels


def find_belts(instances, scope, gears: Gears) -> list:
    """Chains and treads as couplings: every pair of toothed wheels (gears, sprockets) that one loop of links
    runs round turns rim for rim. A loop is links standing within a link's length of each other; a wheel is on
    it when at least three links lie on its pitch circle."""
    an = gears.an
    links = [k for k, i in enumerate(instances) if i.role in ("part", "chain", "flex") and an.kind_of(i, scope).kind == "chain"]
    if len(links) < 8:
        return []
    from scipy.spatial import cKDTree
    P = np.array([instances[k].m[:3, 3] for k in links])
    tree = cKDTree(P)
    from .connect import DSU
    d = DSU(len(links))
    for i, j in tree.query_pairs(34.0):
        d.union(i, j)
    loops = {}
    for i in range(len(links)):
        loops.setdefault(d.find(i), []).append(i)
    wheels = belt_wheels(instances, scope, gears)
    out = []
    for idx in loops.values():
        if len(idx) < 8:
            continue
        L = P[idx]
        on = []
        for k, o, u, r, n in wheels:
            v = L - o
            s = v @ u
            rad = np.linalg.norm(v - np.outer(s, u), axis=1)
            if int(((np.abs(s) <= 16.0) & (np.abs(rad - r) <= 8.0)).sum()) >= 3:
                on.append((k, o, u, r, n))
        for b in on[1:]:
            a = on[0]
            if abs(float(a[2] @ b[2])) < 0.99:
                continue
            dd = b[1] - a[1]
            if float(np.linalg.norm(dd - a[2] * float(dd @ a[2]))) < 4.0:
                continue                    # side by side on one axle under one wide tread: one wheel
            out.append(Mesh(a[0], b[0], "belt", "belt", a[4], b[4], a[1], a[2], b[1], b[2], ra=a[3], rb=b[3]))
    return out


def find_meshes(instances, scope, gears: Gears):
    """(meshes, near misses) among the toothed parts of a model. A near miss is (a, b, what is off)."""
    items = []
    for k, ins in enumerate(instances):
        if ins.role != "part":
            continue
        g = gears.of(ins, scope)
        if g is None:
            continue
        R, t = ins.m[:3, :3], ins.m[:3, 3]
        u = _unit(R @ g.axis)
        o = R @ g.center + t
        if g.kind == "rack":
            reach = g.half + 8.0
            items.append(dict(k=k, g=g, o=o, u=u, n=_unit(R @ g.normal), reach=reach))
        else:
            reach = max(max(abs(r.s0), abs(r.s1)) + r.r_tip for r in g.rings)
            items.append(dict(k=k, g=g, o=o, u=u, reach=reach))
    meshes, near = [], []
    for i in range(len(items)):
        A = items[i]
        for j in range(i + 1, len(items)):
            B = items[j]
            if np.linalg.norm(A["o"] - B["o"]) > A["reach"] + B["reach"] + 4.0:
                continue
            m, nm = _pair(A, B)
            if m is not None:
                meshes.append(m)
            elif nm:
                near.append((A["k"], B["k"], nm))
    try:
        meshes += find_belts(instances, scope, gears)
    except Exception:
        pass
    return meshes, near
