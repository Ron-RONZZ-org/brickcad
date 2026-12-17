"""Will it hold together: a built model's sturdiness, at any size - a figure, a house, a campus of 375,000 parts.

Every place where a part of the model is held to the rest by studs alone is weighed: each course of a wall or a
tower with all that stands on it, what overhangs, what hangs below, what is fixed on its side, and each piece on the
table. For each:

- `safety`: how many times its own weight the studs there hold before the seam opens (an overhang turns about the
  outer edge of the studs under it, a thing that hangs pulls them straight out, a thing on one stud turns on it).
  Below 1 it comes apart as it stands.
- `push_n`: the force sideways at its top (or its foot, for what hangs) that opens the seam - newtons; 1 N is the
  weight of 100 g, a light touch about 0.5 N.
- `tilt_deg`: how far the model can be tilted (carried, a table knocked) before the seam opens.

A piece standing loose on the table is weighed the same way, tipping over the edge of its feet. A stud holds by
physics.CLUTCH_PER_STUD (2.68 N, calibrated so StableLego's stairs of 2x4 bricks hold at 19 steps and break at
20), each stud with its distance from the edge the part turns about. Joints other than studs - pins, axles, clips,
hinges, balls, a tyre on its rim - are taken as holding: a model of bricks comes apart at its studs. Masses are
from the parts' shapes (ABS, 1.05 g/cm3).

What slides though no seam opens is `slides` (slide.py, round 38): a shaft nothing stops in its round holes, its
weight against friction (0.4, plastic on plastic) - out as it stands, carried tilted, or only turned over; a piece
joined to nothing that rests on another - the push or the tilt that slides it away, or on wheels rolls it away. Each
that comes out as it stands is a place that falls apart; each a bump or a light touch moves is graded as the rest.

The seams are found in one sweep down the model and one up it: parts are joined to what they are joined to as the
sweep passes them, so each structure is weighed at each course - a tower at every level of it - in about the time
it takes to read its joints (round 36).
"""
from __future__ import annotations

import collections
import math
import time

import numpy as np

from .physics import CLUTCH_PER_STUD, G, part_mass
from .slide import ROLL_WHAT, SHAFT_WHAT, SLIDE_WHAT, WHATS as SLIDE_WHATS

STUD_R = 6.0                 # LDU: a stud's radius - the edge an overhang turns about lies this far out
LDU_CM = 0.04
FLOOR_TOL = 1.0              # LDU: parts this near the model's lowest point stand on the table
MIN_G = 5.0                  # g: lighter things are not weighed (a plate on one stud holds 400 times its weight)
WORTH_G = 20.0               # g: what is weighed for pushes and tilts too (lighter: a flower, a lamp's head)
STRUCT_G = 100.0             # g: a structure (a roof, a storey, a tower); lighter, a detail (a chimney, a tree)
TOUCH_N, POKE_N = 0.5, 2.0   # a light touch; a deliberate poke
BUMP_DEG, CARRY_DEG = 5.0, 15.0
KEEP = 3.0                   # seams that hold less than this many times their weight are listed
TURN_HOLD = CLUTCH_PER_STUD * STUD_R      # N*LDU: what holds a part from turning on its one stud
DIRS = 16
MANY_UNITS = 600             # a scene placing more units than this is told by place, not by unit

_U = np.array([[math.cos(2 * math.pi * i / DIRS), 0.0, math.sin(2 * math.pi * i / DIRS)] for i in range(DIRS)])
_Y = np.array([0.0, 1.0, 0.0])                      # down (LDraw)

GRADES = ("sturdy", "holds", "fragile", "falls apart")
# joints that never let their parts slide along their axis (Joint.kind): a bar in a clip grips, a ball turns, a
# tyre sits on its rim - kinematics.joint_freedom asks the rest
_HOLD_ALONG = ("stud", "ball", "gear", "track", "tread", "bar", "clip", "hinge", "fixed", "contact", "glass", "tyre",
               "chain", "fgr", "clp")


def mass_com(flat) -> tuple:
    """(grams, centre of mass in the part's own frame) of a part's shape - kept with the shape."""
    got = flat.__dict__.get("_mass_com")
    if got is None:
        m = part_mass(flat)
        lo, hi = flat.bbox()
        com = (lo + hi) / 2.0
        if len(flat.tris):
            t = flat.tris[flat.tri_ok] if flat.tri_ok.any() else flat.tris
            v6 = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2]))
            V = float(v6.sum())
            if abs(V) > 1e-6:
                c = ((t[:, 0] + t[:, 1] + t[:, 2]) * v6[:, None]).sum(0) / (4.0 * V)
                if np.all(c >= lo - 0.5) and np.all(c <= hi + 0.5):
                    com = c
        got = flat.__dict__["_mass_com"] = (float(m), np.asarray(com, float))
    return got


def _parts(insts, scope):
    """The solid parts as arrays: mass (g), centre of mass, box - a kind of part at a time."""
    n = len(insts)
    solid = np.array([i.role in ("part", "chain") for i in insts], bool)
    mass, com = np.zeros(n), np.zeros((n, 3))
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    by: dict = {}
    for k in np.nonzero(solid)[0].tolist():
        by.setdefault(insts[k].part, []).append(k)
    for part, ks in by.items():
        f = scope.flat(part)
        ks = np.asarray(ks)
        M = np.stack([insts[k].m for k in ks]).astype(float)
        R, t = M[:, :3, :3], M[:, :3, 3]
        if f is None or not (len(f.tris) or len(f.lines)):
            com[ks] = lo[ks] = hi[ks] = t
            continue
        m, c = mass_com(f)
        mass[ks] = m * np.abs(np.linalg.det(R))
        com[ks] = np.einsum("nij,j->ni", R, c) + t
        blo, bhi = f.bbox()
        cn = np.array([[x, y, z] for x in (blo[0], bhi[0]) for y in (blo[1], bhi[1]) for z in (blo[2], bhi[2])])
        w = np.einsum("nij,cj->nci", R, cn) + t[:, None, :]
        lo[ks], hi[ks] = w.min(1), w.max(1)
    return solid, mass, com, lo, hi


def _joints(rep, solid, slid=None, gearpos=None):
    """The joints that hold (as check() counts pieces) between two solid parts: a, b (a the male side), stud?,
    point, axis (the way b comes off a).
    slid: a list given (place in rep.joints, place in these arrays) of each joint that may let its parts slide
    along its axis (an axle, a pin: slide.py asks kinematics.joint_freedom which do); gearpos: given the places
    of the gears' meshes in these arrays (a mesh holds nothing along a shaft)."""
    from .analysis import joint_holds
    a, b, stud, P, A = [], [], [], [], []
    for i, j in enumerate(rep.joints):
        if j.kind == "align" or j.a == j.b or not (solid[j.a] and solid[j.b]) or not joint_holds(j):
            continue
        st = j.kind == "stud" and j.axis is not None and j.point is not None
        if slid is not None and not st and j.slide and not j.lock and j.axis is not None and \
                j.kind not in _HOLD_ALONG:
            slid.append((i, len(a)))
        if gearpos is not None and j.kind == "gear":
            gearpos.append(len(a))
        ax = np.asarray(j.axis, float) if j.axis is not None else -_Y
        nn = float(np.linalg.norm(ax))
        a.append(j.a); b.append(j.b); stud.append(st)
        P.append(np.asarray(j.point, float) if j.point is not None else np.zeros(3))
        A.append(ax / nn if nn > 1e-9 else -_Y)
    if not a:
        z = np.zeros((0, 3))
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, bool), z, z
    return np.array(a, np.int64), np.array(b, np.int64), np.array(stud, bool), np.array(P), np.array(A)


def _cells(ix, x0, x1, z0, z1, b0, b1, cell, band):
    """(key, part) for each cell of a plan grid (and band of heights) each box covers."""
    cx0, cx1 = np.floor(x0 / cell).astype(np.int64), np.floor(x1 / cell).astype(np.int64)
    cz0, cz1 = np.floor(z0 / cell).astype(np.int64), np.floor(z1 / cell).astype(np.int64)
    B0, B1 = np.floor(b0 / band).astype(np.int64), np.floor(b1 / band).astype(np.int64)
    nx, nz, nb = cx1 - cx0 + 1, cz1 - cz0 + 1, B1 - B0 + 1
    cnt = nx * nz * nb
    tot = int(cnt.sum())
    first = np.cumsum(cnt) - cnt
    loc = np.arange(tot) - np.repeat(first, cnt)
    nzb, nb_ = np.repeat(nz * nb, cnt), np.repeat(nb, cnt)
    X = np.repeat(cx0, cnt) + loc // nzb
    Z = np.repeat(cz0, cnt) + (loc % nzb) // nb_
    Bn = np.repeat(B0, cnt) + loc % nb_
    off = 1 << 20
    return ((X + off) << 42) | ((Z + off) << 21) | (Bn + off), np.repeat(ix, cnt)


def rests(sol, lo, hi, ja, jb, cell=40.0, band=8.0, deep=None, deep_ldu=10.0):
    """Where a part rests on another it is not joined to: its bottom on the other's top (on its face, or among its
    studs), their plans overlapping by 4 LDU and more. (p, q, rect): p rests on q over rect = (x0, z0, x1, z1, y).
    `deep`: the parts (a mask) a part may rest in up to `deep_ldu` below their tops - a train's track, its wheels'
    flanges 8 LDU below the rails' tops (a freight train on its oval "stood on nothing", round 37)."""
    p_, q_, rect = _rests(sol, lo, hi, ja, jb, cell, band)
    if deep is None or not np.any(deep[sol]):
        return p_, q_, rect
    p2, q2, _r2 = _rests(sol, lo, hi, ja, jb, cell, band, deep=deep, deep_ldu=deep_ldu)
    if not len(p2):
        return p_, q_, rect
    n = len(lo)
    code = np.unique(np.concatenate([p_ * n + q_, p2 * n + q2]))
    p_, q_ = code // n, code % n
    rect = np.stack([np.maximum(lo[p_, 0], lo[q_, 0]), np.maximum(lo[p_, 2], lo[q_, 2]),
                     np.minimum(hi[p_, 0], hi[q_, 0]), np.minimum(hi[p_, 2], hi[q_, 2]), hi[p_, 1]], 1)
    return p_, q_, rect


def _rests(sol, lo, hi, ja, jb, cell=40.0, band=8.0, deep=None, deep_ldu=10.0):
    """rests(): with `deep`, only the parts resting in those (deep_ldu below their tops)."""
    n = len(lo)
    fin = sol[np.isfinite(lo[sol]).all(1) & np.isfinite(hi[sol]).all(1)]
    fin = fin[(hi[fin, 0] - lo[fin, 0] >= 4) & (hi[fin, 2] - lo[fin, 2] >= 4)]
    if not len(fin):
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 5))
    tops = fin if deep is None else fin[deep[fin]]
    if not len(tops):
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 5))
    into = 5.5 if deep is None else float(deep_ldu)      # (how far a part's bottom may be below the top it is on)
    tk, tq = _cells(tops, lo[tops, 0] + 2, hi[tops, 0] - 2, lo[tops, 2] + 2, hi[tops, 2] - 2,
                    lo[tops, 1], lo[tops, 1], cell, band)
    o = np.argsort(tk, kind="stable")
    tk, tq = tk[o], tq[o]
    P_, Q_ = [], []
    step = max(1, len(fin) // 8 + 1)
    for s0 in range(0, len(fin), step):
        f = fin[s0:s0 + step]
        fk, fp = _cells(f, lo[f, 0] + 2, hi[f, 0] - 2, lo[f, 2] + 2, hi[f, 2] - 2, hi[f, 1] - into, hi[f, 1] + 1.5,
                        cell, band)
        a = np.searchsorted(tk, fk, "left")
        b = np.searchsorted(tk, fk, "right")
        cnt = b - a
        if not cnt.sum():
            continue
        pp = np.repeat(fp, cnt)
        first = np.cumsum(cnt) - cnt
        qq = tq[np.repeat(a, cnt) + (np.arange(int(cnt.sum())) - np.repeat(first, cnt))]
        m = (pp != qq) & (hi[pp, 1] >= lo[qq, 1] - 1.5) & (hi[pp, 1] <= lo[qq, 1] + into) & (lo[pp, 1] < lo[qq, 1] - 1.0) \
            & (np.minimum(hi[pp, 0], hi[qq, 0]) - np.maximum(lo[pp, 0], lo[qq, 0]) >= 4) \
            & (np.minimum(hi[pp, 2], hi[qq, 2]) - np.maximum(lo[pp, 2], lo[qq, 2]) >= 4)
        code = np.unique(pp[m] * n + qq[m])
        P_.append(code // n); Q_.append(code % n)
    if not P_:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 5))
    p_, q_ = np.concatenate(P_), np.concatenate(Q_)
    code = np.unique(p_ * n + q_)
    if len(ja):
        joined = np.concatenate([ja * n + jb, jb * n + ja])
        code = code[~np.isin(code, joined)]
    p_, q_ = code // n, code % n
    rect = np.stack([np.maximum(lo[p_, 0], lo[q_, 0]), np.maximum(lo[p_, 2], lo[q_, 2]),
                     np.minimum(hi[p_, 0], hi[q_, 0]), np.minimum(hi[p_, 2], hi[q_, 2]), hi[p_, 1]], 1)
    return p_, q_, rect


class _Sweep:
    """Parts added in an order and joined to those added before them that they are joined to: each structure's
    weight, centre of mass, top, bottom and plan box summed up as it grows, whether it stands on the table, and
    the joints that hold it to what is not yet added (`pend`; merged smaller into larger)."""

    def __init__(self, mass, com, lo, hi, ja, jb, ground, cp=None):
        n = len(mass)
        # where each part rests on another it is not joined to (ids into the rests() arrays), kept with its
        # structure like the joints that hold it
        self.pendc: list = [None] * n
        if cp is not None and len(cp):
            oc = np.argsort(cp, kind="stable")
            self.cid = oc.tolist()
            self.cstart = np.searchsorted(cp[oc], np.arange(n + 1)).tolist()
        else:
            self.cid, self.cstart = [], [0] * (n + 1)
        self.par = list(range(n))
        self.m = mass.tolist()
        mc = com * mass[:, None]
        self.mx, self.my, self.mz = mc[:, 0].tolist(), mc[:, 1].tolist(), mc[:, 2].tolist()
        self.top, self.bot = lo[:, 1].tolist(), hi[:, 1].tolist()
        self.x0, self.x1 = lo[:, 0].tolist(), hi[:, 0].tolist()
        self.z0, self.z1 = lo[:, 2].tolist(), hi[:, 2].tolist()
        self.ground = ground.tolist()
        self.n = [1] * n
        self.pend: list = [None] * n
        self._added = bytearray(n)
        self.added = np.frombuffer(self._added, np.uint8)
        self.ja, self.jb = ja.tolist(), jb.tolist()
        ends = np.concatenate([ja, jb])
        eid = np.concatenate([np.arange(len(ja)), np.arange(len(ja))])
        o = np.argsort(ends, kind="stable")
        self.eid = eid[o].tolist()
        self.start = np.searchsorted(ends[o], np.arange(n + 1)).tolist()

    def find(self, x):
        par = self.par
        r = x
        while par[r] != r:
            r = par[r]
        while par[x] != r:
            par[x], x = r, par[x]
        return r

    def _union(self, x, y):
        if x == y:
            return x
        if len(self.pend[x]) < len(self.pend[y]):
            x, y = y, x
        self.par[y] = x
        self.pend[x] |= self.pend[y]
        self.pend[y] = None
        cx, cy = self.pendc[x], self.pendc[y]
        if cy:
            if cx is None:
                self.pendc[x] = cy
            elif len(cx) >= len(cy):
                cx += cy
            else:
                cy += cx
                self.pendc[x] = cy
        self.pendc[y] = None
        self.m[x] += self.m[y]
        self.mx[x] += self.mx[y]; self.my[x] += self.my[y]; self.mz[x] += self.mz[y]
        if self.top[y] < self.top[x]: self.top[x] = self.top[y]
        if self.bot[y] > self.bot[x]: self.bot[x] = self.bot[y]
        if self.x0[y] < self.x0[x]: self.x0[x] = self.x0[y]
        if self.x1[y] > self.x1[x]: self.x1[x] = self.x1[y]
        if self.z0[y] < self.z0[x]: self.z0[x] = self.z0[y]
        if self.z1[y] > self.z1[x]: self.z1[x] = self.z1[y]
        self.ground[x] = self.ground[x] or self.ground[y]
        self.n[x] += self.n[y]
        return x

    def add(self, p):
        self._added[p] = 1
        self.pend[p] = set()
        cs = self.cid[self.cstart[p]:self.cstart[p + 1]]
        self.pendc[p] = cs if cs else None
        r = p
        ja, jb = self.ja, self.jb
        for e in self.eid[self.start[p]:self.start[p + 1]]:
            q = jb[e] if ja[e] == p else ja[e]
            if q == p:
                continue
            if self._added[q]:
                rq = self.find(q)
                self.pend[rq].discard(e)
                r = self._union(r, rq)
            else:
                self.pend[r].add(e)
        return r

    def com(self, r):
        m = max(self.m[r], 1e-12)
        return np.array([self.mx[r] / m, self.my[r] / m, self.mz[r] / m])


def _tilt(W, d, h, R):
    """The least tilt (degrees) at which W (d cos t + h sin t) reaches R - 90 when it never does."""
    rr = math.hypot(W * h, W * d)
    if rr <= R:
        return 90.0
    if W * d >= R:
        return 0.0
    ph = math.atan2(d, h)
    return min(90.0, max(0.0, math.degrees(math.asin(max(-1.0, min(1.0, R / rr))) - ph)))


def weigh(c, W, top_y, bot_y, P, D, T=CLUTCH_PER_STUD, C=None):
    """How a rigid body - weight W (N) at c, from top_y to bot_y - held by studs at P, each coming out along D
    (unit: the way the body comes off it), each holding T newtons, comes off in its weakest way:
    (safety, push_n, tilt_deg, how); safety = what the studs hold / what its weight asks of them (inf: nothing).
    C: the corners of where it rests on parts it is not joined to - they bear it and hold nothing.

    The ways looked at: turning over a level line at the outer edge of the studs it stands on (an overhang), of
    those it hangs from, or of those on its side (it leans off a wall), towards each of 16 directions and towards
    its centre of mass - the studs pulled out as it turns, each by its distance from that line, and none pushed in
    or sideways (a stud holds sideways: a turn that moves one so is not a way it comes off); straight off, when it
    hangs; turning on its stud, when one stud on its side holds it."""
    K = len(P)
    best_s, best_f, best_t, how = math.inf, math.inf, 90.0, ""
    if not K:
        return best_s, best_f, best_t, how
    nC = 0 if C is None else len(C)
    if np.all(D[:, 1] > 0.9) and not nC:             # straight off downwards: every stud pulled out at once
        s_ = T * K / max(W, 1e-12)
        if s_ < best_s:
            best_s, how = s_, "hangs on its studs"
    if np.ptp(P, axis=0).max() < 1.0 and abs(float(D[0, 1])) < 0.9 and not nC:
        a = D[0] / np.linalg.norm(D[0])              # one stud on its side: it turns on it
        tq = W * abs(float(np.cross(c - P[0], _Y) @ a))
        if tq > 1e-12 and TURN_HOLD / tq < best_s:
            best_s, how = TURN_HOLD / tq, "turns on its one stud"
    g = c - P.mean(0)
    g[1] = 0.0
    ng = float(np.hypot(g[0], g[2]))
    U = np.vstack([_U, g / ng]) if ng > 1e-6 else _U
    nU = len(U)
    if nC:
        P = np.vstack([P, C])
        D = np.vstack([D, np.tile(-_Y, (nC, 1))])
    Dy = D[:, 1]
    up, down = Dy < -0.7, Dy > 0.7
    side = ~(up | down)
    stud = np.arange(len(P)) < K
    Pu = P @ U.T                                     # (K + nC, nU)
    DU = D @ U.T
    Py = P[:, 1]
    cand = []                                        # (direction, alpha: the line's place along it, beta: its height)
    if up.any():
        ext = np.where(up[:, None], Pu + np.where(stud, STUD_R, 0.0)[:, None], -np.inf)
        k = ext.argmax(0)
        cand += [(i, ext[k[i], i], Py[k[i]], "overhangs") for i in range(nU)]
    if (down & stud).any():
        k = np.where((down & stud)[:, None], Pu, np.inf).argmin(0)
        cand += [(i, Pu[k[i], i] - STUD_R, Py[k[i]], "hangs on its studs") for i in range(nU)]
    if (side & stud).any():
        for i in range(nU):
            out = side & stud & (DU[:, i] > 0.7)
            if out.any():
                cand.append((i, float(Pu[out, i].max()), float(Py[out].max()) + STUD_R, "leans off its side"))
            inn = side & stud & (DU[:, i] < -0.7)
            if inn.any():
                cand.append((i, float(Pu[inn, i].min()), float(Py[inn].min()) - STUD_R, "leans off its side"))
    if not cand:
        return best_s, best_f, best_t, how
    ii = np.array([c_[0] for c_ in cand])
    al = np.array([c_[1] for c_ in cand], float)
    be = np.array([c_[2] for c_ in cand], float)
    du_ = Pu[:, ii] - al                             # (K, C): each stud's place along the direction from the line
    dy_ = Py[:, None] - be
    s = du_ * Dy[:, None] - dy_ * DU[:, ii]          # each stud's way out per unit of turn (+: pulled out)
    vv = du_ * du_ + dy_ * dy_
    lat2 = np.maximum(vv[:K] - s[:K] * s[:K], 0.0)  # (a stud holds sideways; where it only rests, it may slide)
    ok = np.all(s >= -0.5, axis=0) & np.all((lat2 <= 1.0) | (lat2 <= 0.25 * vv[:K]), axis=0)
    if not ok.any():
        return best_s, best_f, best_t, how
    R = T * np.maximum(s[:K], 0.0).sum(0)            # N*LDU
    d = (U @ c)[ii] - al                             # its centre of mass beyond the line (+: its weight turns it)
    h = np.abs(be - c[1])
    ht = np.maximum(be - top_y, bot_y - be)
    for j in np.nonzero(ok)[0].tolist():
        Gw = W * d[j]
        if Gw > 1e-12 and R[j] / Gw < best_s:
            best_s, how = R[j] / Gw, cand[j][3]
        if ht[j] > 1e-6 and R[j] - Gw > 0:
            best_f = min(best_f, (R[j] - Gw) / ht[j])
        best_t = min(best_t, _tilt(W, d[j], h[j], R[j]))
    if not how:
        how = cand[int(np.nonzero(ok)[0][0])][3]
        if how == "overhangs":
            # its weight is over its studs: pushed, it tips about their edge - a straight tower on 12 studs was
            # said to overhang (round 37's Architecture trial)
            how = "tips over on its studs"
    return best_s, best_f, best_t, how


def _on_table(c, W, top_y, floor_y, S):
    """A piece standing loose on the table, its feet at S (points): (safety, push_n, tilt_deg, how) as weigh()."""
    g = c - S.mean(0)
    g[1] = 0.0
    ng = float(np.hypot(g[0], g[2]))
    U = np.vstack([_U, g / ng]) if ng > 1e-6 else _U
    d = U @ c - (S @ U.T).max(0)
    if (d > 1e-6).any():
        return 0.0, 0.0, 0.0, "its weight is beyond its feet"
    dm = float((-d).min())
    return (math.inf, W * dm / max(floor_y - top_y, 1e-6), math.degrees(math.atan2(dm, max(floor_y - float(c[1]), 1e-6))),
            "tips over on the table")


def _grade(safety, push, tilt, mass) -> int:
    """0 sturdy, 1 holds, 2 fragile, 3 falls apart. Under its own weight, anything; pushed or tilted, a structure
    (a detail a poke knocks off - a chimney, a tree - leaves the model holding, and is listed)."""
    if safety < 1.0:
        return 3
    if safety < 1.5:
        return 2
    if mass >= STRUCT_G and (push < TOUCH_N or tilt < BUMP_DEG):
        return 2
    if safety < KEEP or (mass >= WORTH_G and (push < POKE_N or tilt < CARRY_DEG)):
        return 1
    return 0


def _why(f) -> str:
    """What gives a place its grade (found's row: grade, safety, push, tilt, record)."""
    g_, sf, pu, ti, rec = f
    if rec.get("what") in SLIDE_WHATS and rec.get("_why"):
        return rec["_why"]
    big = rec.get("size") == "structure"
    if sf < 1.0:
        return f"it comes apart under its own weight (it holds {sf:.2f} times it)"
    if g_ >= 2 and sf < 1.5:
        return f"it holds only {sf:.2f} times its own weight"
    # (a piece on the table tips over: nothing in it opens - a bouquet "fragile" as "a light touch opens it",
    # the word a seam that opens is given; round 37's Botanicals trial)
    does_ = "tips it over" if rec.get("what") == "piece on the table" else "opens it"
    if g_ >= 2 and big and pu < TOUCH_N:
        return f"a light touch {does_}: {pu:.2f} N at its top"
    if g_ >= 2 and big and ti < BUMP_DEG:
        return f"a bump {does_}: tilted {ti:.1f} degrees"
    if sf < KEEP:
        return f"it holds {sf:.2f} times its own weight (under {KEEP:g})"
    if pu < POKE_N:
        return f"a poke {does_}: {pu:.2f} N at its top"
    return f"carried tilted {ti:.1f} degrees it {'tips over' if does_ == 'tips it over' else 'opens'}"


FIX = {
    "overhangs": "hold it further out: a support under its far end, or a plate or brick across the seam on more "
                 "studs further from the edge it turns about (each stud holds by its distance from that edge)",
    "hangs on its studs": "hang it on more studs, or join it to what is beside it as well",
    "turns on its one stud": "fix it with two studs (a 1x2 plate or bracket, not a 1x1)",
    "leans off its side": "more studs on its side, further up - or rest its foot on what is below it",
    "tips over on the table": "widen its foot, or fix it to its baseplate or to the piece beside it",
    "tips over on its studs": "a push at its top tips it about the edge of the studs that hold it: more studs "
                              "across that seam and further apart (a wider foot), or tie it to what is beside it",
    "its weight is beyond its feet": "its weight is not over its feet: move them under it, or fix it to a baseplate",
    "push": "a light push at its top opens the seam under it: more studs across that seam, a wider base, or a "
            "plate across the joint tying it to its neighbours",
    SHAFT_WHAT: "a bush or a stop on the shaft up against its hole (or a part fixed on its end), or a hole that grips "
                "it: an axle hole, a friction pin",
    SLIDE_WHAT: "join it to what it rests on (a stud, a jumper, a pin), or stop it with a tile's edge, a curb or a "
                "wall round it; meant to lift off, mark it loose_on_purpose",
    ROLL_WHAT: "stand its wheels among studs or against a stop, or join it to what it rests on; meant to drive off, "
               "mark it loose_on_purpose",
}


def _units(s, mname, owners):
    """Each instance's unit - the submodel the model places it in (inside one that is nearly all the model, its
    own submodels; None: a part the model places itself) - and a name for each."""
    mdl = s.models[mname]
    name_of = {r.id: r.name for r in mdl.refs}
    top = [o.split(".", 1)[0] if "." in o else None for o in owners]
    if owners:
        big, nb = collections.Counter(top).most_common(1)[0]
        sub = s.models.get(name_of.get(big, "")) if big is not None else None
        if sub is not None and nb >= 0.6 * len(owners) and len(sub.refs) > 1:
            for r in sub.refs:
                name_of[f"{big}.{r.id}"] = r.name
            top = [(".".join(o.split(".", 2)[:2]) if o.count(".") >= 2 else big) if t == big else t
                   for o, t in zip(owners, top)]
    return top, name_of


class _Places:
    """The places found, kept once each: a structure weighed course after course is one place (its worst)."""
    CELL = 160.0

    def __init__(self):
        self.kept, self.cells, self.big = [], collections.defaultdict(list), []

    def _span(self, bx):
        a = [int(math.floor(bx[0][d] / self.CELL)) for d in (0, 2)]
        b = [int(math.floor(bx[1][d] / self.CELL)) for d in (0, 2)]
        return a, b, (b[0] - a[0] + 1) * (b[1] - a[1] + 1)

    def add(self, f) -> bool:
        bx = f[4]["box"]
        a, b, n_ = self._span(bx)
        if n_ > 64:
            near = range(len(self.kept))
        else:
            near = set(self.big)
            for x in range(a[0], b[0] + 1):
                for z in range(a[1], b[1] + 1):
                    near.update(self.cells.get((x, z), ()))
        for i in near:
            g = self.kept[i][4]
            if g["what"] == f[4]["what"] and _same_place(bx, g["box"]):
                return False
        i = len(self.kept)
        self.kept.append(f)
        if n_ > 64:
            self.big.append(i)
        else:
            for x in range(a[0], b[0] + 1):
                for z in range(a[1], b[1] + 1):
                    self.cells[(x, z)].append(i)
        return True


def _same_place(b1, b2):
    ox = min(b1[1][0], b2[1][0]) - max(b1[0][0], b2[0][0])
    oz = min(b1[1][2], b2[1][2]) - max(b1[0][2], b2[0][2])
    if ox < 0 or oz < 0:
        return False
    a1 = max((b1[1][0] - b1[0][0]) * (b1[1][2] - b1[0][2]), 1.0)
    a2 = max((b2[1][0] - b2[0][0]) * (b2[1][2] - b2[0][2]), 1.0)
    return max(ox, 1.0) * max(oz, 1.0) >= 0.5 * min(a1, a2)


def _places(sel, key):
    p = _Places()
    for f in sorted(sel, key=key):
        p.add(f)
    return p.kept


def _track_mask(s, insts):
    """Which parts are a train's track (a joint of the track's own, or a rail rolling stock rides on): what a train
    stands in, its wheels' flanges below the rails' tops."""
    cache = {}
    scope = s.doc().scope
    out = np.zeros(len(insts), bool)
    for k, i_ in enumerate(insts):
        nm = i_.part
        if nm not in cache:
            try:
                cache[nm] = any(str(getattr(c, "group", "") or "").lower() in ("traintrk", "trainrail")
                                for c in s.an.cdb.of(nm, scope))
            except Exception:
                cache[nm] = False
        out[k] = cache[nm]
    return out if out.any() else None


def sturdiness(s, model: str | None = None, top: int = 8) -> dict:
    """The model's sturdiness: what comes apart under its own weight, the weakest places, what a push or a tilt
    opens first, each piece on the table, a grade - for the model and for each of its units."""
    t0 = time.time()
    mname = s._model_name(model) if model else s.main
    insts, owners, rep = s._report(mname, True)
    t_check = time.time() - t0
    solid, mass, com, lo, hi = _parts(insts, s.doc().scope)
    sol = np.nonzero(solid)[0]
    if not len(sol):
        return dict(error="no parts to weigh")
    slid, gearpos = [], []
    ja, jb, stud, JP, JA = _joints(rep, solid, slid, gearpos)
    cp, cq, crect = rests(sol, lo, hi, ja, jb, deep=_track_mask(s, insts))
    floor = float(hi[sol, 1].max())
    # each piece (parts joined to one another) stands on its own lowest parts - on the table, on another piece, or
    # (a scene laid out at several heights: blocks of a campus on a hillside) on a riser of its own
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n_ = len(insts)
    if len(ja):
        lab = connected_components(coo_matrix((np.ones(len(ja)), (ja, jb)), shape=(n_, n_)), directed=False)[1]
    else:
        lab = np.arange(n_)
    pf = np.full(int(lab.max()) + 1, -np.inf)
    np.maximum.at(pf, lab[sol], hi[sol, 1])
    floor_of = pf[lab]
    on_floor = solid & (hi[:, 1] >= floor_of - FLOOR_TOL)
    unit_of, uname = _units(s, mname, owners)
    n_units = len(set(unit_of[k] for k in sol.tolist()) - {None})
    by_unit = 2 <= n_units <= MANY_UNITS

    def unit_name(u_):
        if not by_unit:
            return None
        return f"{uname.get(u_, u_)} ({u_})" if u_ is not None else "(placed in the model itself)"

    found = []                                     # (grade, safety, push, tilt, record)
    n_seams = [0]
    lows = [math.inf, math.inf, 90.0]              # the least safety, push and tilt of all that is weighed

    def look(sw, r, level_y, what, hanging):
        m_ = sw.m[r]
        if m_ < MIN_G or sw.ground[r]:
            return
        pend = sw.pend[r]
        if not pend:
            return
        es = np.fromiter(pend, np.int64, len(pend))
        if not stud[es].all():
            return                                 # (held by a pin, an axle, a clip...: taken as holding)
        body_male = sw.added[ja[es]].astype(bool)
        D = np.where(body_male[:, None], -JA[es], JA[es])
        if hanging and not (D[:, 1] > 0.7).all():
            return                                 # (the sweep up looks at what hangs; the rest, the sweep down)
        rc = sw.pendc[r]
        C = None
        if rc:
            # where it rests on what it is not joined to: what hangs does not hang, what stands stands wider
            out_ = [c for c in rc if not sw._added[cq[c]] or sw.find(int(cq[c])) != r]
            if out_ and hanging:
                return
            if out_:
                R_ = crect[out_]
                C = np.concatenate([np.stack([R_[:, 0], R_[:, 4], R_[:, 1]], 1), np.stack([R_[:, 0], R_[:, 4], R_[:, 3]], 1),
                                    np.stack([R_[:, 2], R_[:, 4], R_[:, 1]], 1), np.stack([R_[:, 2], R_[:, 4], R_[:, 3]], 1)])
        n_seams[0] += 1
        W = m_ * 1e-3 * G
        c_ = sw.com(r)
        sf, pu, ti, how = weigh(c_, W, sw.top[r], sw.bot[r], JP[es], D, C=C)
        worth = m_ >= WORTH_G
        if not worth:
            pu, ti = math.inf, 90.0
        lows[0], lows[1], lows[2] = min(lows[0], sf), min(lows[1], pu), min(lows[2], ti)
        g_ = _grade(sf, pu, ti, m_)
        if not g_:
            return
        body = sorted(set(np.where(body_male, ja[es], jb[es]).tolist()))
        base = sorted(set(np.where(body_male, jb[es], ja[es]).tolist()))
        u_ = collections.Counter(unit_of[k] for k in body).most_common(1)[0][0]
        found.append((g_, sf, pu, ti, dict(
            what=what, how=how, size="structure" if m_ >= STRUCT_G else "detail", parts=int(sw.n[r]),
            mass_g=round(float(m_), 1), studs=int(len(es)),
            safety=None if math.isinf(sf) else round(float(sf), 2),
            push_n=None if math.isinf(pu) else round(float(pu), 2), tilt_deg=round(float(ti), 1),
            seam_height_cm=round((floor_of[body[0]] - level_y) * LDU_CM, 1),
            top_height_cm=round((floor_of[body[0]] - float(sw.top[r])) * LDU_CM, 1),
            at=[round(float(c_[0]), 1), round(float(level_y), 1), round(float(c_[2]), 1)],
            box=[[round(sw.x0[r], 1), round(sw.top[r], 1), round(sw.z0[r], 1)],
                 [round(sw.x1[r], 1), round(sw.bot[r], 1), round(sw.z1[r], 1)]],
            held=[owners[k] for k in body[:6]] + (["..."] if len(body) > 6 else []),
            on=[owners[k] for k in base[:6]] + (["..."] if len(base) > 6 else []),
            unit=unit_name(u_), _unit=u_)))

    def sweep(order, level_of, what, hanging):
        sw = _Sweep(mass, com, lo, hi, ja, jb, on_floor, cp)
        lv = np.round(level_of[order], 1)
        for g in np.split(order, np.nonzero(np.diff(lv))[0] + 1):
            touched = {sw.add(p) for p in g.tolist()}
            level_y = float(level_of[g[0]])
            for r in {sw.find(x) for x in touched}:
                look(sw, r, level_y, what, hanging)
        return sw

    # down the model: what stands on each seam (parts in order of their bottoms, the highest first)
    sw = sweep(sol[np.argsort(hi[sol, 1], kind="stable")], hi[:, 1], "stands on a seam", False)
    # up the model: what hangs below a seam (in order of their tops, the lowest first)
    sweep(sol[np.argsort(-lo[sol, 1], kind="stable")], lo[:, 1], "hangs below a seam", True)
    # each piece on the table
    roots = collections.defaultdict(list)
    for k in sol.tolist():
        roots[sw.find(k)].append(k)
    pieces = []
    out_c = lab[cp] != lab[cq]                     # (where a piece rests on another)
    rests_on = collections.defaultdict(set)
    for a_, b_ in zip(cp[out_c].tolist(), cq[out_c].tolist()):
        rests_on[int(lab[a_])].add(b_)
    # a piece marked as meant to lie loose (loose_on_purpose: a car parked on the street) tips at a push as any
    # loose car does: said on its row, not taken into the grade (a fire station "fragile" only for its parked
    # engine and car, round 37)
    try:
        ok_ = s._loose_marks(mname)
    except Exception:
        ok_ = {}
    meant_ = lambda i_: any(i_ == j_ or i_.startswith(j_ + ".") for j_ in ok_)
    for r, ks in roots.items():
        ks = np.asarray(ks)
        fl = ks[on_floor[ks]]
        loose_ = bool(ok_) and s._meant_loose(ks.tolist(), insts, owners, meant_)
        m_ = float(mass[ks].sum())
        pfl = float(floor_of[ks[0]])
        u_ = collections.Counter(unit_of[k] for k in ks[:2000].tolist()).most_common(1)[0][0]
        under = rests_on.get(int(lab[ks[0]]))
        if pfl >= floor - FLOOR_TOL:
            on_ = "the table"
        elif under:
            on_ = "another piece: " + ", ".join(owners[q] for q in sorted(under)[:3])
        else:
            on_ = f"nothing: its foot is {round((floor - pfl) * LDU_CM, 1)} cm above the table"
        row = dict(parts=int(len(ks)), mass_g=round(m_, 1), on_the_table=on_ == "the table", stands_on=on_,
                   unit=unit_name(u_), at=[round(float(x), 1) for x in (lo[ks].min(0) + hi[ks].max(0)) / 2], _unit=u_)
        if len(fl) and m_ >= MIN_G:
            S = np.concatenate([np.stack([lo[fl, 0], hi[fl, 1], lo[fl, 2]], 1),
                                np.stack([lo[fl, 0], hi[fl, 1], hi[fl, 2]], 1),
                                np.stack([hi[fl, 0], hi[fl, 1], lo[fl, 2]], 1),
                                np.stack([hi[fl, 0], hi[fl, 1], hi[fl, 2]], 1)])
            c_ = (com[ks] * mass[ks, None]).sum(0) / max(m_, 1e-12)
            sf, pu, ti, how = _on_table(c_, m_ * 1e-3 * G, float(lo[ks, 1].min()), pfl, S)
            worth = m_ >= WORTH_G
            if not worth:
                pu, ti = (math.inf, 90.0) if sf >= 1 else (pu, ti)
            row.update(stands=bool(sf >= 1.0), push_n=None if math.isinf(pu) else round(pu, 2),
                       tilt_deg=round(ti, 1))
            if loose_:
                row["loose_on_purpose"] = True
                pieces.append(row)
                continue
            lows[0], lows[1], lows[2] = min(lows[0], sf), min(lows[1], pu), min(lows[2], ti)
            g_ = _grade(sf, pu, ti, m_)
            if g_:
                b0, b1 = lo[ks].min(0), hi[ks].max(0)
                found.append((g_, sf, pu, ti, dict(
                    what="piece on the table", how=how, size="structure" if m_ >= STRUCT_G else "detail",
                    parts=int(len(ks)), mass_g=round(m_, 1), studs=0,
                    safety=None if math.isinf(sf) else round(sf, 2), push_n=None if math.isinf(pu) else round(pu, 2),
                    tilt_deg=round(ti, 1), seam_height_cm=0.0, top_height_cm=round((pfl - float(b0[1])) * LDU_CM, 1),
                    at=[round(float(c_[0]), 1), round(pfl, 1), round(float(c_[2]), 1)],
                    box=[[round(float(x), 1) for x in b0], [round(float(x), 1) for x in b1]],
                    held=[owners[k] for k in fl[:6].tolist()] + (["..."] if len(fl) > 6 else []), on=[on_],
                    unit=row["unit"], _unit=u_)))
        pieces.append(row)
    pieces.sort(key=lambda x: -x["mass_g"])
    # what slides though no seam opens: shafts nothing stops in their holes, pieces joined to nothing that rest on
    # another - with their weight against friction (slide.py; round 38: the studs were weighed, and nothing said
    # whether anything could slide)
    t_w = time.time()
    from . import slide as _slide
    try:
        sl = _slide.look(s, insts, owners, rep, solid, mass, lo, hi, ja, jb, slid, gearpos, lab, cp, cq, floor,
                         floor_of, lambda ks_: bool(ok_) and s._meant_loose(list(ks_), insts, owners, meant_),
                         FLOOR_TOL)
    except Exception as e:
        sl = dict(error=f"{type(e).__name__}: {e}"[:200], shafts=[], resting=[])
    for row in sl.get("shafts", []) + sl.get("resting", []):
        ks = row.pop("_parts")
        g_, ti, pu = row.pop("_grade"), row.pop("_tilt"), row.pop("_push")
        what_, how_, on_, why_ = row.pop("_what"), row.pop("_how"), row.pop("_on"), row.pop("_why")
        u_ = collections.Counter(unit_of[k] for k in ks[:2000].tolist()).most_common(1)[0][0]
        if unit_name(u_):
            row["unit"] = unit_name(u_)
        if not g_:
            continue
        m_ = float(mass[ks].sum())
        sf = 0.0 if g_ >= 3 else math.inf
        pu_ = math.inf if pu is None else float(pu)
        lows[0], lows[1], lows[2] = min(lows[0], sf), min(lows[1], pu_), min(lows[2], ti)
        b0, b1 = lo[ks].min(0), hi[ks].max(0)
        c_ = (com[ks] * mass[ks, None]).sum(0) / max(m_, 1e-12)
        found.append((g_, sf, pu_, ti, dict(
            what=what_, how=how_, size="structure" if m_ >= STRUCT_G else "detail", parts=int(len(ks)),
            mass_g=round(m_, 1), studs=0, safety=0.0 if g_ >= 3 else None,
            push_n=None if pu is None else round(float(pu), 2), tilt_deg=round(float(ti), 1),
            seam_height_cm=round((floor_of[ks[0]] - float(b1[1])) * LDU_CM, 1),
            top_height_cm=round((floor_of[ks[0]] - float(b0[1])) * LDU_CM, 1),
            at=[round(float(c_[0]), 1), round(float(b1[1]), 1), round(float(c_[2]), 1)],
            box=[[round(float(x), 1) for x in b0], [round(float(x), 1) for x in b1]],
            held=row["parts"][:6], on=[owners[k] for k in on_[:6]], unit=row.get("unit"), _unit=u_, _why=why_)))
    out = _report(found, pieces, mass, sol, top, n_seams[0], int(stud.sum()), by_unit, lows)
    out["slides"] = _slide_section(sl, top)
    if not sl.get("error"):
        n_ = len(sl.get("shafts", [])) + len(sl.get("resting", []))
        out["summary"] += ("; nothing slides out or off" if not n_ else
                           f"; {n_} thing(s) can slide or roll - `slides` says which, and what moves each")
    out["seconds"] = dict(check=round(t_check, 1), weighing=round(t_w - t0 - t_check, 1),
                          slides=round(time.time() - t_w, 1))
    return out


def _slide_section(sl, top) -> dict:
    """sturdiness()'s `slides`: what slide.look() found, a line on it, and how it was found."""
    from . import slide as _slide
    out = dict(summary=_slide.summary(sl),
               how=(f"a shaft is held along its line by friction alone ({_slide.FRICTION:g}, plastic on plastic): its "
                    f"weight slides it out once its way out points down more than {_slide.SLIDE_DEG:.1f} degrees "
                    f"(`tilt_deg`: how far the model is tilted first; nothing stopping it within a stud). A piece "
                    f"joined to nothing on another, shifted each way: flat on it, it slides at a tilt of "
                    f"{_slide.SLIDE_DEG:.1f} degrees or a push at its foot of {_slide.FRICTION:g} times its weight; on "
                    f"wheels that turn it rolls, held by the friction in its axles alone. What is marked "
                    f"loose_on_purpose is said, and not graded"))
    if sl.get("error"):
        out["error"] = sl["error"]
    for key in ("shafts", "resting"):
        rows = sl.get(key) or []
        if rows:
            # (what goes first: out as it stands, then the least tilt)
            rows = sorted(rows, key=lambda r_: (bool(r_.get("loose_on_purpose")), r_.get("tilt_deg", 90.0)))
            out[key] = rows[:top]
            if len(rows) > top:
                out[f"more_{key}"] = len(rows) - top
    if sl.get("not_looked_at"):
        out["not_looked_at"] = sl["not_looked_at"]
    return out


def _report(found, pieces, mass, sol, top, n_seams, n_studs, by_unit, lows_) -> dict:
    def clean(rec):
        # (each place with what to do about it: a City builder read `fixes` on the stairs' row, null - the fixes
        # were listed once for the whole model; round 37)
        r_ = {k: v for k, v in rec.items() if not k.startswith("_")}
        if r_.get("how") in FIX:
            r_["fix"] = FIX[r_["how"]]
        return r_

    fails = _places([f for f in found if f[1] < 1.0], lambda f: f[1])
    weak = _places([f for f in found if 1.0 <= f[1] < KEEP], lambda f: f[1])
    push = _places([f for f in found if f[2] < POKE_N], lambda f: f[2])
    tilt = _places([f for f in found if f[3] < CARRY_DEG], lambda f: f[3])
    worst = max((f[0] for f in found), default=0)
    grade = GRADES[worst]
    lows = dict(least_safety=lows_[0], least_push_n=lows_[1], least_tilt_deg=lows_[2])
    not_seam = ("piece on the table",) + SLIDE_WHATS
    slides_ = sum(1 for f in fails if f[4]["what"] in SLIDE_WHATS)
    seams_ = sum(1 for f in fails if f[4]["what"] not in not_seam)
    tips_ = len(fails) - seams_ - slides_
    # the grade set by pieces tipping on the table alone: how the seams themselves do, said apart (a bouquet
    # whose vase tips at 0.26 N was "fragile" as a model whose seam opens) - and so by what slides alone
    set0_ = [f for f in found if f[0] == worst] if worst else []
    only_table_ = bool(set0_) and all(f[4]["what"] == "piece on the table" for f in set0_)
    only_slides_ = bool(set0_) and all(f[4]["what"] in SLIDE_WHATS for f in set0_)
    seam_worst_ = max((f[0] for f in found if f[4]["what"] not in not_seam), default=0)
    say = {
        "falls apart": "; ".join(([f"{seams_} place(s) come apart under their own weight"] if seams_ else []) +
                                 ([f"{tips_} piece(s) tip over on the table, their weight beyond their feet"]
                                  if tips_ else []) +
                                 ([f"{slides_} thing(s) slide out or off under their own weight (`slides`)"]
                                  if slides_ else [])) + " - `falls_apart` says where",
        "fragile": ("its seams hold, but a light touch or a small bump tips it over on the table - "
                    "`easiest_to_push` and `first_to_tilt` say which piece, `seams` how its seams do"
                    if only_table_ else
                    "its seams hold, but a light touch or a small tilt slides a part out of it or off what it rests "
                    "on - `slides` says which, `seams` how its seams do"
                    if only_slides_ else
                    "it stands, but a light touch or a small bump opens a structure in it, or a part of it barely "
                    "carries its own weight - `weakest`, `easiest_to_push` and `first_to_tilt` say where"),
        "holds": "it stands and takes a light touch; poked or carried tilted, the places listed give first",
        "sturdy": f"every seam holds {KEEP:g} times its weight or more, takes a {POKE_N:g} N poke at its top and a "
                  f"{CARRY_DEG:g} degree tilt",
    }[grade]
    knocked = [f for f in push if f[2] < TOUCH_N and f[4].get("size") == "detail"]
    if knocked and grade != "falls apart":
        say += (f"; {len(knocked)} light thing(s) of {WORTH_G:g}-{STRUCT_G:g} g (a chimney, a tree, a lamp) come off "
                f"or tip over at a light touch ({TOUCH_N:g} N)")
    # which places set the grade, and why the worst of them: "fragile" with `weakest` empty (a bouquet's flower
    # head a 0.13 N push tips; round 37 - its designer could not tell which of three places it was)
    set_ = sorted([f for f in found if f[0] == worst], key=lambda f: (f[1], f[2], f[3])) if worst else []
    if set_:
        w_ = set_[0][4]
        say += (f"; the grade is set by {len(set_)} place(s) (`grade_set_by`) - the worst ({w_['what']}): "
                f"{w_['parts']} part(s), {w_['mass_g']:g} g{', ' + w_['unit'] if w_.get('unit') else ''}, at "
                f"{w_['at']} - {_why(set_[0])}")
    none_ = [p for p in pieces if p["stands_on"].startswith("nothing")]
    if none_:
        big_ = max(none_, key=lambda p: p["mass_g"])
        say += (f"; {len(none_)} piece(s) stand on nothing at their own height (the largest, {big_['parts']} parts"
                f"{', ' + big_['unit'] if big_.get('unit') else ''}: {big_['stands_on'].split(': ', 1)[1]}) - "
                f"`pieces` says which")
    out = dict(grade=grade, summary=say, parts=int(len(sol)), mass_kg=round(float(mass[sol].sum()) / 1000, 3),
               seams_weighed=n_seams, studs=n_studs,
               **{k: (None if math.isinf(v) else round(float(v), 2)) for k, v in lows.items()})
    out["places"] = dict(falls_apart=len(fails), weak=len(weak), a_poke_opens=len(push), a_tilt_opens=len(tilt))
    if only_table_ or only_slides_:
        out["seams"] = dict(grade=GRADES[seam_worst_],
                            what=("the grade is set by a piece tipping over on the table" if only_table_ else
                                  "the grade is set by what slides") + "; its seams alone grade so")
    if set_:
        out["grade_set_by"] = [dict(clean(f[4]), why=_why(f)) for f in set_[:3]]
    out["falls_apart"] = [clean(f[4]) for f in fails[:top]]
    out["weakest"] = [clean(f[4]) for f in weak[:top]]
    out["easiest_to_push"] = [clean(f[4]) for f in push[:top]]
    out["first_to_tilt"] = [clean(f[4]) for f in tilt[:top]]
    if by_unit:
        by_u: dict = {}
        for f in fails + weak + push + tilt:
            d_ = by_u.setdefault(f[4]["_unit"], [0, math.inf, math.inf, 90.0, 0, f[4]["unit"]])
            d_[0] = max(d_[0], f[0]); d_[1] = min(d_[1], f[1]); d_[2] = min(d_[2], f[2]); d_[3] = min(d_[3], f[3])
            d_[4] += 1
        units = {p["_unit"] for p in pieces} | set(by_u)
        if len(units) > 1:
            rows = sorted(by_u.values(), key=lambda d_: (-d_[0], d_[1], d_[2]))
            out["units"] = [dict(unit=d_[5], grade=GRADES[d_[0]], places=d_[4],
                                 least_safety=None if math.isinf(d_[1]) else round(d_[1], 2),
                                 least_push_n=None if math.isinf(d_[2]) else round(d_[2], 2),
                                 least_tilt_deg=round(d_[3], 1)) for d_ in rows[:max(top, 12)]]
            cnt = collections.Counter(GRADES[d_[0]] for d_ in by_u.values())
            cnt["sturdy"] = cnt.get("sturdy", 0) + len(units) - len(by_u)
            out["units_by_grade"] = {g: cnt[g] for g in GRADES if cnt.get(g)}
    on_other = [p for p in pieces if p["stands_on"].startswith("another")]
    on_none = [p for p in pieces if p["stands_on"].startswith("nothing")]
    out["pieces"] = dict(count=len(pieces), on_the_table=len(pieces) - len(on_other) - len(on_none),
                         largest=[clean(p) for p in pieces[:3]])
    if on_other:
        out["pieces"]["resting_on_another"] = [clean(p) for p in on_other[:top]]
    if on_none:
        out["pieces"]["standing_on_nothing"] = [clean(p) for p in on_none[:top]]
    if on_other or on_none:
        out["pieces"]["note"] = (
            (f"{len(on_other)} piece(s) only rest on another, joined to nothing: they come off when it is lifted or "
             f"tipped (check() names them). " if on_other else "") +
            (f"{len(on_none)} piece(s) stand on nothing at their own height - each weighed on its own foot, as if "
             f"on a riser: built, each needs one (or a support under it)" if on_none else "")).strip()
    hows = collections.Counter(f[4]["how"] for f in fails + weak)
    fixes = [f"{h}: {FIX[h]}" for h, _ in hows.most_common() if h in FIX]
    if any(f[4]["what"] not in not_seam for f in push):
        fixes.append(f"easily pushed: {FIX['push']}")
    for h_ in dict.fromkeys(f[4]["how"] for f in push + tilt if f[4]["what"] in SLIDE_WHATS):
        if h_ not in hows:
            fixes.append(f"{h_}: {FIX[h_]}")
    if any(f[4]["what"] == "piece on the table" for f in push) and "tips over on the table" not in hows:
        fixes.append(f"tips over on the table: {FIX['tips over on the table']}")
    if fixes:
        out["fixes"] = fixes
    out["how"] = (f"each structure weighed on the studs that hold it, course by course; a stud holds "
                  f"{CLUTCH_PER_STUD} N (StableLego's stairs of 2x4 bricks: 19 steps hold, 20 do not); pins, axles, "
                  f"clips and hinges taken as holding - what slides along them, or rests joined to nothing on "
                  f"another, is `slides`; push_n at the top of what stands on the seam (1 N = the weight of 100 g)")
    return out
