"""A train, or a roller coaster car, run along the track laid in a scene. The track is read from its pieces: each
piece's ends (where the next piece joins: the 9V and RC tracks' peg and socket, the coaster track's end plates),
the ways through it between its ends (a straight, a curve, the S of a point's branch - two arcs of the curve's
radius - and the crossing's two straights), and the height of the rails' tops along each way, measured on the
piece. A point goes the way its part says (-f1 straight, -f2 branching) unless told otherwise.

Each vehicle (a placed submodel, or the loose piece a part belongs to) goes as one rigid body carried by two points
- the middles of its first and last bogies, or of its first and last axles - each kept on the middle line of the
track at its own height over the rails, the one behind a fixed distance along the track from where it started,
the one ahead where the vehicle's length puts it on the line. Vehicles given together are coupled: each keeps
its distance along the track to the others.

At each half stud it asks what the vehicles run into (their wheels may touch the rails), whether two of them
touch each other (the ends of two coaches on a curve), how close they come to what stands beside and over the
line (platform edges, canopies, a bridge), and how far each axle is from the middle of the track - an axle held
rigidly in a long wheelbase is pulled toward one rail on a curve, and past the room its flanges have it rides up
on the rail. A bogie that turns under a vehicle placed as a submodel (on a turntable, on a bogie plate's pin) is
turned along the line under its middle, so its axles are measured where it takes them.

Before it moves, each vehicle is put on the rails (seat): turned to the line, its axles' middles over the middle
of the track, let down until its wheels rest on the rails' tops - or, for a coaster car (whose wheels close
round the rail tube from above, beside and below), at the height of the official set 10261."""
from __future__ import annotations

import copy
import math
import re

import numpy as np

STEP = 10.0            # LDU between the poses tried: half a stud
DELTA = 0.45           # each mesh shrunk by this, as the checks do: parts that only touch do not collide
TOUCH = 0.1          # (wheels on rails, flanges against them: meshes barely shrunk, so a wheel rests where it touches)
SAMPLE = 4.0           # LDU between the points of a way's middle line
JOIN = 4.0             # LDU: two track ends this close, facing each other, are joined
NEAR_LINE = 30.0       # LDU: an axle this far from the middle of a track at most stands on it
MOST_STUDS = 400
MOST_HITS = 5
BOGIE_GAP = 80.0       # LDU: axles this close to the next are one bogie (one carrying point)
TIGHT = 2.0            # LDU: a gap this small to something beside or over the line is called tight
RAIL_9V = 50.5         # the middle of a 9V / RC rail head from the middle of the track (heads 47.4 to 53.6)
RAIL_COASTER = 30.0    # the crest of a coaster track's rail tube from the middle of the track
WHEEL_RE = re.compile(r"train wheels?\b|wheelset|train motor|roller coaster.*wheels|wheels roller coaster", re.I)
TRACK_RE = re.compile(r"train track|track roller coaster|roller coaster (straight|curve|ramp)", re.I)
# a coaster car's wheels close round the rail tube: let down from above they would rest on the lower wheels. The
# middle of their box this far over the rail's crest, as the official set 10261 has its cars (the 4 x 5 base
# 26021's origin 46 over the track's, 28 over the crest; its wheel blocks 24869 at 17 below the base's origin)
REST = {"24869": 11.0, "26021c01": 8.0, "26021c02": 8.0}
RAILS_9V = dict(
    rail_tops_over_the_track_origin_ldu=16.0, rail_heads_from_the_middle_ldu=[47.4, 53.6],
    a_wheelset_on_them="70720c01 (in 2878c01, 2878c02): treads of radius 21 from 45 to 52 LDU either side of the "
                       "axle's middle, flanges of radius 29 from 40 to 45 - resting, the axle is 37 LDU over the "
                       "track's origin (21 over the rail tops) and the flanges stand 2.4 LDU inside the rail heads, "
                       "8 below their tops; a 2878c01's origin then stands 71 LDU over the track's origin (its wheelset "
                       "is 34 under it)",
    the_same_for="9V track (74746, 74747, the points 75541 / 75542, the crossing 32087) and the RC / Power "
                 "Functions plastic track (53400, 53401): one gauge, rails 16 LDU high")
RAILS_COASTER = dict(
    rail_crests_over_the_track_origin_ldu=18.0, rail_tubes_from_the_middle_ldu=30.0,
    a_car_on_them="the 4 x 5 coaster base 26021c01 stands with its origin 46 LDU over the track's origin, along "
                  "the track, its wheel blocks (24869) closed round the two tubes (official set 10261)")

_GEOM: dict = {}


# ---------------------------------------------------------------- one piece of track

def _top_at(T: np.ndarray, x: float, z: float):
    """The topmost y (LDraw y points down: the smallest) of the triangles T over the point (x, z), or None."""
    A, B, C = T[:, 0], T[:, 1], T[:, 2]
    v0 = C[:, [0, 2]] - A[:, [0, 2]]
    v1 = B[:, [0, 2]] - A[:, [0, 2]]
    v2 = np.array([x, z]) - A[:, [0, 2]]
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    ok = np.abs(den) > 1e-9
    sd = np.where(ok, den, 1.0)
    u = np.where(ok, (d11 * d20 - d01 * d21) / sd, -1.0)
    v = np.where(ok, (d00 * d21 - d01 * d20) / sd, -1.0)
    inside = ok & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1.0 + 1e-6)
    if not inside.any():
        return None
    y = A[inside, 1] + u[inside] * (C[inside, 1] - A[inside, 1]) + v[inside] * (B[inside, 1] - A[inside, 1])
    return float(y.min())


def _arc_pts(p, phi, theta, R):
    """Points every SAMPLE LDU along an arc from p, heading phi (radians, in the x-z plane: direction
    (cos, sin)), turning by theta with radius R. Returns (points (n, 2) without p, heading at the end)."""
    L = abs(theta) * R
    n = max(1, int(math.ceil(L / SAMPLE)))
    k = math.copysign(1.0 / R, theta)
    out = []
    for i in range(1, n + 1):
        f = phi + theta * i / n
        out.append([p[0] + (math.sin(f) - math.sin(phi)) / k, p[1] - (math.cos(f) - math.cos(phi)) / k])
    return np.array(out), phi + theta


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _plan(p0, t0, p1, t1):
    """The middle line of a way from p0 (heading t0) to p1 (arriving heading t1), all in the x-z plane: a
    straight, one arc, or two arcs of one radius (a point's branch). (points (n, 2), what it is, its turn in
    degrees) or None."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    C = p1 - p0
    L = float(np.linalg.norm(C))
    if L < 1e-6:
        return None
    f0, f1 = math.atan2(t0[1], t0[0]), math.atan2(t1[1], t1[0])
    dphi = _wrap(f1 - f0)
    side = t0[0] * C[1] - t0[1] * C[0]
    if abs(dphi) < 1e-3 and abs(side) / L < 2e-3:
        n = max(1, int(math.ceil(L / SAMPLE)))
        pts = p0[None, :] + C[None, :] * (np.arange(n + 1)[:, None] / n)
        return pts, "straight", 0.0
    alpha = _wrap(math.atan2(C[1], C[0]) - f0)
    if abs(alpha) > 1e-4 and abs(_wrap(2 * alpha - dphi)) < 0.01:
        R = L / (2 * abs(math.sin(alpha)))
        pts, _ = _arc_pts(p0, f0, 2 * alpha, R)
        return np.vstack([p0[None, :], pts]), "curve", math.degrees(2 * alpha)

    def unit(t1_):
        t2_ = dphi - t1_
        d = np.zeros(2)
        for fa, th in ((f0, t1_), (f0 + t1_, t2_)):
            if abs(th) < 1e-9:
                continue
            k = math.copysign(1.0, th)
            d += [(math.sin(fa + th) - math.sin(fa)) / k, -(math.cos(fa + th) - math.cos(fa)) / k]
        return d

    def g(t1_):
        d = unit(t1_)
        return d[0] * C[1] - d[1] * C[0], float(d @ C)

    roots = []
    grid = np.linspace(-math.pi * 0.95, math.pi * 0.95, 761)
    prev = None
    for t in grid:
        if abs(dphi - t) >= math.pi * 0.95:
            prev = None
            continue
        v, dot = g(t)
        if prev is not None and dot > 0 and prev[2] > 0 and np.sign(v) != np.sign(prev[1]):
            a, b, va = prev[0], t, prev[1]
            for _ in range(60):
                m = (a + b) / 2
                vm = g(m)[0]
                if np.sign(vm) == np.sign(va):
                    a, va = m, vm
                else:
                    b = m
            roots.append((a + b) / 2)
        prev = (t, v, dot)
    best = None
    for t in roots:
        d = unit(t)
        nd = float(np.linalg.norm(d))
        if nd < 1e-9:
            continue
        R = L / nd
        cost = abs(t) + abs(dphi - t)
        if best is None or cost < best[0]:
            best = (cost, t, R)
    if best is None:
        return None
    _, th1, R = best
    a1, f_ = _arc_pts(p0, f0, th1, R)
    a2, _ = _arc_pts(a1[-1], f_, dphi - th1, R)
    pts = np.vstack([p0[None, :], a1, a2])
    pts[-1] = p1
    return pts, ("curve" if np.sign(th1) == np.sign(dphi - th1) else "S"), math.degrees(dphi)


def _pairs(rows, apart, tol):
    """Pairs (i, j) of rows ((point, male) ...) `apart` from each other (and level): male with female when
    the rows have both, else any two."""
    out, used = [], set()
    sexed = any(m for _, m in rows) and any(not m for _, m in rows)
    for i, (p, m) in enumerate(rows):
        if i in used or (sexed and not m):
            continue
        best = None
        for j, (q, n) in enumerate(rows):
            if j == i or j in used or (sexed and n) or abs(p[1] - q[1]) > 0.6:
                continue
            d = abs(float(np.linalg.norm((p - q)[[0, 2]])) - apart)
            if d <= tol and (best is None or d < best[0]):
                best = (d, j)
        if best is not None:
            used.update((i, best[1]))
            out.append((i, best[1]))
    return out


def piece(s, scope, part: str):
    """A track piece's ends and the ways through it, in its own frame (kept per part), or None when the part is
    not track. {family, rail, ends: [(point (3,), outward (3,))], ways: [dict(a, b, pts (n, 3), length, kind,
    turn)]} - a way's points run from end a to end b, at the height of the rails' tops."""
    key = s.an._key(scope, part)
    if key in _GEOM:
        return _GEOM[key]
    _GEOM[key] = None
    f = scope.file(part)
    for _ in range(4):
        # (a part LDraw has renumbered - 2865 is "~Moved to 74746" - is the part it moved to)
        if f is None or not getattr(f, "alias_of", None) or scope.file(f.alias_of) is None:
            break
        f = scope.file(f.alias_of)
    title = " ".join(((f.title if f else "") or "").lstrip("~=_ ").split())
    if not TRACK_RE.search(title) or "duplo" in title.lower() or "rail" in title.lower().split("track")[-1][:6]:
        return None
    conns = list(s.an.cdb.of(part, scope))
    if not conns and " - " in part:
        conns = list(s.an.cdb.of(part.split(" - ")[-1], scope))
    flat = scope.flat(part)
    if flat is None:
        return None
    lo, hi = flat.bbox()
    mid = (np.asarray(lo, float) + np.asarray(hi, float)) / 2
    ends = []
    trk = [(np.asarray(c.origin, float), bool(c.male)) for c in conns if c.kind == "gen" and c.group == "traintrk"]
    if trk:
        family, rail, push = "9v", RAIL_9V, 0.0
        rows, apart = trk, 40.0
    else:
        family, rail, push = "coaster", RAIL_COASTER, 10.0
        from .session import _what
        rows = [(np.asarray(c.origin, float), False) for c in conns if _what(c) == "square socket"]
        if len(rows) < 4:
            rows = [(np.asarray(c.origin, float), False) for c in conns
                    if _what(c) == "stud" and float(np.asarray(c.axis) @ [0, -1, 0]) > 0.9]
        apart = 20.0
    for i, j in _pairs(rows, apart, 1.5):
        p, q = rows[i][0], rows[j][0]
        c = (p + q) / 2
        a = q - p
        out = np.array([a[2], 0.0, -a[0]])
        out /= max(float(np.linalg.norm(out)), 1e-9)
        if float((c - mid)[[0, 2]] @ out[[0, 2]]) < 0:
            out = -out
        ends.append((c + out * push, out))
    # (a piece made of segments - a curve of 4 - has ends inside it that meet: not ends)
    inner = set()
    for i in range(len(ends)):
        for j in range(i + 1, len(ends)):
            if np.linalg.norm(ends[i][0] - ends[j][0]) < 2.0:
                inner.update((i, j))
    ends = [e for i, e in enumerate(ends) if i not in inner]
    if len(ends) < 2:
        return None
    T = np.asarray(flat.tris, float).reshape(-1, 3, 3)
    ways = []
    for i, (p0, d0) in enumerate(ends):
        cand = []
        for j, (p1, d1) in enumerate(ends):
            if j == i:
                continue
            tin = -d0
            if float((p1 - p0)[[0, 2]] @ tin[[0, 2]]) <= 0:
                continue
            turn = math.degrees(math.acos(max(-1.0, min(1.0, float(tin[[0, 2]] @ d1[[0, 2]])))))
            if turn <= 100.0:
                cand.append((turn, j))
        if not cand:
            continue
        least = min(t for t, _ in cand)
        for turn, j in cand:
            if j < i or turn > least + 45.0:
                continue
            got = _plan(p0[[0, 2]], (-d0)[[0, 2]], ends[j][0][[0, 2]], ends[j][1][[0, 2]])
            if got is None:
                continue
            pts2, kind, tdeg = got
            # the rails' tops along it, measured on the piece (a ramp's, a point's), at both rails
            ys = []
            for k in range(len(pts2)):
                q = pts2[min(k + 1, len(pts2) - 1)] - pts2[max(k - 1, 0)]
                q = q / max(float(np.linalg.norm(q)), 1e-9)
                nrm = np.array([-q[1], q[0]])
                y = [_top_at(T, *(pts2[k] + nrm * rail * sg)) for sg in (1.0, -1.0)]
                y = [v for v in y if v is not None]
                ys.append(min(y) if y else np.nan)
            ys = np.asarray(ys, float)
            if np.isnan(ys).all():
                ys[:] = float(lo[1])
            else:
                ok = ~np.isnan(ys)
                ys = np.interp(np.arange(len(ys)), np.nonzero(ok)[0], ys[ok])
                # (something standing over a rail - a point's lever - is not the rail: against the median of
                # the points round it)
                med = np.array([np.median(ys[max(0, i - 3):i + 4]) for i in range(len(ys))])
                bad = np.abs(ys - med) > 6.0
                if bad.any() and not bad.all():
                    ys = np.interp(np.arange(len(ys)), np.nonzero(~bad)[0], ys[~bad])
            pts = np.column_stack([pts2[:, 0], ys, pts2[:, 1]])
            seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            ways.append(dict(a=i, b=j, pts=pts, length=float(seg.sum()), kind=kind, turn=round(abs(tdeg), 1)))
    if not ways:
        return None
    _GEOM[key] = dict(family=family, rail=rail, ends=ends, ways=ways, title=title)
    return _GEOM[key]


# ---------------------------------------------------------------- the line the train runs on

class Path:
    """A line along the track: points (n, 3) at the rails' tops, their distance along it, and which piece and
    way each stretch is."""

    def __init__(self, pts, segs):
        self.pts = np.asarray(pts, float)
        d = np.linalg.norm(np.diff(self.pts, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(d)])
        self.L = float(self.s[-1])
        self.segs = segs                     # [(s0, s1, k, way, forward)]

    def at(self, s):
        s = min(max(float(s), 0.0), self.L)
        i = int(np.searchsorted(self.s, s, side="right") - 1)
        i = min(max(i, 0), len(self.pts) - 2)
        ds = self.s[i + 1] - self.s[i]
        f = 0.0 if ds < 1e-9 else (s - self.s[i]) / ds
        return self.pts[i] + (self.pts[i + 1] - self.pts[i]) * f

    def tangent(self, s):
        a, b = self.at(s - 2.0), self.at(s + 2.0)
        t = b - a
        return t / max(float(np.linalg.norm(t)), 1e-9)

    def project(self, p, near=None, window=None):
        """(distance along, sideways offset (+ = to the left going along), height over the rails) of the point
        p, at the nearest point of the line - within `window` of `near` along it when given."""
        P = self.pts
        sel = np.arange(len(P) - 1)
        if near is not None and window is not None:
            sel = sel[(self.s[1:] >= near - window) & (self.s[:-1] <= near + window)]
            if not len(sel):
                sel = np.arange(len(P) - 1)
        A, B = P[sel], P[sel + 1]
        AB = (B - A)[:, [0, 2]]
        ap = (np.asarray(p, float)[None, [0, 2]] - A[:, [0, 2]])
        ll = (AB * AB).sum(1)
        f = np.clip((ap * AB).sum(1) / np.maximum(ll, 1e-9), 0.0, 1.0)
        Q = A[:, [0, 2]] + AB * f[:, None]
        d = np.linalg.norm(np.asarray(p, float)[None, [0, 2]] - Q, axis=1)
        i = int(np.argmin(d))
        k = int(sel[i])
        s = float(self.s[k] + f[i] * (self.s[k + 1] - self.s[k]))
        t = AB[i] / max(float(np.sqrt(ll[i])), 1e-9)
        v = np.asarray(p, float)[[0, 2]] - Q[i]
        side = float(t[0] * v[1] - t[1] * v[0])
        y = float(A[i, 1] + f[i] * (B[i, 1] - A[i, 1]))
        return s, side, y - float(p[1])

    def reversed(self):
        segs = [(self.L - s1, self.L - s0, k, w, not fw) for s0, s1, k, w, fw in reversed(self.segs)]
        return Path(self.pts[::-1], segs)


def in_line(p, d, p2, side: float = 2.0) -> bool:
    """The end at p2 lies straight ahead of the end at p (leading out along d), no more than `side` LDU off that
    line either way or up and down."""
    v = np.asarray(p2, float) - np.asarray(p, float)
    d = np.asarray(d, float) / max(float(np.linalg.norm(d)), 1e-9)
    along = float(v @ d)
    return along > 0 and float(np.linalg.norm(v - along * d)) <= side


class Network:
    """The track pieces of a model as laid: their ends in the model's frame, which end joins which, the ways."""

    def __init__(self, s, scope, insts, owners, ks, gap: float = 0.0):
        self.k, self.geo, self.M, self.ends, self.ways = [], {}, {}, {}, {}
        self.crossed = []                    # ends joined across a gap (gap=): (piece, piece, LDU apart)
        for k in ks:
            g = piece(s, scope, insts[k].part)
            if g is None:
                continue
            M = np.asarray(insts[k].m, float)
            self.k.append(k)
            self.geo[k] = g
            self.M[k] = M
            self.ends[k] = [(M[:3, :3] @ p + M[:3, 3], M[:3, :3] @ d) for p, d in g["ends"]]
            self.ways[k] = [(M[:3, :3] @ w["pts"].T).T + M[:3, 3] for w in g["ways"]]
        self.owners = owners
        self.insts = insts
        self.join, self.gaps = {}, []
        E = [(k, e, p, d) for k in self.k for e, (p, d) in enumerate(self.ends[k])]
        if E:
            P = np.array([p for _, _, p, _ in E])
            for i, (k, e, p, d) in enumerate(E):
                dist = np.linalg.norm(P - p, axis=1)
                for j in np.argsort(dist)[:6]:
                    k2, e2, p2, d2 = E[j]
                    if k2 == k or float(d @ d2) > -0.9:
                        continue
                    if dist[j] <= JOIN or (gap > 0 and dist[j] <= gap + 1e-6 and in_line(p, d, p2)):
                        # (gap=: the ends of two pieces in line with each other, as far apart as that - a turntable's
                        # deck and the tracks round it; a rail depot's engine stopped at the deck's 30 LDU, round 32)
                        if (k, e) not in self.join:
                            self.join[(k, e)] = (k2, e2)
                            if dist[j] > JOIN and i < j:
                                self.crossed.append((owners[k], owners[k2], round(float(dist[j]), 1)))
                    elif dist[j] <= max(40.0, gap) and i < j:
                        self.gaps.append((owners[k], owners[k2], round(float(dist[j]), 1)))
                    break

    def state(self, k, switches):
        """A point's setting: 'branching' or 'straight' (from switches={id: ...}, else its part: -f2 is set to
        branch)."""
        o = self.owners[k]
        if switches and o in switches:
            v = str(switches[o]).strip().lower()
            return "branching" if v.startswith(("b", "d", "turn", "div")) else "straight"
        return "branching" if str(self.insts[k].part).lower().removesuffix(".dat").endswith("-f2") else "straight"

    def walk(self, k, w, fwd, need, switches):
        """Ways from piece k's way w (forward: from its end a to b) on, for `need` LDU: [(k, w, forward)],
        and why it stopped (None: it went the length; 'end': the track ends)."""
        out = [(k, w, fwd)]
        got = self.geo[k]["ways"][w]["length"]
        steps = 0
        while got < need:
            steps += 1
            if steps > 3000:
                return out, None
            way = self.geo[k]["ways"][w]
            e = way["b"] if fwd else way["a"]
            nxt = self.join.get((k, e))
            if nxt is None:
                return out, "end"
            k2, e2 = nxt
            opts = [(i, True) for i, x in enumerate(self.geo[k2]["ways"]) if x["a"] == e2] + \
                   [(i, False) for i, x in enumerate(self.geo[k2]["ways"]) if x["b"] == e2]
            if not opts:
                return out, "end"
            if len(opts) > 1:
                st = self.state(k2, switches)
                turns = sorted(opts, key=lambda o: self.geo[k2]["ways"][o[0]]["turn"])
                pick = turns[-1] if st == "branching" else turns[0]
            else:
                pick = opts[0]
            k, (w, fwd) = k2, pick
            out.append((k, w, fwd))
            got += self.geo[k]["ways"][w]["length"]
        return out, None

    def path(self, k, w, back, ahead, switches):
        """The line through piece k's way w: `back` LDU behind its start and `ahead` past its end (as far as the
        track goes), as a Path; with the index of way w among its stretches, and whether the track ends behind
        and ahead ('end') or goes on (None)."""
        fw, why_f = self.walk(k, w, True, ahead + self.geo[k]["ways"][w]["length"], switches)
        bw, why_b = self.walk(k, w, False, back + self.geo[k]["ways"][w]["length"], switches)
        seq = [(k_, w_, not f_) for k_, w_, f_ in reversed(bw[1:])] + fw
        pts, segs, s0 = [], [], 0.0
        for k_, w_, f_ in seq:
            P = self.ways[k_][w_] if f_ else self.ways[k_][w_][::-1]
            if pts:
                P = P[1:]
            pts.extend(P)
            L = self.geo[k_]["ways"][w_]["length"]
            segs.append((s0, s0 + L, k_, w_, f_))
            s0 += L
        return Path(pts, segs), len(bw) - 1, why_b, why_f


# ---------------------------------------------------------------- run

def _frame(o, x):
    """4 x 4: origin o, x along x (made level-free: y is LDraw's down made square to it), z = x cross y."""
    x = np.asarray(x, float)
    x = x / max(float(np.linalg.norm(x)), 1e-9)
    y = np.array([0.0, 1.0, 0.0]) - x * x[1]
    y = y / max(float(np.linalg.norm(y)), 1e-9)
    z = np.cross(x, y)
    F = np.eye(4)
    F[:3, 0], F[:3, 1], F[:3, 2], F[:3, 3] = x, y, z, o
    return F


def _dirname(u):
    u = np.asarray(u, float)
    for name, v in (("+x", (1, 0, 0)), ("-x", (-1, 0, 0)), ("+z", (0, 0, 1)), ("-z", (0, 0, -1))):
        if float(u @ v) > 0.999:
            return name
    return [round(float(u[0]), 2), 0.0, round(float(u[2]), 2)]


_MOTOR_AXLE = re.compile(r"train wheel|train motor\s*-\s*axle", re.I)


def _motor_axles(scope, name: str, depth: int = 2) -> tuple[list, bool]:
    """A train motor's axles in its own frame - where its wheels (2894c01's four 2895) or its axle tubes (87574's two
    u9433) are among its subparts, one point each - and whether those are wheels. ([], False): none found."""
    pts, wheels = [], []

    def walk(nm, M, d):
        f = scope.file(nm)
        if f is None:
            return
        for r in f.refs:
            sub = scope.file(r.name)
            t = " ".join(((sub.title if sub else "") or "").lstrip("~=_ ").split())
            MM = M @ r.m
            if _MOTOR_AXLE.search(t):
                pts.append(MM[:3, 3].astype(float).copy())
                wheels.append("wheel" in t.lower())
            elif sub is not None and d < depth and not (sub.kind or "").lower().startswith("primitive"):
                walk(r.name, MM, d + 1)

    walk(name, np.eye(4), 0)
    return pts, bool(pts) and all(wheels)


def _heading(v, bi):
    """The way bogie bi of vehicle v points as it stands (from its first axle to its last) - for a bogie that turns
    and has two axles or more; else None."""
    if not v.get("turns") or bi >= len(v["turns"]) or not v["turns"][bi]:
        return None
    g = v["bogies"][bi]
    if len(g) < 2:
        return None
    d = np.asarray(g[-1]["c"], float) - np.asarray(g[0]["c"], float)
    d[1] = 0.0
    n = float(np.linalg.norm(d))
    return d / n if n > 1e-6 else None


def _bogies_that_turn(s, v, owners) -> list:
    """For each bogie of a vehicle placed as a submodel: whether it turns under the vehicle about an upright axis
    (on a turntable, on a bogie plate's pin) - in the vehicle's own mechanism its axles are on a body held to the
    vehicle's biggest by a joint that turns about an upright axis, and by nothing else - or is fixed to it."""
    out = [False] * len(v["bogies"])
    mdl = v.get("model")
    if not mdl or len(v["bogies"]) < 2 or mdl not in getattr(s, "models", {}):
        return out
    try:
        from . import motion
        mech, insts_, sowners, _, _ = motion.build(s, mdl)
    except Exception:
        return out
    idx = {o: i for i, o in enumerate(sowners) if o}
    pre = v["id"] + "."
    up_ = {}

    def find(b):
        while up_.get(b, b) != b:
            up_[b] = up_.get(up_[b], up_[b])
            b = up_[b]
        return b
    for r in getattr(mech, "rels", []):
        u = getattr(r, "u", None)
        if r.kind in ("rev", "cyl") and u is not None and abs(float(u[1])) >= 0.9:
            continue                                    # (an upright turning joint: what a bogie turns on)
        ra, rb = find(r.a), find(r.b)
        if ra != rb:
            up_[ra] = rb
    parts_ = getattr(mech, "body_parts", {}) or {}
    if not parts_:
        return out

    def foot(i):
        try:
            lo_, hi_ = s.doc().scope.flat(insts_[i].part).bbox()
            e_ = np.abs(np.asarray(insts_[i].m, float)[:3, :3]) @ (np.asarray(hi_) - np.asarray(lo_))
            return float(e_[0] * e_[2])
        except Exception:
            return 0.0
    # the vehicle's own body: the one with its biggest part by footprint (a train base) - not the body of most
    # parts: a wagon of a bare base on two bogies of three parts each took a bogie for the wagon (round 37)
    big_ = max((i for ps in parts_.values() for i in ps), key=foot, default=None)
    if big_ is None or mech.body_of(big_) is None:
        return out
    main = find(mech.body_of(big_))
    for bi, g in enumerate(v["bogies"]):
        subs = []
        for a in g:
            for k in a["ks"]:
                o = owners[k] or ""
                subs.append(idx.get(o[len(pre):]) if o.startswith(pre) else None)
        if not subs or any(i is None for i in subs):
            continue
        bodies = {mech.body_of(i) for i in subs}
        if None in bodies:
            continue
        out[bi] = main not in {find(b) for b in bodies}
    return out


def ride(s, train, studs=None, toward=None, switches=None, seat=True, model=None, apply=False,
         gap: float = 0.0) -> dict:
    from .collide import Collider
    from .driveout import _dir
    from .analysis import joint_holds
    mname = s._model_name(model) if model else s.main
    insts, owners, rep = s._report(mname)
    refs = {r.id: r for r in s.models[mname].refs}
    scope = s.doc().scope
    ids = [train] if isinstance(train, str) else list(train or [])
    ids = [str(x).strip() for x in ids if str(x).strip()]
    if not ids:
        raise KeyError("train: the id of the placed submodel each vehicle is (front first), or the id of one "
                       "part of a vehicle built of loose parts")
    titles = {}

    def full(k):
        nm = insts[k].part
        if nm not in titles:
            f = scope.file(nm)
            titles[nm] = " ".join(((f.title if f else "") or "").lstrip("~=_ ").split())
        return titles[nm]

    def what(k):
        return full(k)[:48]

    solid = np.array([i.role in ("part", "chain") for i in insts])
    track = [k for k in range(len(insts)) if solid[k] and piece(s, scope, insts[k].part) is not None]
    if not track:
        raise KeyError("no track in the model: 9V or RC train track (74746, 74747, 75541c01-f1 ..., 53400, "
                       "53401) or roller coaster track (25059, 25061, 26559 ...)")
    net = Network(s, scope, insts, owners, track, gap=float(gap or 0.0))
    tset = set(track)

    # ---- the vehicles
    vehicles, taken = [], set()
    for x in ids:
        if x not in refs and "." in x and x.split(".")[0] in refs:
            raise KeyError(f"{x!r} is a part of the submodel placed as {x.split('.')[0]}: give "
                           f"{x.split('.')[0]!r} - the submodel rides as one")
        if x not in refs:
            sub = s._model_name(x)
            hit = [r.id for r in refs.values() if isinstance(r.name, str) and s._model_name(r.name) == sub]
            if len(hit) != 1:
                raise KeyError(f"{x!r}: give the id of a placed submodel or part (or the name of a submodel "
                               f"placed once){' - it is placed ' + str(len(hit)) + ' times' if hit else ''}")
            x = hit[0]
        ks = [k for k, o in enumerate(owners) if (o == x or o.startswith(x + ".")) and solid[k]]
        is_sub = any(o.startswith(x + ".") for o in owners)
        if not is_sub and ks:
            piece_ = next((p for p in rep.pieces if ks[0] in p), ks)
            if any(k in tset for k in piece_):
                raise KeyError(f"{x!r} is joined to the track ({len(piece_)} parts in one piece with it): a "
                               f"vehicle that rides stands loose on its wheels - build it as a submodel")
            ks = [k for k in piece_ if solid[k]]
        ks = [k for k in ks if k not in taken and k not in tset]
        if not ks:
            raise KeyError(f"{x!r}: no solid parts to ride")
        taken.update(ks)
        move = []
        for k in ks:
            r_ = owners[k].split(".")[0]
            if r_ not in move:
                move.append(r_)
        name = refs[x].name if x in refs and isinstance(refs[x].name, str) else what(ks[0])
        vehicles.append(dict(id=x, name=str(name).removesuffix(".ldr"), ks=ks, move=move,
                             model=refs[x].name if x in refs and isinstance(refs[x].name, str) else None))
    # what rides in them: parts held to a vehicle and to nothing else (a driver on his seat, a passenger)
    near = set()
    for v in vehicles:
        vs = set(v["ks"])
        for p in rep.pieces:
            if vs & set(p):
                extra = set(k for k in p if solid[k]) - taken - tset
                if 0 < len(extra) <= 30:
                    v["ks"] = v["ks"] + sorted(extra)
                    v.setdefault("riders", []).extend(sorted(extra))
                    for k in extra:
                        r_ = owners[k].split(".")[0]
                        if r_ not in v["move"]:
                            v["move"].append(r_)
                    taken.update(extra)
                    near |= extra
    col = Collider(lambda ins: scope.flat(ins.part), s.an.cache)
    keys = [s.an._key(scope, i.part) for i in insts]
    lo, hi = col.aabbs(insts, keys, delta=DELTA)
    tlo, thi = col.aabbs(insts, keys, delta=0.0)
    for v in vehicles:
        v["ks"] = [k for k in v["ks"] if np.isfinite(tlo[k]).all()]
        v["wheels"] = [k for k in v["ks"] if WHEEL_RE.search(full(k))]
        if not v["wheels"]:
            raise KeyError(f"{v['id']} ({v['name']}): no train wheels in it - parts whose name says Train Wheel, "
                           f"Wheelset (2878c01), Train Motor or Roller Coaster wheels (24869, 26021c01)")

    # ---- the line under the first vehicle
    v0 = vehicles[0]
    cen = {k: (tlo[k] + thi[k]) / 2.0 for v in vehicles for k in v["wheels"]}
    best = None
    for k in net.k:
        for w, P in enumerate(net.ways[k]):
            d = 0.0
            for kw in v0["wheels"]:
                q = cen[kw]
                dd = np.linalg.norm(P[:, [0, 2]] - q[[0, 2]], axis=1)
                d += float(dd.min()) + (0.0 if P[int(np.argmin(dd)), 1] > q[1] else 200.0)
            if best is None or d < best[0]:
                best = (d, k, w)
    _, k0, w0 = best
    span = 0.0
    for v in vehicles:
        a, b = tlo[v["ks"]].min(0), thi[v["ks"]].max(0)
        span += float(max(b[0] - a[0], b[2] - a[2]))
    D = None if studs is None else float(min(MOST_STUDS * 20.0, max(0.0, float(studs) * 20.0)))
    want = (MOST_STUDS * 20.0 if D is None else D) + span + 200.0
    path, ia, why_b, why_f = net.path(k0, w0, want, want, switches or {})
    anchor = (path.segs[ia][0] + path.segs[ia][1]) / 2

    # ---- each vehicle's axles and the two points that carry it
    bare = []          # a train motor with no wheels on its axle tubes: (vehicle, part)
    for v in vehicles:
        # a train motor counts at its own axles (its wheels' places, or its axle tubes'), not at its middle: one
        # motor read as a single axle - "axles": 3 for a loco on a motor and two wheel holders (round 37)
        pts = []
        others = [cen[k] for k in v["wheels"] if not re.search(r"train motor", full(k), re.I)]
        for k in v["wheels"]:
            if not re.search(r"train motor", full(k), re.I):
                pts.append((k, cen[k]))
                continue
            ax, has_wheels = _motor_axles(scope, insts[k].part)
            if not ax:
                pts.append((k, cen[k]))
                continue
            M_ = insts[k].m
            wa = [M_[:3, :3] @ a + M_[:3, 3] for a in ax]
            for a in wa:
                pts.append((k, a))
            if not has_wheels:
                # its tubes' points: a wheel on each (a wheel part's middle within 25 LDU across, 70 along the tube)
                ux = M_[:3, :3] @ np.array([1.0, 0.0, 0.0])
                for a in wa:
                    on = [c for c in others if abs(float((c - a) @ ux)) <= 70.0 and
                          float(np.linalg.norm((c - a) - ((c - a) @ ux) * ux)) <= 25.0]
                    if len(on) < 2:
                        bare.append((v["id"], k, len(on)))
                        break
        proj = [path.project(c, near=anchor, window=span + 400.0) for _, c in pts]
        rows = sorted(zip([p[0] for p in proj], range(len(pts))))
        axles = []
        for sv, i in rows:
            k = pts[i][0]
            if axles and sv - axles[-1]["s"][-1] <= 8.0:
                if k not in axles[-1]["ks"]:
                    axles[-1]["ks"].append(k)
                axles[-1]["s"].append(sv)
                axles[-1]["cs"].append(pts[i][1])
            else:
                axles.append(dict(ks=[k], s=[sv], cs=[pts[i][1]]))
        for a in axles:
            a["c"] = np.mean(a.pop("cs"), axis=0)
            a["s0"] = float(np.mean(a["s"]))
        offs = [abs(path.project(a["c"], near=anchor, window=span + 400.0)[1]) for a in axles]
        if min(offs) > NEAR_LINE:
            raise KeyError(f"{v['id']} ({v['name']}): the middles of its axles are {min(offs):.0f} LDU or more from "
                           f"the middle of the track the first vehicle stands on - not on that line")
        bog = []
        for a in axles:
            # (the axles of one part are one bogie however far apart: a Power Functions motor's two, 120 LDU apart,
            # read as two bogies, round 37)
            if bog and (a["s0"] - bog[-1][-1]["s0"] <= BOGIE_GAP or set(a["ks"]) & set(bog[-1][-1]["ks"])):
                bog[-1].append(a)
            else:
                bog.append([a])
        if len(bog) >= 2:
            carry = [bog[0], bog[-1]]
        elif len(axles) >= 2:
            carry = [[axles[0]], [axles[-1]]]
        else:
            carry = [[axles[0]]]
        v["axles"], v["bogies"] = axles, bog
        v["turns"] = _bogies_that_turn(s, v, owners)
        v["bmid"] = [np.mean([a["c"] for a in g], axis=0) for g in bog]
        for bi, g in enumerate(bog):
            for a in g:
                a["bogie"] = bi
        v["carry"] = [dict(c=np.mean([a["c"] for a in g], axis=0), parts=[k for a in g for k in a["ks"]])
                      for g in carry]
        for c in v["carry"]:
            c["s0"], _, c["h0"] = path.project(c["c"], near=anchor, window=span + 400.0)
        v["s_mid"] = float(np.mean([c["s0"] for c in v["carry"]]))

    # ---- which way
    tname, chose = None, ""
    mid_s = float(np.mean([v["s_mid"] for v in vehicles]))
    if toward is not None and not (isinstance(toward, str) and not toward.strip()):
        u, tname = _dir(toward)
        fwd = float(path.tangent(mid_s) @ u) >= 0
    elif len(vehicles) > 1:
        rest = float(np.mean([v["s_mid"] for v in vehicles[1:]]))
        fwd = vehicles[0]["s_mid"] >= rest
        chose = f"{vehicles[0]['id']} first"
    else:
        fwd = True
        chose = "the way the piece of track under it runs (toward= turns it round)"
    if not fwd:
        path = path.reversed()
        for v in vehicles:
            for c in v["carry"]:
                c["s0"] = path.L - c["s0"]
            for a in v["axles"]:
                a["s0"] = path.L - a["s0"]
            v["s_mid"] = path.L - v["s_mid"]
        anchor = path.L - anchor
        why_f, why_b = why_b, why_f
    if tname is None:
        tname = _dirname(path.tangent(mid_s if fwd else path.L - mid_s))
    front = max(c["s0"] for v in vehicles for c in v["carry"])
    if D is None:
        # how far: once round a loop; else to where the track ends (as far as MOST_STUDS)
        lap = None
        i0 = ia if fwd else len(path.segs) - 1 - ia
        k_, w_, f_ = path.segs[i0][2], path.segs[i0][3], path.segs[i0][4]
        again = [x[0] for x in path.segs[i0 + 1:] if x[2] == k_ and x[3] == w_ and x[4] == f_]
        if again:
            lap = again[0] - path.segs[i0][0]
        D = float(min(MOST_STUDS * 20.0, lap if lap else max(0.0, path.L - front)))
        how_far = "once round the loop" if lap else "to where the track ends" if why_f == "end" else \
            f"{MOST_STUDS} studs"
    else:
        how_far = ""
    for v in vehicles:
        v["carry"].sort(key=lambda c: c["s0"])           # behind first
        v["F0"] = _frame(v["carry"][0]["c"], (v["carry"][-1]["c"] - v["carry"][0]["c"]) if len(v["carry"]) > 1
                         else path.tangent(v["carry"][0]["s0"]))
        v["chord"] = float(np.linalg.norm(v["carry"][-1]["c"] - v["carry"][0]["c"])) if len(v["carry"]) > 1 else 0.0
        for a in v["axles"]:
            a["t"] = float((a["c"] - v["bmid"][a["bogie"]]) @ v["F0"][:3, 0])

    def pose(v, ds, dh=0.0):
        """The matrix taking the vehicle from where it stands to `ds` LDU along the line, its carrying points
        at their heights over the rails (+ dh); None past the end of the line."""
        cr, cf = v["carry"][0], v["carry"][-1]
        sr = cr["s0"] + ds
        if sr < 0 or sr > path.L:
            return None
        down = np.array([0.0, 1.0, 0.0])
        pr = path.at(sr) - down * (cr["h"] + dh)
        if len(v["carry"]) == 1:
            F1 = _frame(pr, path.tangent(sr))
        else:
            a, b = sr, min(path.L, sr + 2.0 * v["chord"] + 40.0)
            hf = cf["h"] + dh
            fd = lambda x: float(np.linalg.norm(path.at(x) - down * hf - pr)) - v["chord"]
            if fd(b) < 0:
                return None
            for _ in range(40):
                m = (a + b) / 2
                if fd(m) < 0:
                    a = m
                else:
                    b = m
            pf = path.at((a + b) / 2) - down * hf
            F1 = _frame(pr, pf - pr)
        return F1 @ np.linalg.inv(v["F0"])

    def moved(k, M):
        mv = copy.copy(insts[k])
        mv.m = M @ insts[k].m
        return mv

    corners = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)], float)

    def boxes(ks, M, L_=None, H_=None):
        """The boxes (lo (n, 3), hi (n, 3)) round the parts ks once moved by M."""
        L_ = lo if L_ is None else L_
        H_ = hi if H_ is None else H_
        ks = np.asarray(ks, int)
        a, b = L_[ks], H_[ks]
        c = a[:, None, :] + corners[None, :, :] * (b - a)[:, None, :]
        w = c @ M[:3, :3].T + M[:3, 3]
        return w.min(1), w.max(1)

    def hits_with(ks, M, qs, skip=frozenset(), first=False, excuse=None):
        """(part moved by M, part of qs it collides with, a contact point) ..."""
        ks = np.asarray(ks, int)
        qs = np.asarray(qs, int)
        if not len(ks) or not len(qs):
            return []
        a0, a1 = boxes(ks, M)
        out = []
        for c0 in range(0, len(ks), 64):
            A0, A1 = a0[c0:c0 + 64], a1[c0:c0 + 64]
            O = (lo[qs][None, :, :] <= A1[:, None, :]).all(2) & (hi[qs][None, :, :] >= A0[:, None, :]).all(2)
            for i, j in zip(*np.nonzero(O)):
                k, q = int(ks[c0 + i]), int(qs[j])
                if (k, q) in skip or (excuse is not None and excuse(k, q)):
                    continue
                pts = col.test(moved(k, M), insts[q], keys[k], keys[q], delta=DELTA)
                if pts is not None:
                    out.append((k, q, np.asarray(pts[0], float)))
                    if first:
                        return out
        return out

    def touching(a, Ma, b, Mb, skip, again=None, many=1):
        """Parts of vehicles a and b (moved by Ma, Mb) that collide: [(k, q, points)]. again: the pairs that met
        where the train stood (coupled: magnets face to face) and the points they met at, in a's own frame - such a
        pair is told only where it meets somewhere else. (A coupler is one part with its buffer beam: skipped for
        the whole run, the beams' buffers meeting on a curve went untold - "clear of everything" with the magnets
        touching, a touch with them 10 LDU apart, round 37.)"""
        A0, A1 = boxes(a["ks"], Ma)
        B0, B1 = boxes(b["ks"], Mb)
        O = (A0[:, None, :] <= B1[None, :, :]).all(2) & (A1[:, None, :] >= B0[None, :, :]).all(2)
        out = []
        for i, j in zip(*np.nonzero(O)):
            k, q = int(a["ks"][i]), int(b["ks"][j])
            if (k, q) in skip:
                continue
            if again is not None and (k, q) in again:
                hit = col.test(moved(k, Ma), moved(q, Mb), keys[k], keys[q], delta=DELTA, max_contacts=32)
                if hit is None:
                    continue
                Ai = np.linalg.inv(Ma)
                P = np.array([Ai[:3, :3] @ np.asarray(x, float) + Ai[:3, 3] for x in hit])
                S0 = again[(k, q)]
                if float(np.linalg.norm(P[:, None, :] - S0[None, :, :], axis=2).min(1).max()) <= 12.0:
                    continue
                out.append((k, q, hit))
                continue
            hit = col.test(moved(k, Ma), moved(q, Mb), keys[k], keys[q], delta=DELTA, max_contacts=many)
            if hit is not None:
                out.append((k, q, hit))
        return out

    T_arr = np.array(track, int)
    wheelset = {k for v in vehicles for k in v["wheels"]}
    fam0 = net.geo[k0]["family"]
    ref_part = "74746.dat" if fam0 == "9v" else "25059.dat"
    ref_g = piece(s, scope, ref_part)
    ref_y = float(np.median(ref_g["ways"][0]["pts"][:, 1])) if ref_g else 0.0
    ref_key = s.an._key(scope, ref_part)

    def under(sv, along=None):
        """A plain straight of the track's kind laid under the point sv along the line, along it: what a wheel
        rests on there, whatever the piece it stands on has besides its rails (a point's blades set the other
        way, a frog with no gap drawn for the flange). along=: laid that way instead - a bogie that turns, as it
        stands: the rails it would turn to follow, turned to it."""
        P, t = path.at(sv), (path.tangent(sv) if along is None else np.asarray(along, float))
        t = np.array([t[0], 0.0, t[2]])
        t /= max(float(np.linalg.norm(t)), 1e-9)
        ins = copy.copy(insts[track[0]])
        ins.part = ref_part
        M = np.eye(4)
        M[:3, 0], M[:3, 1], M[:3, 2] = t, [0.0, 1.0, 0.0], np.cross(t, [0.0, 1.0, 0.0])
        M[:3, 3] = [P[0], P[1] - ref_y, P[2]]
        ins.m = M
        return ins

    def rests(ks, M, refs_):
        """Whether any of the parts ks moved by M collides with the plain straights refs_."""
        for k in ks:
            mv = moved(k, M)
            for ins in refs_:
                if col.test(mv, ins, keys[k], ref_key, delta=TOUCH) is not None:
                    return True
        return False
    says = []

    # ---- on the rails
    for v in vehicles:
        rest = [REST.get(str(insts[k].part).lower().removesuffix(".dat").split(" - ")[-1]) for k in v["wheels"]]
        for c in v["carry"]:
            c["h"] = c["h0"]
        if not seat:
            v["seat"] = "kept at the height it stands"
            continue
        if all(r is not None for r in rest):
            for c in v["carry"]:
                c["h"] = float(np.mean([REST[str(insts[k].part).lower().removesuffix(".dat").split(" - ")[-1]]
                                        for k in c["parts"]]))
            v["seat"] = "a coaster car: at the height the official set has its cars over the rails"
            continue
        # let down until a wheel of the axles that carry it rests on a rail (against the track only: an axle
        # held rigidly between them stands off the middle of a curve, and would rest on its flange)
        M0 = pose(v, 0.0)
        if M0 is None:
            raise KeyError(f"{v['id']} ({v['name']}): it is longer than the track it stands on")
        cw = [k for c in v["carry"] for k in c["parts"]]
        # (a bogie that turns, standing at an angle to a curve under it - a wagon's front bogie on the first piece
        # of a curve, straight under the wagon: the plain straight laid along the line met its flanges, and the
        # wagon was "put on the rails" 8 LDU over them, round 37: laid along the bogie, its wheels rest as they
        # would turned)
        hd = [_heading(v, bi) for bi in ((0, len(v["bogies"]) - 1) if len(v["bogies"]) >= 2 else ())]
        refs_ = [under(c["s0"], along=(M0[:3, :3] @ hd[ci] if ci < len(hd) and hd[ci] is not None else None))
                 for ci, c in enumerate(v["carry"])]
        bottom = float(boxes(cw, M0, tlo, thi)[1][:, 1].max())
        rail_y = min(float(path.at(c["s0"])[1]) for c in v["carry"])
        dh = bottom - rail_y + 3.0                   # all wheels 3 over the rails' tops
        if rests(cw, pose(v, 0.0, dh), refs_):
            v["seat"] = "its wheels run into the track however high it stands: left as it was"
            continue
        lo_h = None
        for _ in range(80):
            nd = dh - 1.0
            if rests(cw, pose(v, 0.0, nd), refs_):
                lo_h = nd
                break
            dh = nd
        if lo_h is None:
            v["seat"] = "nothing under its wheels to rest on: left at the height it stands"
            continue
        a, b = lo_h, dh
        while b - a > 0.05:
            m = (a + b) / 2
            if rests(cw, pose(v, 0.0, m), refs_):
                a = m
            else:
                b = m
        for c in v["carry"]:
            c["h"] += b
        v["seat"] = "let down onto the rails"
    for v in vehicles:
        M0 = pose(v, 0.0)
        if M0 is None:
            raise KeyError(f"{v['id']} ({v['name']}): it is longer than the track it stands on")
        v["M0"] = M0
        cv = np.mean([(tlo[k] + thi[k]) / 2 for k in v["ks"]], axis=0)
        mv_ = M0[:3, :3] @ cv + M0[:3, 3] - cv
        yaw = math.degrees(math.atan2(M0[2, 0], M0[0, 0]))
        v["seated"] = dict(how=v["seat"], moved_ldu=[round(float(x), 1) for x in mv_],
                           turned_degrees=round(-yaw, 1))

    # ---- the rest of the scene, near the line
    others = np.array([k for k in range(len(insts)) if solid[k] and k not in taken and np.isfinite(tlo[k]).all()],
                      int)
    sweep_lo, sweep_hi = path.pts.min(0) - span - 60.0, path.pts.max(0) + span + 60.0
    sweep_lo[1], sweep_hi[1] = -1e9, 1e9
    R = others[(tlo[others] <= sweep_hi).all(1) & (thi[others] >= sweep_lo).all(1)] if len(others) else others
    excuse = lambda k, q: k in wheelset and q in tset
    rail_top = float(np.median(path.pts[:, 1]))
    beside = R[(tlo[R, 1] < rail_top - 1.0) & ~np.isin(R, T_arr)] if len(R) else R

    # each part's box edges as points (every 20 LDU at most): how close it comes to what is beside and over it
    edge_pts = {}
    for v in vehicles:
        rows = []
        for k in v["ks"]:
            fl = scope.flat(insts[k].part)
            if fl is None:
                continue
            a, b = (np.asarray(x, float) for x in fl.bbox())
            n = np.maximum(1, np.ceil((b - a) / 20.0)).astype(int)
            P = []
            for ax in range(3):
                o1, o2 = [i for i in range(3) if i != ax]
                for c1 in (a[o1], b[o1]):
                    for c2 in (a[o2], b[o2]):
                        t = np.linspace(a[ax], b[ax], n[ax] + 1)
                        q = np.zeros((len(t), 3))
                        q[:, ax], q[:, o1], q[:, o2] = t, c1, c2
                        P.append(q)
            P = np.vstack(P)
            m = np.asarray(insts[k].m, float)
            rows.append((P @ m[:3, :3].T + m[:3, 3], k))
        edge_pts[v["id"]] = (np.vstack([p for p, _ in rows]), np.concatenate([[k] * len(p) for p, k in rows]))

    # ---- at the start
    skip, overlaps0 = set(), []
    for v in vehicles:
        for k, q, p in hits_with(v["ks"], v["M0"], R, excuse=excuse):
            skip.add((k, q))
            overlaps0.append(dict(vehicle=v["id"], part=owners[k], what=what(k), into=owners[q], into_what=what(q),
                                  at=[round(float(x), 1) for x in p]))
    pair_skip, coupled, stand_into = set(), {}, []
    for i in range(len(vehicles) - 1):
        Ai = np.linalg.inv(vehicles[i]["M0"])
        for k, q, hit in touching(vehicles[i], vehicles[i]["M0"], vehicles[i + 1], vehicles[i + 1]["M0"], set(),
                                  many=32):
            coupled[(k, q)] = np.array([Ai[:3, :3] @ np.asarray(x, float) + Ai[:3, 3] for x in hit])
            # (faces that only meet - magnets face to face - are no collision: these stand into each other)
            stand_into.append(dict(vehicle=vehicles[i]["id"], part=owners[k], what=what(k),
                                   into=vehicles[i + 1]["id"], its_part=owners[q], its_what=what(q)))

    # the room each axle has to either side before a flange meets a rail
    room = {}
    for v in vehicles:
        if v["seat"].startswith("a coaster"):
            continue
        side = v["M0"][:3, :3] @ v["F0"][:3, 2]
        for ai, a in enumerate(v["axles"]):
            # (lifted clear of the rails' tops: what it meets going sideways is a flange on a rail's side - of a
            # plain straight laid along the line under the axle)
            c_ = v["M0"][:3, :3] @ a["c"] + v["M0"][:3, 3]
            h_ = _heading(v, a["bogie"])
            if h_ is not None:
                # a bogie that turns: the rails it would turn to follow, laid along it under its middle
                cb_ = v["M0"][:3, :3] @ v["bmid"][a["bogie"]] + v["M0"][:3, 3]
                refs_ = [under(path.project(cb_, near=a["s0"], window=160.0)[0], along=v["M0"][:3, :3] @ h_)]
            else:
                refs_ = [under(path.project(c_, near=a["s0"], window=120.0)[0])]
            if rests(a["ks"], pose(v, 0.0, 1.5), refs_):
                room[(v["id"], ai)] = "on"           # a flange on a rail where it stands
                continue
            r_ = []
            for sg in (1.0, -1.0):
                got = None
                for g in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0):
                    M = pose(v, 0.0, 1.5)
                    M[:3, 3] += side * sg * g
                    if rests(a["ks"], M, refs_):
                        got = g - 0.5
                        break
                r_.append(got)
            room[(v["id"], ai)] = r_       # (toward the vehicle's +z side, toward its -z side)

    def axle_at(v, a, M, near):
        # an axle where the vehicle's pose M puts it - on a bogie that turns (a turntable, a bogie plate's pin),
        # with its bogie turned along the line under the bogie's middle: carried rigidly, the axles of a coach's
        # turning bogies were "pulled 8 LDU off the middle" on R40 and "would ride up" (round 37)
        if not v["turns"][a["bogie"]]:
            return M[:3, :3] @ a["c"] + M[:3, 3]
        cb = M[:3, :3] @ v["bmid"][a["bogie"]] + M[:3, 3]
        sb, _, _ = path.project(cb, near=near, window=160.0)
        T = path.tangent(sb)
        if float(T @ (M[:3, :3] @ v["F0"][:3, 0])) < 0:
            T = -T
        return cb + T * a["t"]

    for v in vehicles:
        zv = v["M0"][:3, :3] @ v["F0"][:3, 2]
        v["o0"] = []
        for a in v["axles"]:
            c = axle_at(v, a, v["M0"], a["s0"])
            sv_, off, _ = path.project(c, near=a["s0"], window=120.0)
            left = np.cross(np.array([0.0, -1.0, 0.0]), path.tangent(sv_))
            v["o0"].append(off if float(left @ zv) >= 0 else -off)

    # ---- along the line
    n = int(math.ceil(D / STEP - 1e-9)) if D > 0 else 0
    # (studs=0: where it stands is looked at too - what is beside and over it; "closest_beside": null came back,
    # round 32's railway station)
    dists = [min(STEP * (i + 1), D) for i in range(n)] if n else [0.0]
    hits, touch, clear_for, ended = [], [], D, None
    near_side, near_over = dict(ldu=None), dict(ldu=None)
    worst = {}
    own_boxes: dict = {}

    def own_box(q):
        # a part not on the model's axes: its own box (lo, hi in its frame), its rotation and place - else None
        if q not in own_boxes:
            own_boxes[q] = None
            try:
                Rq = np.asarray(insts[q].m, float)[:3, :3]
                if not (np.abs(np.abs(Rq) - np.round(np.abs(Rq))) < 1e-3).all():
                    fl_ = scope.flat(insts[q].part)
                    if fl_ is not None and len(fl_.tris):
                        a_, b_ = (np.asarray(x, float) for x in fl_.bbox())
                        own_boxes[q] = (a_, b_, Rq, np.asarray(insts[q].m, float)[:3, 3])
            except Exception:
                own_boxes[q] = None
        return own_boxes[q]
    for d in dists:
        Ms = [pose(v, d) for v in vehicles]
        if any(M is None for M in Ms):
            clear_for = ended = max(0.0, d - STEP)
            break
        got = []
        for v, M in zip(vehicles, Ms):
            got += [(v, k, q, p) for k, q, p in hits_with(v["ks"], M, R, skip=skip, excuse=excuse)]
        if got:
            clear_for = max(0.0, d - STEP)
            seen = set()
            for v, k, q, p in got:
                if owners[q] in seen:
                    continue
                seen.add(owners[q])
                hits.append(dict(after_studs=round(d / 20.0, 1), runs_into=owners[q], what=what(q),
                                 vehicle=v["id"], with_its=owners[k], its_what=what(k),
                                 at=[round(float(x), 1) for x in p]))
                if len(hits) >= MOST_HITS:
                    break
            break
        # two vehicles of the train touching (their ends on a curve)
        if len(touch) < MOST_HITS:
            for i in range(len(vehicles) - 1):
                for k, q, _ in touching(vehicles[i], Ms[i], vehicles[i + 1], Ms[i + 1], pair_skip, again=coupled):
                    pair_skip.add((k, q))
                    touch.append(dict(after_studs=round(d / 20.0, 1), vehicle=vehicles[i]["id"], part=owners[k],
                                      what=what(k), touches=vehicles[i + 1]["id"], its_part=owners[q],
                                      its_what=what(q)))
        # how close it comes to what stands beside and over the line (the parts' boxes)
        for v, M in zip(vehicles, Ms):
            P, Pk = edge_pts[v["id"]]
            W = P @ M[:3, :3].T + M[:3, 3]
            wlo, whi = W.min(0) - 40.0, W.max(0) + 40.0
            wlo[1] -= 200.0                          # (a canopy, a bridge: up to ten bricks over it)
            qs = beside[(tlo[beside] <= whi).all(1) & (thi[beside] >= wlo).all(1)] if len(beside) else beside
            top = float(W[:, 1].min())
            for c0 in range(0, len(qs), 24):
                Q = qs[c0:c0 + 24]
                G = np.maximum(np.maximum(tlo[Q][:, None, :] - W[None, :, :], 0.0), W[None, :, :] - thi[Q][:, None, :])
                dist = np.linalg.norm(G, axis=2)
                # (a part turned off the grid - a stall's wall at 53 degrees - by its own box, turned with it: its
                # box in the model's axes took in the line, and "0 LDU - tight" was said of a run with room)
                for jj, q in enumerate(Q):
                    ob_ = own_box(int(q))
                    if ob_ is not None:
                        lo_q, hi_q, Rq, tq = ob_
                        Wl = (W - tq) @ Rq
                        dist[jj] = np.linalg.norm(np.maximum(np.maximum(lo_q - Wl, 0.0), Wl - hi_q), axis=1)
                idx = dist.argmin(1)
                for jj, q in enumerate(Q):
                    q = int(q)
                    g = float(dist[jj, idx[jj]])
                    rec = near_over if float(thi[q][1]) <= top + 0.5 else near_side
                    if rec["ldu"] is None or g < rec["ldu"] - 1e-6:
                        rec.update(ldu=round(g, 1), after_studs=round(d / 20.0, 1), part=owners[q], what=what(q),
                                   vehicle=v["id"], its_part=owners[int(Pk[idx[jj]])],
                                   its_what=what(int(Pk[idx[jj]])))
            # each axle's middle, from the middle of the track (+ toward the vehicle's own +z side)
            zv = M[:3, :3] @ v["F0"][:3, 2]
            for ai, a in enumerate(v["axles"]):
                c = axle_at(v, a, M, a["s0"] + d)
                sv_, off, _ = path.project(c, near=a["s0"] + d, window=120.0)
                left = np.cross(np.array([0.0, -1.0, 0.0]), path.tangent(sv_))
                o = off if float(left @ zv) >= 0 else -off
                key_ = (v["id"], ai)
                if key_ not in worst or abs(o - v["o0"][ai]) > abs(worst[key_][0] - v["o0"][ai]):
                    worst[key_] = (o, d, c)

    # ---- the points it passes
    points = []
    for s0, s1, k_, w_, f_ in path.segs:
        g = net.geo[k_]
        if len(g["ends"]) != 3 or s0 < front - 1.0 or s0 > front + clear_for:
            continue
        way = g["ways"][w_]
        enter = way["a"] if f_ else way["b"]
        common = [e for e in range(3) if sum(1 for x in g["ways"] if e in (x["a"], x["b"])) == 2]
        facing = bool(common) and enter == common[0]
        row = dict(piece=owners[k_], part=str(insts[k_].part).removesuffix(".dat"),
                   after_studs=round(max(0.0, s0 - front) / 20.0, 1),
                   goes="branching" if way["turn"] > 1.0 else "straight")
        row["how"] = ("facing: it goes the way the point is set" if facing else
                      "trailing: it comes through from the " + row["goes"] + " side")
        points.append(row)

    # ---- what it comes to
    st = lambda x: f"{round(x / 20.0, 1):g} stud{'s' if abs(x - 20.0) > 1e-6 else ''}"
    wrows = []
    for v in vehicles:
        for ai, a in enumerate(v["axles"]):
            o0 = v["o0"][ai]
            off, d, c = worst.get((v["id"], ai), (o0, 0.0, None))
            r_ = room.get((v["id"], ai))
            far = off if abs(off) >= abs(o0) else o0
            row = dict(vehicle=v["id"], axle=ai + 1, parts=sorted({owners[k] for k in a["ks"]})[:4],
                       what=what(a["ks"][0]), most_off_the_middle_ldu=round(abs(far), 1),
                       **({"on_a_bogie_that_turns": True} if v["turns"][a["bogie"]] else {}))
            if abs(far) >= 0.1:
                row["after_studs"] = round((d if abs(off) >= abs(o0) else 0.0) / 20.0, 1)
            if r_ == "on":
                row["a_flange_on_a_rail_where_it_stands"] = True
                row["off_the_middle_where_it_stands_ldu"] = round(abs(o0), 1)
            elif r_ is not None:
                # (the room is from where it stands: how far it goes from there, either way)
                dv = off - o0
                lr = r_[0] if dv > 0 else r_[1]
                row["room_that_way_ldu"] = lr
                if lr is not None and abs(dv) > lr + 0.3:
                    row["rides_up_on_the_rail"] = True
            wrows.append(row)
    rides_up = [r_ for r_ in wrows if r_.get("rides_up_on_the_rail") or r_.get("a_flange_on_a_rail_where_it_stands")]
    moved_any = [v for v in vehicles if np.linalg.norm(v["seated"]["moved_ldu"]) > 0.3
                 or abs(v["seated"]["turned_degrees"]) > 0.2]
    if seat and moved_any:
        says.append("put on the rails first: " + ", ".join(
            f"{v['id']} moved {v['seated']['moved_ldu']} LDU" +
            (f" and turned {v['seated']['turned_degrees']:g} degrees" if abs(v['seated']['turned_degrees']) > 0.2
             else "") for v in moved_any[:4]))
    way_ = tname if isinstance(tname, str) else "that way"
    if D <= 0:
        says.append("it stands on the rails (studs=0: not run)")
    elif hits:
        h0 = hits[0]
        says.append((f"{h0['vehicle']} runs into {h0['runs_into']} ({h0['what']}) at once" if clear_for <= 0 else
                     f"it runs {st(clear_for)} {way_}, then {h0['vehicle']} runs into {h0['runs_into']} "
                     f"({h0['what']})") + f" with {h0['with_its']} ({h0['its_what']}) - nothing further was "
                                          f"followed")
    elif ended is not None:
        says.append(f"it runs {st(ended)} {way_} clear: there the track ends ahead of it")
    else:
        says.append(f"it runs {st(D)} {way_}{' (' + how_far + ')' if how_far else ''} clear of everything")
    if stand_into:
        s0_ = stand_into[0]
        says.append(f"{s0_['vehicle']} and {s0_['into']} stand into each other where they stand ({s0_['part']}, "
                    f"{s0_['what']}, in {s0_['its_part']}, {s0_['its_what']}): set them further apart - parts that "
                    f"only meet, magnets face to face, are no collision")
    if touch:
        t0 = touch[0]
        says.append(f"{t0['vehicle']} and {t0['touches']} touch after {t0['after_studs']:g} studs "
                    f"({t0['what']} on {t0['its_what']})")
    if near_side["ldu"] is not None:
        says.append(f"closest beside the line: {near_side['ldu']:g} LDU from {near_side['vehicle']} to "
                    f"{near_side['part']} ({near_side['what']}) after {near_side['after_studs']:g} studs"
                    + (" - tight" if near_side["ldu"] < TIGHT else ""))
    if near_over["ldu"] is not None:
        says.append(f"closest over it: {near_over['ldu']:g} LDU under {near_over['part']} ({near_over['what']})")
    if rides_up:
        r0 = rides_up[0]
        fix = ("a wheelbase too long and rigid for the curve: put the axles on bogies that turn, or leave the "
               "middle wheels without flanges")
        if r0.get("a_flange_on_a_rail_where_it_stands"):
            says.append(f"axle {r0['axle']} of {r0['vehicle']} ({r0['what']}) stands "
                        f"{r0['off_the_middle_where_it_stands_ldu']:g} LDU off the middle of the track where it is, "
                        f"a flange on a rail - {fix}")
        else:
            says.append(f"axle {r0['axle']} of {r0['vehicle']} ({r0['what']}) is pulled "
                        f"{r0['most_off_the_middle_ldu']:g} LDU off the middle of the track after "
                        f"{r0['after_studs']:g} studs, more than the {r0['room_that_way_ldu']:g} its flanges have: "
                        f"it would ride up on the rail - {fix}")
    for vid, k, n_on in bare[:3]:
        says.append(f"{owners[k]} in {vid} ({what(k)}) has {'no wheels' if not n_on else 'one wheel'} on an axle "
                    f"tube: it rides on nothing there - an axle 6 (3706) goes through each of its two tubes and a "
                    f"train wheel 55423 on each end, as the motor comes")
    fam = {net.geo[k]["family"] for k in net.k}
    out = dict(says="; ".join(says) + ".", train=[v["id"] for v in vehicles], toward=tname,
               **({"chosen": chose} if chose else {}), studs=round(D / 20.0, 1),
               clear_for_studs=round(clear_for / 20.0, 1), runs_into=hits)
    if touch:
        out["vehicles_touch"] = touch
    if stand_into:
        out["vehicles_stand_into_each_other"] = stand_into[:6]
    out["closest_beside"] = near_side if near_side["ldu"] is not None else None
    out["closest_over"] = near_over if near_over["ldu"] is not None else None
    out["axles"] = wrows
    if bare:
        out["motors_without_wheels"] = [dict(vehicle=vid, part=owners[k], wheels_on_a_tube=n_on)
                                        for vid, k, n_on in bare]
    out["vehicles"] = [dict(vehicle=v["id"], name=v["name"], parts=len(v["ks"]), axles=len(v["axles"]),
                            carried_by=(("two bogies that turn" if v["turns"][0] and v["turns"][-1] else
                                         "two bogies, fixed to it" if not any(v["turns"]) else
                                         "two bogies, one of them turning") if len(v["bogies"]) >= 2 else
                                        "its first and last axles" if len(v["carry"]) > 1 else "one axle"),
                            **({"between_them_ldu": round(v["chord"], 1)} if len(v["carry"]) > 1 else {}),
                            on_the_rails=v["seated"],
                            **({"riders": sorted({owners[k] for k in v["riders"]})[:12]} if v.get("riders") else {}))
                       for v in vehicles]
    out["line"] = dict(pieces=len(net.k), ahead=("the track ends" if why_f == "end" else "goes on"),
                       points=points[:12])
    if net.gaps:
        out["line"]["ends_that_do_not_meet"] = [dict(pieces=[a, b], apart_ldu=g) for a, b, g in net.gaps[:6]]
        if not gap:
            out["line"]["across_a_gap"] = ("gap=<LDU> takes it across ends in line with each other that far apart "
                                           "(a turntable's deck and the tracks round it)")
    if net.crossed:
        out["line"]["gaps_crossed"] = [dict(pieces=[a, b], apart_ldu=g) for a, b, g in net.crossed[:6]]
    if overlaps0:
        out["overlapping_at_the_start"] = overlaps0[:6]
    out["rails"] = RAILS_9V if "9v" in fam else RAILS_COASTER
    if apply:
        to = clear_for if D > 0 else 0.0
        Ms = [pose(v, to) for v in vehicles]
        if any(M is None for M in Ms):
            Ms, to = [v["M0"] for v in vehicles], 0.0
        s._snapshot()
        for v, M in zip(vehicles, Ms):
            for rid in v["move"]:
                r_ = s.find(rid, mname)
                r_.m = M @ np.asarray(r_.m, float)
        s._doc_cache = None
        out["moved"] = (f"left on the rails {st(to)} along: one undo() takes it back" if to > 0 else
                        "left standing on the rails where it was: one undo() takes it back")
    return out
