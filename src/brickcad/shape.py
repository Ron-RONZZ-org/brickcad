"""What a body's designer asks before the parts are there.

sweep(): a leaf - a door, a cover, a flap; parts that are placed, or a slab standing for parts that are not -
turned about a line on which no hinge is built yet: how far it goes each way, what it meets, everything that
stands in its way up to the angle wanted, and what holds it now. hinge_places(): the lines on which a pin
could carry it, each with how far the leaf opens on it.

Nothing here needs a joint: the leaf is whatever the caller names, the rest of the model stands still. (A
door hinged at a guess opened 17 degrees - the windscreen frame was in its way - and was built twice more
before it opened 70: travel() could say so only once the hinge was in.)"""
from __future__ import annotations

import copy
import math

import numpy as np

COARSE = 3.0            # degrees between two looks of a sweep
FINE = 0.25             # ... and to what an end is narrowed down
HELD_WITHIN = 10.0      # a pair that a joint off the line holds runs into itself within this many degrees
INTO = 0.45             # two parts are into each other when their meshes shrunk by this much still meet (0.9 LDU)
SLAB = "__slab__"

_AX = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
_WAYS = {"up": (0.0, -1.0, 0.0), "down": (0.0, 1.0, 0.0), "+x": (1.0, 0.0, 0.0), "-x": (-1.0, 0.0, 0.0),
         "+y": (0.0, 1.0, 0.0), "-y": (0.0, -1.0, 0.0), "+z": (0.0, 0.0, 1.0), "-z": (0.0, 0.0, -1.0)}


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        raise ValueError("a direction of length 0")
    return v / n


def _rot(u, deg: float) -> np.ndarray:
    u = _unit(u)
    a = math.radians(deg)
    K = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]])
    return np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * (K @ K)


def about_line(p, u, deg: float) -> np.ndarray:
    """4x4: a turn of `deg` degrees about the line through p along u (right-handed)."""
    M = np.eye(4)
    M[:3, :3] = _rot(u, deg)
    M[:3, 3] = np.asarray(p, float) - M[:3, :3] @ np.asarray(p, float)
    return M


def _way(v) -> str:
    """A direction in words: -y is up."""
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return "nowhere"
    v = v / n
    names = (("to +x", "to -x"), ("down", "up"), ("to +z", "to -z"))
    order = sorted(range(3), key=lambda i: -abs(v[i]))
    out = [names[i][0 if v[i] > 0 else 1] for i in order if abs(v[i]) >= 0.35]
    return " and ".join(out)


def _line(s, about, axis, at, model):
    """The line to turn about: (a point on it, its direction, what it was named by)."""
    if about:
        row = s.conn_row(str(about), model)
        return np.asarray(row["at"], float), _unit(row["axis"]), str(about)
    if axis is None or at is None:
        raise ValueError("the line to turn about: about=\"p12:c3\" (a hole: the line through it), or "
                         "axis=\"x\" | \"y\" | \"z\" | [dx, dy, dz] with at=[x, y, z] (a point on the line; a "
                         "connector \"p12:c3\" stands for its place)")
    u = _AX[axis.lower()] if isinstance(axis, str) else axis
    p = s.conn_row(at, model)["at"] if isinstance(at, str) else at
    return np.asarray(p, float), _unit(u), None


def _box_flat(size):
    """A slab of `size` about its own middle, as a part's triangles."""
    from .ldraw import Flat
    h = np.asarray(size, float) / 2.0
    c = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    tris = []
    for q in quads:
        a, b, c_, d = (c[i] for i in q)
        n = np.cross(b - a, c_ - a)
        if float(n @ (a + b + c_ + d)) < 0:              # outward
            b, d = d, b
        tris += [[a, b, c_], [a, c_, d]]
    tris = np.array(tris, float)
    return Flat(tris, np.full(len(tris), 16, np.int64), np.ones(len(tris), bool), np.zeros((0, 2, 3)),
                np.zeros(0, np.int64))


class _Scene:
    """The model's parts as they stand, a leaf among them, and the question whether the leaf turned about a
    line is into anything."""

    def __init__(self, s, parts, inside, slab, model, need_leaf=True):
        from .collide import Collider
        from .document import Instance
        self.s = s
        self.mname = s._model_name(model) if model else s.main
        insts, owners, rep = s._report(self.mname, False)
        self.insts, self.owners, self.rep = list(insts), list(owners), rep
        self.scope = scope = s.doc().scope
        self.slab = None
        ks = []
        for pid in parts or ():
            hit = [k for k, o in enumerate(self.owners) if o == pid or o.startswith(str(pid) + ".")]
            if not hit:
                gone = getattr(s, "_now_in_pieces", lambda _r: "")(pid)
                raise KeyError(gone or f"no part {pid!r} in {self.mname}")
            ks += hit
        solid = [i.role in ("part", "chain") for i in self.insts]
        if inside is not None:
            lo, hi = np.minimum(inside[0], inside[1]), np.maximum(inside[0], inside[1])
            for k, ins in enumerate(self.insts):
                if solid[k] and bool(np.all(ins.m[:3, 3] >= lo - 1e-6) and np.all(ins.m[:3, 3] <= hi + 1e-6)):
                    ks.append(k)
        if slab is not None:
            lo, hi = np.minimum(slab[0], slab[1]), np.maximum(slab[0], slab[1])
            if float(np.min(hi - lo)) < 1.0:
                raise ValueError("slab=[[x0, y0, z0], [x1, y1, z1]]: two opposite corners of a box that stands "
                                 "for the leaf - it has no thickness along one axis")
            m = np.eye(4)
            m[:3, 3] = (lo + hi) / 2.0
            self.slab = _box_flat(hi - lo)
            self.insts.append(Instance(SLAB, 4, m, (), 0, 0, False, "part"))
            self.owners.append("slab")
            solid.append(True)
            ks.append(len(self.insts) - 1)
        self.leaf = sorted(set(ks))
        if not self.leaf and need_leaf:
            raise ValueError("what turns: parts=[ids] (a placed submodel's id stands for all its parts), "
                             "inside=[[x0, y0, z0], [x1, y1, z1]] (every part whose origin is in that box), or "
                             "slab=[[x0, y0, z0], [x1, y1, z1]] (a box standing for parts not built yet)")
        self.solid = np.array(solid)
        self.is_leaf = np.zeros(len(self.insts), bool)
        self.is_leaf[self.leaf] = True
        flat_of = lambda ins: self.slab if ins.part == SLAB else scope.flat(ins.part)
        self.flat_of = flat_of
        self.col = Collider(flat_of, s.an.cache)
        self.keys = [("slab", tuple(np.round(self.slab.bbox()[1], 3))) if i.part == SLAB else s.an._key(scope, i.part)
                     for i in self.insts]
        self.corners = {}
        n = len(self.insts)
        self.lo0, self.hi0 = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
        for k, ins in enumerate(self.insts):
            if self.solid[k]:
                self.lo0[k], self.hi0[k] = self.box(k, ins.m)
        self.fixed = self.solid & ~self.is_leaf
        # into each other as built: not what the turn runs into
        self.built = set()
        for c in rep.collisions:
            if c.kind == "collision" and self.is_leaf[c.a] != self.is_leaf[c.b]:
                self.built.add((min(c.a, c.b), max(c.a, c.b)))
        for ka in self.leaf:
            if self.insts[ka].part != SLAB:
                continue
            for kb in self.near(ka, self.insts[ka].m):
                if self.col.test(self.insts[ka], self.insts[kb], self.keys[ka], self.keys[kb], delta=INTO) is not None:
                    self.built.add((min(ka, kb), max(ka, kb)))

    def box(self, k, m):
        if k not in self.corners:
            f = self.flat_of(self.insts[k])
            lo, hi = f.bbox() if f is not None and len(f.tris) else (np.zeros(3), np.zeros(3))
            self.corners[k] = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                                        for z in (lo[2], hi[2])])
        c = self.corners[k] @ m[:3, :3].T + m[:3, 3]
        return c.min(0), c.max(0)

    def near(self, ka, m):
        lo, hi = self.box(ka, m)
        return [int(k) for k in np.where(self.fixed & (self.lo0 <= hi).all(1) & (self.hi0 >= lo).all(1))[0]]

    def moved(self, k, A):
        c = copy.copy(self.insts[k])
        c.m = A @ self.insts[k].m
        return c

    def into(self, A, skip=(), only=None) -> list:
        """The pairs (leaf part, standing part) that are into each other with the leaf moved by A."""
        out = []
        for ka in self.leaf:
            ia = self.moved(ka, A)
            for kb in self.near(ka, ia.m):
                pr = (min(ka, kb), max(ka, kb))
                if pr in skip or (only is not None and pr not in only):
                    continue
                if self.col.test(ia, self.insts[kb], self.keys[ka], self.keys[kb], delta=INTO) is not None:
                    out.append(pr)
        return out

    def touch(self, A, pr):
        ka, kb = (pr if self.is_leaf[pr[0]] else pr[::-1])
        try:
            pts = self.col.test(self.moved(ka, A), self.insts[kb], self.keys[ka], self.keys[kb], delta=INTO,
                                max_contacts=4)
        except Exception:
            pts = None
        return np.mean(np.array(pts), axis=0) if pts else None

    def name(self, k) -> str:
        return self.owners[k] or f"#{k}"

    def what(self, k) -> str:
        p = self.insts[k].part
        return "the slab" if p == SLAB else p.removesuffix(".dat")

    def ties(self, p, u):
        """The joints between the leaf and what stands: those on the line (the leaf turns on them), and
        those off it (they hold the leaf where it is)."""
        on, off = [], []
        for j in self.rep.joints:
            if j.kind in ("align", "contact") or j.a >= len(self.is_leaf) or j.b >= len(self.is_leaf):
                continue
            if self.is_leaf[j.a] == self.is_leaf[j.b]:
                continue
            coax = False
            if j.axis is not None and j.point is not None and j.kind not in ("fixed", "stud"):
                d = _unit(j.axis)
                w = np.asarray(j.point, float) - p
                coax = abs(float(d @ u)) > 0.9995 and float(np.linalg.norm(w - (w @ u) * u)) < 0.6
            if j.kind == "ball" and j.point is not None:
                w = np.asarray(j.point, float) - p
                coax = float(np.linalg.norm(w - (w @ u) * u)) < 0.6
            (on if coax else off).append(j)
        return on, off


def _leg(sc, p, u, sign, most, skip, held, want=None):
    """One way of a sweep. -> (how far the leaf turns before it is into something, the pair that ends it or
    None, [(part that stands, from which angle, the leaf's part)] for everything met up to `want`)."""
    state = {}
    prev, end, pair = 0.0, None, None
    met = {}
    limit = most
    th = 0.0
    while th < limit - 1e-9:
        th = min(th + COARSE, limit)
        if want is not None and end is not None and th > want + COARSE:
            break                                       # (past what is wanted nothing more is asked)
        A = about_line(p, u, sign * th)
        now = sc.into(A, skip)
        real = []
        for pr in now:
            if pr in held:
                st = state.get(pr)
                if st is None and th <= HELD_WITHIN:
                    state[pr] = "in"
                    continue
                if st == "in":
                    continue
            real.append(pr)
        for pr in held:
            if state.get(pr) == "in" and pr not in now:
                state[pr] = "out"
        if real and end is None:
            lo, hi = prev, th
            first = real
            while hi - lo > FINE:
                mid = (lo + hi) / 2.0
                got = sc.into(about_line(p, u, sign * mid), skip, only=set(real))
                if got:
                    hi, first = mid, got
                else:
                    lo = mid
            end, pair = lo, (first[0], about_line(p, u, sign * hi))
            if want is None:
                break
        if want is not None and th <= want + COARSE:
            for pr in real:
                kb = pr[0] if not sc.is_leaf[pr[0]] else pr[1]
                ka = pr[1] if kb == pr[0] else pr[0]
                if kb not in met:
                    met[kb] = (th if end is None or kb != (pair[0][0] if not sc.is_leaf[pair[0][0]] else pair[0][1])
                               else end, ka)
        prev = th
    return (limit if end is None else end), pair, [(kb, a, ka) for kb, (a, ka) in sorted(met.items(), key=lambda x: x[1][0])]


def _end_row(sc, far, pair, most):
    if pair is None:
        return dict(free=True, says=f"nothing in its way up to {most:g} degrees")
    pr, A = pair
    ka, kb = (pr if sc.is_leaf[pr[0]] else pr[::-1])
    pt = sc.touch(A, pr)
    return dict(at_deg=round(far, 1), leaf_part=sc.name(ka), meets=sc.name(kb), parts=[sc.what(ka), sc.what(kb)],
                **({"where": [round(float(v), 1) for v in pt]} if pt is not None else {}))


def sweep(s, parts=None, about=None, axis=None, at=None, toward=None, want=None, inside=None, slab=None,
          model=None, picture=None, lat=30.0, lon=45.0, most=180.0) -> dict:
    """A leaf turned about a line, the rest of the model standing still - see the module's head."""
    sc = _Scene(s, parts, inside, slab, model)
    p, u, named = _line(s, about, axis, at, model)
    pts = np.array([sc.insts[k].m[:3, 3] for k in sc.leaf])
    lo_, hi_ = np.array([sc.box(k, sc.insts[k].m) for k in sc.leaf]).transpose(1, 0, 2)
    mid = (lo_.min(0) + hi_.max(0)) / 2.0
    w = mid - p
    arm = w - (w @ u) * u                               # from the line to the leaf's middle
    if float(np.linalg.norm(arm)) < 1.0:
        far = max(pts, key=lambda q: float(np.linalg.norm((q - p) - ((q - p) @ u) * u)))
        arm = (far - p) - ((far - p) @ u) * u
    go = np.cross(u, arm)                               # the way the leaf's middle goes at a positive angle
    if toward is not None:
        t = _unit(_WAYS[toward.lower()] if isinstance(toward, str) else toward)
        if float(np.linalg.norm(go)) < 1e-6:
            raise ValueError("the leaf's middle is on the line itself: it goes nowhere as it turns")
        if float(go @ t) < 0:
            u, go = -u, -go
    on, off = sc.ties(p, u)
    pk = lambda j: (min(j.a, j.b), max(j.a, j.b))
    skip = set(sc.built) | {pk(j) for j in on}
    held = {pk(j) for j in off} - skip
    out = dict(leaf=dict(parts=len(sc.leaf), ids=sorted({sc.name(k).split(".")[0] for k in sc.leaf})[:12]),
               line=dict(at=[round(float(v), 1) for v in p], along=[round(float(v), 3) for v in u],
                         **({"through": named} if named else {})),
               positive_is=f"the leaf's middle going {_way(go)}" if float(np.linalg.norm(go)) > 1e-6 else
               "the leaf turning on itself")
    wsign = 1.0 if want is None or want >= 0 else -1.0
    hi_far, hi_pair, hi_met = _leg(sc, p, u, 1.0, most, skip, held, abs(want) if want is not None and wsign > 0 else None)
    lo_far, lo_pair, lo_met = _leg(sc, p, u, -1.0, most, skip, held, abs(want) if want is not None and wsign < 0 else None)
    out["free"] = [-round(lo_far, 1), round(hi_far, 1)]
    out["ends"] = dict(low=_end_row(sc, -lo_far, lo_pair, most), high=_end_row(sc, hi_far, hi_pair, most))
    if want is not None:
        met = hi_met if wsign > 0 else lo_met
        reach = (hi_far if wsign > 0 else lo_far) >= abs(want) - FINE
        out["want"] = dict(deg=want, reached=bool(reach),
                           in_the_way=[dict(part=sc.name(kb), is_a=sc.what(kb), from_deg=round(wsign * a, 1),
                                            leaf_part=sc.name(ka)) for kb, a, ka in met][:30])
        if not reach:
            out["want"]["says"] = ((f"{len(met)} parts stand" if len(met) != 1 else "1 part stands")
                                   + f" in the leaf's way between {wsign * (hi_far if wsign > 0 else lo_far):.0f} "
                                   f"and {want:g} degrees: " + ("these, or the leaf's parts that meet them, have"
                                                                if len(met) != 1 else "it, or the leaf's part that meets it, has")
                                   + " to go elsewhere - or the line does (hinge_places() tries the others)")
    if on:
        out["turns_on"] = [dict(leaf_part=sc.name(j.a if sc.is_leaf[j.a] else j.b),
                                to=sc.name(j.b if sc.is_leaf[j.a] else j.a), joint=j.kind) for j in on][:8]
    else:
        out["turns_on"] = []
        out["no_hinge_yet"] = ("nothing joins the leaf to the rest on this line: a pin through a hole of each on "
                               "it makes the hinge (hinge_places() lists the lines that have both)")
    if off:
        seen, rows = set(), []
        for j in off:
            a, b = (j.a, j.b) if sc.is_leaf[j.a] else (j.b, j.a)
            if (a, b) in seen:
                continue
            seen.add((a, b))
            rows.append(dict(leaf_part=sc.name(a), to=sc.name(b), joint=j.kind,
                             **({"at": [round(float(v), 1) for v in j.point]} if j.point is not None else {})))
        out["held_now_by"] = rows[:20]
        out["held_says"] = (f"{len(rows)} joints off the line hold the leaf to the rest as the model stands: with "
                            "them it does not turn at all. The angles above are what it does once they are out")
    if sc.built:
        out["into_each_other_as_built"] = [[sc.name(a), sc.name(b)] for a, b in sorted(sc.built)][:10]
    # the room the leaf goes through, as a box
    span = []
    for th in np.arange(-lo_far, hi_far + 1e-6, 6.0).tolist() + [hi_far]:
        A = about_line(p, u, th)
        for k in sc.leaf:
            span.append(sc.box(k, A @ sc.insts[k].m))
    span = np.array(span)
    out["goes_through"] = dict(box=[[round(float(v), 1) for v in span[:, 0].min(0)],
                                    [round(float(v), 1) for v in span[:, 1].max(0)]],
                               means="the box round every place the leaf is in between its two ends")
    if picture:
        from . import motion
        poses, labels = [], []
        for th, lab in ((0.0, "as it stands"), (hi_far, f"{hi_far:+.0f} degrees"), (-lo_far, f"{-lo_far:+.0f} degrees")):
            if poses and abs(th) < 1.0:
                continue
            A = about_line(p, u, th)
            poses.append([sc.moved(k, A) if sc.is_leaf[k] else ins for k, ins in enumerate(sc.insts)
                          if ins.part != SLAB])
            labels.append(lab)
        try:
            out["picture"] = motion.sheet(s, sc.insts, sc.scope, poses, labels, picture,
                                          moving={k for k in sc.leaf if sc.insts[k].part != SLAB}, lat=lat, lon=lon)
        except Exception as e:
            out["picture_error"] = repr(e)[:160]
    return out


def _holes(sc, ks):
    """The round and cross holes of the parts `ks` where they stand: (k, connector number, what, its middle,
    direction, length)."""
    from .session import _what
    out = []
    cdb = sc.s.an.cdb
    for k in ks:
        ins = sc.insts[k]
        if ins.part == SLAB:
            continue
        try:
            cs = cdb.of(ins.part, sc.scope)
        except Exception:
            continue
        for i, c in enumerate(cs):
            what = _what(c)
            if what not in ("pin hole", "axle hole"):
                continue
            mid = np.asarray(c.origin, float) + np.asarray(c.axis, float) * (c.s0 + c.total / 2)
            out.append((k, i, what, ins.m[:3, :3] @ mid + ins.m[:3, 3], _unit(ins.m[:3, :3] @ np.asarray(c.axis, float)),
                        float(c.total)))
    return out


def hinge_places(s, parts=None, toward=None, want=None, axis=None, inside=None, slab=None, model=None, limit=8,
                 most=180.0) -> dict:
    """The lines a leaf could turn on: a hole of the leaf and a hole of what stands on one line, each with
    how far the leaf goes on it."""
    sc = _Scene(s, parts, inside, slab, model)
    lo_, hi_ = np.array([sc.box(k, sc.insts[k].m) for k in sc.leaf]).transpose(1, 0, 2)
    lo, hi = lo_.min(0), hi_.max(0)
    mid = (lo + hi) / 2.0
    near = [int(k) for k in np.where(sc.fixed & (sc.lo0 <= hi + 25.0).all(1) & (sc.hi0 >= lo - 25.0).all(1))[0]]
    want_dir = None
    if axis is not None:
        want_dir = _unit(_AX[axis.lower()] if isinstance(axis, str) else axis)
    lines = {}

    def key(pt, d):
        d = d if (d[np.argmax(np.abs(d))] > 0) else -d
        w = pt - (pt @ d) * d
        return tuple(np.round(d, 2)) + tuple(np.round(w * 2.0) / 2.0), d, w

    for side, ks in (("leaf", sc.leaf), ("body", near)):
        for k, i, what, pt, d, _ in _holes(sc, ks):
            if want_dir is not None and abs(float(d @ want_dir)) < 0.9995:
                continue
            kk, d0, w0 = key(pt, d)
            row = lines.setdefault(kk, dict(d=d0, w=w0, leaf=[], body=[]))
            row[side].append((k, i, what, float(pt @ d0)))
    cands = []
    for row in lines.values():
        if not row["leaf"] and not (row["body"] and (want_dir is not None or slab is not None)):
            continue
        if row["leaf"] and not row["body"] and want_dir is None:
            continue
        ts = [t for _, _, _, t in row["leaf"] + row["body"]]
        p = row["w"] + row["d"] * (sum(ts) / len(ts))
        # a hinge on the far side of the leaf's middle is as good as one on the near side: none is left out
        w = mid - p
        arm = float(np.linalg.norm(w - (w @ row["d"]) * row["d"]))
        both = bool(row["leaf"] and row["body"])
        cands.append((0 if both else 1, -arm, p, row))
    cands.sort(key=lambda c: (c[0], c[1]))
    rows = []
    for _, narm, p, row in cands[:40]:
        u = row["d"].copy()
        w = mid - p
        go = np.cross(u, w - (w @ u) * u)
        if toward is not None and float(np.linalg.norm(go)) > 1e-6:
            t = _unit(_WAYS[toward.lower()] if isinstance(toward, str) else toward)
            if float(go @ t) < 0:
                u, go = -u, -go
            if abs(float(_unit(go) @ t)) < 0.3:
                continue                                 # this line does not take the leaf's middle that way
        on, off = sc.ties(p, u)
        pk = lambda j: (min(j.a, j.b), max(j.a, j.b))
        skip = set(sc.built) | {pk(j) for j in on}
        held = {pk(j) for j in off} - skip
        hi_far, hi_pair, _ = _leg(sc, p, u, 1.0, most, skip, held)
        lo_far, lo_pair, _ = (0.0, None, None) if toward is not None else _leg(sc, p, u, -1.0, most, skip, held)
        ref = lambda k, i: f"{sc.name(k)}:c{i}"
        r = dict(line=dict(at=[round(float(v), 1) for v in p], along=[round(float(v), 3) for v in u]),
                 opens=round(hi_far, 1) if toward is not None else [-round(lo_far, 1), round(hi_far, 1)],
                 positive_is=f"the leaf's middle going {_way(go)}",
                 from_the_leafs_middle=round(-narm, 1),
                 leaf_holes=[ref(k, i) for k, i, _, _ in sorted(row["leaf"], key=lambda x: x[3])][:6],
                 body_holes=[ref(k, i) for k, i, _, _ in sorted(row["body"], key=lambda x: x[3])][:6])
        if hi_pair is not None:
            e = _end_row(sc, hi_far, hi_pair, most)
            r["ends_against"] = dict(leaf_part=e["leaf_part"], meets=e["meets"], parts=e["parts"])
        if on:
            r["pinned_already"] = True
        if not row["leaf"]:
            r["needs"] = "a hole of the leaf on this line"
        elif not row["body"]:
            r["needs"] = "a hole of the body on this line"
        else:
            kinds = {w_ for _, _, w_, _ in row["leaf"]} | {w_ for _, _, w_, _ in row["body"]}
            r["takes"] = ("a pin through a hole of each (sweep(about=<one of these holes>) says more)"
                          if "pin hole" in kinds else
                          "axle holes only: an axle through both turns in neither - one side needs a round hole")
        rows.append(r)
    score = (lambda r: -r["opens"]) if toward is not None else (lambda r: -(r["opens"][1] - r["opens"][0]))
    rows.sort(key=lambda r: (1 if r.get("needs") else 0, score(r)))
    out = dict(leaf=dict(parts=len(sc.leaf), box=[[round(float(v), 1) for v in lo], [round(float(v), 1) for v in hi]]),
               n=len(rows), places=rows[:limit])
    if want is not None and toward is not None:
        ok = [r for r in rows if not r.get("needs") and r["opens"] >= abs(want) - FINE]
        out["reach_what_is_wanted"] = len(ok)
        if not ok:
            out["says"] = (f"on no line that has a hole of the leaf and a hole of the body does the leaf open "
                           f"{abs(want):g} degrees {toward}: the best is {rows[0]['opens'] if rows else 0} - "
                           "`ends_against` names what is in the way there")
    if not rows:
        out["says"] = ("no line with a hole of the leaf and a hole of what stands on it" +
                       ("" if axis is not None else ": axis=\"x\" | \"y\" | \"z\" lists the lines along that "
                        "direction that have a hole on one side only (the other side then needs one there)"))
    return out


# ------------------------------------------------------------------------------------------------ a part's holes
#
# hole_map(): where a part's holes are, which way each runs and at which face it opens - as rows, as a map of
# the part seen along each of its axes (one cell a stud; the part's outline, each hole that runs along that
# axis by its number), and as a picture with the numbers at the mouths. (Two designers of a car body put
# pins "into the wrong hole of two at that place": a panel has holes through its face, holes into its edges
# and channels, and connectors() gives them as one list of forty lines.)

_RASTER = {}
_FACE = {(0, 1): "+x", (0, -1): "-x", (1, 1): "+y (bottom)", (1, -1): "-y (top)", (2, 1): "+z", (2, -1): "-z"}


def raster(flat, key, ax: int, cell: float = 4.0):
    """A part seen along one of its own axes: (u0, v0, occ, top, bot) - which cells of `cell` LDU its surface
    covers, and the highest and lowest place of the surface over each along that axis (nan where none).
    u, v are the two other axes in their order (x, y, z)."""
    hit = _RASTER.get((key, ax, cell))
    if hit is not None:
        return hit
    tris = np.asarray(flat.tris, float)
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = np.clip(np.ceil(area / (cell * cell / 8.0)).astype(int), 1, 20000)
    idx = np.repeat(np.arange(len(tris)), n)
    rng = np.random.default_rng(0)
    r1, r2 = np.sqrt(rng.random(len(idx))), rng.random(len(idx))
    pts = a[idx] * (1 - r1)[:, None] + b[idx] * (r1 * (1 - r2))[:, None] + c[idx] * (r1 * r2)[:, None]
    pts = np.vstack([pts, tris.reshape(-1, 3)])
    iu, iv = [i for i in range(3) if i != ax]
    u0, v0 = math.floor(pts[:, iu].min() / cell) * cell, math.floor(pts[:, iv].min() / cell) * cell
    ku = np.floor((pts[:, iu] - u0) / cell).astype(int)
    kv = np.floor((pts[:, iv] - v0) / cell).astype(int)
    nu, nv = int(ku.max()) + 1, int(kv.max()) + 1
    top = np.full((nu, nv), -np.inf)
    bot = np.full((nu, nv), np.inf)
    np.maximum.at(top, (ku, kv), pts[:, ax])
    np.minimum.at(bot, (ku, kv), pts[:, ax])
    occ = np.isfinite(top)
    top[~occ] = np.nan
    bot[~occ] = np.nan
    out = (u0, v0, occ, top, bot)
    if len(_RASTER) > 400:
        _RASTER.clear()
    _RASTER[(key, ax, cell)] = out
    return out


def _mouths(tris, c, lo, hi):
    """The open ends of a hole: [(place, the way out of the part, the face of the part's box it is in or None,
    how far inside that face)], and whether each end is closed."""
    from .analysis import _closed_ends
    a = _unit(c.axis)
    e0 = np.asarray(c.origin, float) + np.asarray(c.axis, float) * c.s0
    e1 = np.asarray(c.origin, float) + np.asarray(c.axis, float) * (c.s0 + c.total)
    try:
        shut = _closed_ends(tris, c)
    except Exception:
        shut = (False, False)
    shut = (bool(shut[0] or c.capA), bool(shut[1] or c.capB))
    out = []
    for e, d, closed in ((e0, -a, shut[0]), (e1, a, shut[1])):
        if closed:
            continue
        ax = int(np.argmax(np.abs(d)))
        face, back = None, None
        if abs(d[ax]) > 0.99:
            sg = 1 if d[ax] > 0 else -1
            back = float((hi[ax] - e[ax]) if sg > 0 else (e[ax] - lo[ax]))
            face = _FACE[(ax, sg)]
        out.append((e, d, face, back))
    return out, shut


def hole_map(s, part, model=None, picture=None) -> dict:
    """A part's holes by the way they run and the face they open in - see above."""
    from .session import _what
    import re
    scope = s.doc().scope
    placed = None
    if re.fullmatch(r"p\d+(\.p\d+)*", str(part)):
        mname = s._model_name(model) if model else s.main
        insts, owners, _ = s._report(mname, False)
        k = next((k for k, o in enumerate(owners) if o == part), None)
        if k is None:
            raise KeyError(getattr(s, "_now_in_pieces", lambda _r: "")(part) or f"no part {part!r} in {mname}")
        placed, name = insts[k], insts[k].part
    else:
        name = s._part_name(part)
    flat = scope.flat(name)
    if flat is None or not len(flat.tris):
        raise KeyError(f"{part!r} has no shape in the library")
    tris = np.asarray(flat.tris, float)
    lo, hi = flat.bbox()
    cs = s.an.cdb.of(name, scope) or []
    key = s.an._key(scope, name)
    ref = (lambda i: f"{part}:c{i}") if placed is not None else (lambda i: f"c{i}")
    rows, by_axis = [], {0: [], 1: [], 2: []}
    for i, c in enumerate(cs):
        if c.kind != "cyl" or c.male:
            continue
        what = _what(c)
        a = _unit(c.axis)
        mid = np.asarray(c.origin, float) + np.asarray(c.axis, float) * (c.s0 + c.total / 2)
        mouths, shut = _mouths(tris, c, lo, hi)
        ax = int(np.argmax(np.abs(a)))
        straight = abs(a[ax]) > 0.99
        row = dict(hole=ref(i), what=what, at=[round(float(v), 1) for v in mid],
                   runs=("along " + "xyz"[ax]) if straight else [round(float(v), 3) for v in a],
                   deep=round(float(c.total), 1))
        if len(mouths) == 2:
            row["opens"] = "at both ends" + (f": the {mouths[0][2]} and {mouths[1][2]} faces"
                                             if mouths[0][2] and mouths[1][2] and
                                             max(mouths[0][3], mouths[1][3]) < 2.5 else "")
        elif len(mouths) == 1:
            row["opens"] = (f"in the {mouths[0][2]} face only" if mouths[0][2] else "at one end only") + \
                           (f" ({mouths[0][3]:.0f} LDU inside it)" if mouths[0][3] is not None and mouths[0][3] >= 2.5 else "")
            row["blind"] = True
        else:
            row["opens"] = "closed at both ends"
        if any(m[3] is not None and m[3] >= 2.5 for m in mouths) and len(mouths) == 2:
            row["set_back"] = {m[2]: round(m[3], 1) for m in mouths if m[2] and m[3] >= 2.5}
        rows.append(row)
        if straight:
            by_axis[ax].append((i, mid, mouths))
    size = hi - lo
    out = dict(part=name.removesuffix(".dat"), title=_title(s, scope, name),
               size_ldu=[round(float(v), 1) for v in size], size_studs=[round(float(v) / 20.0, 1) for v in size],
               frame="the part's own: x, y, z as part_info and connectors give them; -y is its top")
    if placed is not None:
        R = placed.m[:3, :3]
        out["as_placed"] = {f"the part's +{n}": _way(R[:, j]).replace("to ", "the model's ")
                            for j, n in enumerate("xyz")}
    kinds = {}
    for r in rows:
        kinds.setdefault((r["what"], r["runs"] if isinstance(r["runs"], str) else "at an angle",
                          re.sub(r" \(\d+ LDU inside it\)", "", r["opens"])), []).append(r["hole"])
    out["in_short"] = [dict(n=len(v), what=k[0], runs=k[1], opens=k[2], holes=v if len(v) <= 14 else v[:14] + ["..."])
                       for k, v in sorted(kinds.items(), key=lambda x: (-len(x[1]), x[0]))]
    maps = []
    for ax in (1, 0, 2):
        if not by_axis[ax]:
            continue
        maps.append(_map(flat, key, ax, by_axis[ax], lo, hi))
    out["maps"] = maps
    out["maps_read"] = ("each map is the part seen along one axis, a cell a stud: ## its material, a number the "
                        "hole c<number> that runs along that axis there (a hole in the list and not on a map "
                        "runs at an angle)")
    out["holes"] = rows
    others = [dict(connector=ref(i), what=_what(c)) for i, c in enumerate(cs) if not (c.kind == "cyl" and not c.male)]
    if others:
        cnt = {}
        for o in others:
            cnt.setdefault(o["what"], []).append(o["connector"])
        out["other_connectors"] = [dict(n=len(v), what=k, first=v[:6]) for k, v in cnt.items()]
    if picture:
        try:
            out["picture"] = _hole_picture(s, scope, name, cs, tris, lo, hi, picture)
            out["picture_shows"] = ("the part from the front right, from the back left and from below, the number "
                                    "of each hole at its mouth (a hole open at both ends has it at both)")
        except Exception as e:
            out["picture_error"] = repr(e)[:200]
    return out


def _title(s, scope, name) -> str:
    try:
        return s.an.title_of(type("I", (), {"part": name})(), scope)
    except Exception:
        try:
            return s.lib.title(name)
        except Exception:
            return ""


def _map(flat, key, ax, holes, lo, hi) -> dict:
    """The part seen along axis `ax`, a cell a stud, holes that run along it by their numbers."""
    iu, iv = [i for i in range(3) if i != ax]
    u0, v0, occ, _, _ = raster(flat, key, ax)
    # the grid's origin: where most of these holes are in the middle of a cell
    def start(i, vals, least):
        r = np.array([v % 20.0 for v in vals])
        best = max(set(np.round(r, 1).tolist()), key=lambda x: int(np.sum(np.abs(r - x) < 0.6)))
        g0 = best - 10.0
        return g0 + 20.0 * math.floor((least - g0) / 20.0)
    gu = start(iu, [m[iu] for _, m, _ in holes], lo[iu])
    gv = start(iv, [m[iv] for _, m, _ in holes], lo[iv])
    nu = int(math.ceil((hi[iu] - gu) / 20.0 - 1e-6))
    nv = int(math.ceil((hi[iv] - gv) / 20.0 - 1e-6))
    cells = [["   . "] * nu for _ in range(nv)]
    sub = 4.0
    for ju in range(nu):
        for jv in range(nv):
            a0 = int(round((gu + 20.0 * ju - u0) / sub))
            b0 = int(round((gv + 20.0 * jv - v0) / sub))
            blk = occ[max(a0, 0):max(a0 + 5, 0), max(b0, 0):max(b0 + 5, 0)]
            f = float(blk.sum()) / 25.0
            cells[jv][ju] = "  ## " if f >= 0.5 else "   + " if f >= 0.12 else "   . "
    here = {}
    for i, m, mouths in holes:
        ju = int(math.floor((m[iu] - gu) / 20.0))
        jv = int(math.floor((m[iv] - gv) / 20.0))
        if 0 <= ju < nu and 0 <= jv < nv:
            here.setdefault((jv, ju), []).append(i)
    more = {}
    for (jv, ju), ids in here.items():
        cells[jv][ju] = f"{ids[0]:>4d} " if len(ids) == 1 else f"{ids[0]:>4d}*"
        if len(ids) > 1:
            more[f"c{ids[0]}*"] = [f"c{i}" for i in ids]
    un, vn = "xyz"[iu], "xyz"[iv]
    head = f"{vn}\\{un}".rjust(7) + "".join(f"{gu + 20.0 * j + 10.0:>5.0f}" for j in range(nu))
    lines = [head] + [f"{gv + 20.0 * j + 10.0:>6.0f} " + "".join(cells[j]) for j in range(nv)]
    seen = {1: "from above (down the part's +y): x to the right, z down the page",
            0: "from its +x end... along x: y down the page (the part's top is the first row), z to the right",
            2: "along z: x to the right, y down the page (the part's top is the first row)"}[ax]
    if ax == 0:
        # (rows y, columns z)
        seen = "along x: z to the right, y down the page (the part's top is the first row)"
        iu, iv = iv, iu
        un, vn = vn, un
        cells = [list(r) for r in zip(*cells)]
        nu, nv, gu, gv = nv, nu, gv, gu
        head = f"{vn}\\{un}".rjust(7) + "".join(f"{gu + 20.0 * j + 10.0:>5.0f}" for j in range(nu))
        lines = [head] + [f"{gv + 20.0 * j + 10.0:>6.0f} " + "".join(cells[j]) for j in range(nv)]
    out = dict(seen=seen, holes_run="along " + "xyz"[ax], map=lines)
    if more:
        out["several_in_one_cell"] = more
    return out


def _hole_picture(s, scope, name, cs, tris, lo, hi, path) -> str:
    from PIL import Image, ImageDraw
    from .document import Instance
    from .render import View, project
    from .session import _renderer
    ins = Instance(name, 71, np.eye(4), (), 0, 0, False, "part")
    box = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    W, H = 560, 440
    views = [(25.0, 35.0), (25.0, 215.0), (-35.0, 35.0)]
    sheet = Image.new("RGB", (W * len(views), H), "white")
    marks = []
    for i, c in enumerate(cs):
        if c.kind != "cyl" or c.male:
            continue
        mouths, _ = _mouths(tris, c, lo, hi)
        for e, d, _, _ in mouths:
            marks.append((i, e, d))
    for n, (la, lo_) in enumerate(views):
        v = View(la, lo_)
        img = _renderer(s).render([ins], scope, None, size=(W, H), view=v, bbox=box, ambient=0.62).convert("RGB")
        dr = ImageDraw.Draw(img)
        a, b = math.radians(la), math.radians(lo_)
        cam = np.array([math.cos(a) * math.sin(b), -math.sin(a), -math.cos(a) * math.cos(b)])   # toward the eye
        used = []
        for i, e, d in marks:
            if float(d @ cam) < 0.15:
                continue
            x, y = project([e + d * 1.0], box, (W, H), v)[0]
            for _ in range(6):                          # (two numbers on one spot: the later one a line lower)
                if all(abs(x - ux) > 16 or abs(y - uy) > 9 for ux, uy in used):
                    break
                y += 10
            used.append((x, y))
            t = str(i)
            w = 6 * len(t) + 4
            dr.rectangle([x - w / 2, y - 6, x + w / 2, y + 6], fill=(255, 255, 230), outline=(60, 60, 60))
            dr.text((x - w / 2 + 2, y - 6), t, fill=(0, 0, 0))
        sheet.paste(img, (W * n, 0))
    sheet.save(path)
    return str(path)


# ------------------------------------------------------------------------------------------- a leaf held at a tilt
#
# strut_places(): a leaf that hangs on a line of pins - a bonnet on two pins at its front edge, a windscreen
# frame on the scuttle, a roof panel - is held at a slope by a strut: a straight beam pinned to a hole of the
# leaf and a hole of the body, both along the line. Which beam between which two holes gives which slope is
# circle against circle; this lists the ones near the slope wanted and puts one in. (Every panel of two
# bodies made here lay flat on the grid: a slope had to be worked out by hand, and was not tried.)

BEAMS = {2: "43857", 3: "32523", 5: "32316", 7: "32524", 9: "40490", 11: "32525", 13: "41239", 15: "32278"}
THIN = {2: "41677", 3: "6632", 4: "32449", 5: "11478", 6: "32063", 7: "32065"}


def strut_places(s, parts=None, about=None, axis=None, at=None, want=0.0, toward=None, within=8.0, inside=None,
                 model=None, limit=8, place=None, color=None, thin=False, pin="2780") -> dict:
    sc = _Scene(s, parts, inside, None, model)
    p, u, named = _line(s, about, axis, at, model)
    lo_, hi_ = np.array([sc.box(k, sc.insts[k].m) for k in sc.leaf]).transpose(1, 0, 2)
    lo, hi = lo_.min(0), hi_.max(0)
    mid = (lo + hi) / 2.0
    w = mid - p
    go = np.cross(u, w - (w @ u) * u)
    if toward is not None and float(np.linalg.norm(go)) > 1e-6:
        t = _unit(_WAYS[toward.lower()] if isinstance(toward, str) else toward)
        if float(go @ t) < 0:
            u, go = -u, -go
    on, off = sc.ties(p, u)
    pk = lambda j: (min(j.a, j.b), max(j.a, j.b))
    skip = set(sc.built) | {pk(j) for j in on}
    held = {pk(j) for j in off} - skip
    used = set()
    for j in sc.rep.joints:
        if j.kind not in ("align", "contact"):
            used.add((j.a, j.ca))
            used.add((j.b, j.cb))
    table = THIN if thin else BEAMS
    wd = 10.0 if thin else 20.0
    reach = 20.0 * (max(table) - 1)
    near = [int(k) for k in np.where(sc.fixed & (sc.lo0 <= hi + reach).all(1) & (sc.hi0 >= lo - reach).all(1))[0]]
    par = lambda rows: [r for r in rows if abs(float(r[4] @ u)) > 0.9995 and r[2] == "pin hole" and (r[0], r[1]) not in used]
    leaf_h, body_h = par(_holes(sc, sc.leaf)), par(_holes(sc, near))
    e1 = _unit(w - (w @ u) * u) if float(np.linalg.norm(w - (w @ u) * u)) > 1e-6 else _unit(np.cross(u, [0.3, 0.5, 0.8]))
    e2 = np.cross(u, e1)
    ang = lambda v: math.atan2(float(v @ e2), float(v @ e1))
    rows = []
    for kL, iL, _, hL, _, lenL in leaf_h:
        tL = float((hL - p) @ u)
        a = (hL - p) - tL * u
        ra = float(np.linalg.norm(a))
        if ra < 15.0:
            continue
        for kB, iB, _, hB, _, lenB in body_h:
            tB = float((hB - p) @ u)
            b = (hB - p) - tB * u
            rb = float(np.linalg.norm(b))
            if rb < 1.0 or abs(ra - rb) > reach + 1.0:
                continue
            sides = [(sL, sB) for sL in (-1, 1) for sB in (-1, 1)
                     if abs((tL + sL * (lenL / 2 + wd / 2)) - (tB + sB * (lenB / 2 + wd / 2))) < 0.6]
            if not sides:
                continue
            for k in range(1, max(table)):
                L = 20.0 * k
                cv = (ra * ra + rb * rb - L * L) / (2.0 * ra * rb)
                if abs(cv) > 1.0:
                    continue
                phi = math.acos(cv)
                for sg in ((1.0, -1.0) if phi > 1e-6 else (1.0,)):
                    th = math.degrees(ang(b) - ang(a) + sg * phi)
                    th = (th + 180.0) % 360.0 - 180.0
                    if abs(th - want) > within:
                        continue
                    n_holes = min(n for n in table if n >= k + 1)
                    rows.append(dict(th=th, k=k, beam=table[n_holes], n=n_holes, kL=kL, iL=iL, kB=kB, iB=iB,
                                     side=sides[0][0], tS=tL + sides[0][0] * (lenL / 2 + wd / 2)))
    rows.sort(key=lambda r: (abs(r["th"] - want), r["k"]))
    out_rows, per = [], {}
    A_cache = {}
    for r in rows:
        key = (r["kL"], r["kB"])
        if per.get(key, 0) >= 2 or len(out_rows) >= max(limit * 3, 12):
            continue
        per[key] = per.get(key, 0) + 1
        tk = round(r["th"], 2)
        if tk not in A_cache:
            A = about_line(p, u, r["th"])
            A_cache[tk] = (A, sc.into(A, skip | held))
        A, hits = A_cache[tk]
        row = dict(turn_deg=round(r["th"], 1), strut=r["beam"], strut_holes=r["n"], holes_apart=r["k"],
                   leaf_hole=f"{sc.name(r['kL'])}:c{r['iL']}", body_hole=f"{sc.name(r['kB'])}:c{r['iB']}",
                   clear=not hits)
        if hits:
            row["leaf_meets"] = sorted({sc.name(a_ if not sc.is_leaf[a_] else b_) for a_, b_ in hits})[:5]
        row["_r"] = r
        out_rows.append(row)
    out_rows.sort(key=lambda r: (not r["clear"], abs(r["turn_deg"] - want), r["holes_apart"]))
    out = dict(leaf=dict(parts=len(sc.leaf)), line=dict(at=[round(float(v), 1) for v in p],
                                                        along=[round(float(v), 3) for v in u],
                                                        **({"through": named} if named else {})),
               positive_is=f"the leaf's middle going {_way(go)}", want_deg=want)
    if not on:
        out["no_hinge_yet"] = ("nothing joins the leaf to the rest on this line: pin it there first (a pin through "
                               "a hole of each on the line), then a strut holds the slope")
    if off:
        out["held_now_by"] = [dict(leaf_part=sc.name(j.a if sc.is_leaf[j.a] else j.b),
                                   to=sc.name(j.b if sc.is_leaf[j.a] else j.a), joint=j.kind) for j in off][:10]
        out["held_says"] = ("joints off the line hold the leaf as it stands: it does not tilt before they are "
                            "out (remove_part the pins named, or leave the leaf's other end free)")
    if place is None:
        out["n"] = len(out_rows)
        out["places"] = [{k: v for k, v in r.items() if k != "_r"} for r in out_rows[:limit]]
        if not out_rows:
            out["says"] = (f"no straight {'thin ' if thin else ''}beam between a free hole of the leaf and a free "
                           f"hole of the body (both along the line, in one plane across it) holds the leaf within "
                           f"{within:g} degrees of {want:g}: {len(leaf_h)} such holes on the leaf, {len(body_h)} "
                           f"on the body in reach. A beam on the body with holes along the line, nearer the leaf, "
                           f"gives it something to stand on; within= widens the search")
        else:
            out["next"] = ("strut_places(..., place=<its number in this list, from 0>) tilts the leaf and puts the "
                           "strut and its two pins in - one undo takes it all back")
        return out
    if off:
        raise ValueError("the leaf is held by joints off the line (held_now_by): take them out before it is tilted")
    if not (0 <= int(place) < len(out_rows)):
        raise ValueError(f"place={place}: the list has {len(out_rows)} places (numbered from 0)")
    row = out_rows[int(place)]
    r = row["_r"]
    mname = sc.mname
    tops = {sc.name(k).split(".")[0] for k in sc.leaf}
    A = about_line(p, u, r["th"])
    col = color if color is not None else 0
    with s.one_step():
        s._snapshot()
        for ref in s.models[mname].refs:
            if ref.id in tops:
                ref.m = A @ np.asarray(ref.m, float)
        s._doc_cache = None
        added = []
        ss = s.seats(r["beam"], to=[row["leaf_hole"], row["body_hole"]], color=col, model=model, holes=True,
                     to_all=True, limit=8)
        if not ss:
            ss = s.seats(r["beam"], to=[row["leaf_hole"], row["body_hole"]], color=col, model=model, holes=True,
                         to_all=True, limit=8, collisions=False)
            if not ss:
                raise ValueError(f"the leaf is tilted {r['th']:.1f} degrees, and {r['beam']} does not lie on "
                                 f"{row['leaf_hole']} and {row['body_hole']} - undo, and take another place")
            out["strut_runs_into_something"] = True
        # of the ways it lies on the two holes: the one in the plane worked out (beside the leaf's hole there)
        want_t = r["tS"]
        st = min(ss, key=lambda st_: abs(float((st_.m[:3, 3] - p) @ u) - want_t))
        bid = s.add(r["beam"], col, m=st.m, model=model)
        added.append(bid)
        for hole in (row["leaf_hole"], row["body_hole"]):
            try:
                hp = np.asarray(s.conn_row(hole, model)["at"], float)
                near_c = min(s.connectors(bid, model), key=lambda c_: float(np.linalg.norm(np.asarray(c_["at"], float) - hp
                                                                                             - u * float((np.asarray(c_["at"], float) - hp) @ u))))
                ps = s.seats(pin, to=[hole, f"{bid}:c{near_c['i']}"], model=model, to_all=True, limit=4)
                if ps:
                    added.append(s.add(pin, s._color("Blue") if pin == "2780" and False else 0, m=ps[0].m, model=model))
            except Exception as e:
                out.setdefault("pin_errors", []).append(f"{hole}: {e}"[:160])
    out.update(placed=dict(turned_deg=round(r["th"], 1), strut=bid, pins=added[1:], leaf_hole=row["leaf_hole"],
                           body_hole=row["body_hole"]),
               verdict=s.verdict(added + sorted(tops), model, scene=True), rev=s.rev)
    if len(added) < 3:
        out["next"] = ("a pin is missing at an end of the strut: attach('2780', to=[<the hole>, <the strut's hole "
                       "on it>], to_all=True)")
    return out


# ---------------------------------------------------------------------------------------- panels, and an area to cover
#
# panels(): every Technic panel mould of the library as a designer chooses among them - how long, how wide,
# flat or bulging, which side is the skin, where its holes are, its mirror image, the colours it was made in.
# cover(): an area of the body named by its corners - the bonnet from the nose to the scuttle, a flank
# between two arches - and the panels that fill it, each with the pose that lays its skin on the area and
# with what its holes meet there. (Asked for by both designers of a car body: "cover this area". They knew
# the 5 x 11 panel and the mudguard arch, and used those.)

_PANEL_ROWS = {}
_PAIRS = (("Left", "Right"), ("left", "right"))


def _roughness(h, occ) -> float:
    """How far a height map is from smooth: the mean second difference over the cells that have all four
    neighbours."""
    if h.shape[0] < 3 or h.shape[1] < 3:
        return 0.0
    c = h[1:-1, 1:-1]
    lap = np.abs(h[2:, 1:-1] + h[:-2, 1:-1] + h[1:-1, 2:] + h[1:-1, :-2] - 4.0 * c)
    ok = occ[1:-1, 1:-1] & occ[2:, 1:-1] & occ[:-2, 1:-1] & occ[1:-1, 2:] & occ[1:-1, :-2]
    return float(np.nanmean(lap[ok])) if ok.any() else 0.0


def _plane_fit(h, occ, cell=4.0):
    """(slope in degrees, how far the surface is from that plane at its worst (90th percentile), the plane's
    gradient per LDU along u and v)."""
    iu, iv = np.nonzero(occ)
    if len(iu) < 6:
        return 0.0, 0.0, (0.0, 0.0)
    A = np.column_stack([iu * cell, iv * cell, np.ones(len(iu))])
    z = h[iu, iv]
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    res = np.abs(A @ coef - z)
    return (math.degrees(math.atan(float(np.hypot(coef[0], coef[1])))), float(np.percentile(res, 90)),
            (float(coef[0]), float(coef[1])))


def _panel_rows(s) -> list:
    """The panels of the library, measured once."""
    from .catalog import Catalog
    from .session import _what
    key = str(getattr(s.lib, "root", ""))
    if key in _PANEL_ROWS:
        return _PANEL_ROWS[key]
    cat = s.__dict__.get("_shape_cat")
    if cat is None:
        cat = s.__dict__["_shape_cat"] = Catalog(s.lib)
    scope = s.doc().scope
    rows = []
    for r in cat._load():
        t = " ".join(str(r.get("title", "")).split())
        if not (t.startswith("Technic Panel") or t.startswith("Technic Beam 3 with Panel Fairing")):
            continue
        if "Pattern" in t or "Sticker" in t or "Sheet Plastic" in t or "Solar" in t or "Cylinder" in t:
            continue
        name = s._part_name(str(r["part"]))
        try:
            flat = scope.flat(name)
            cs = s.an.cdb.of(name, scope) or []
        except Exception:
            continue
        if flat is None or not len(flat.tris):
            continue
        lo, hi = flat.bbox()
        size = hi - lo
        keyp = s.an._key(scope, name)
        areas = []
        for ax in range(3):
            _, _, occ, _, _ = raster(flat, keyp, ax)
            areas.append(float(occ.sum()) * 16.0)
        ax = int(np.argmax(areas))
        u0, v0, occ, top, bot = raster(flat, keyp, ax)
        rt, rb = _roughness(top, occ), _roughness(bot, occ)
        sg = 1 if rt <= rb else -1                      # the smoother side is the skin
        h = top if sg > 0 else bot
        slope, bulge, grad = _plane_fit(h, occ)
        iu, iv = [i for i in range(3) if i != ax]
        holes = [(i, c) for i, c in enumerate(cs) if c.kind == "cyl" and not c.male and _what(c) in ("pin hole", "axle hole")]
        through = sum(1 for _, c in holes if abs(float(_unit(c.axis)[ax])) > 0.99)
        made = {}
        try:
            made = cat.colours_of(name.removesuffix(".dat")) or {}
        except Exception:
            made = {}
        kind = ("mudguard arch" if "Mudguard" in t else "fairing" if "Fairing" in t else
                "bent" if "Bent" in t or "Corner" in t else "curved" if "Curved" in t or bulge > 2.5 else "flat")
        dims = sorted([float(size[iu]), float(size[iv])], reverse=True)
        rows.append(dict(part=name.removesuffix(".dat"), title=t, kind=kind, long=round(dims[0] / 20.0, 1),
                         wide=round(dims[1] / 20.0, 1), thick=round(float(size[ax]) / 20.0, 1),
                         fills=round(float(occ.sum()) / max(occ.size, 1), 2),
                         skin=dict(faces=("+" if sg > 0 else "-") + "xyz"[ax],
                                   bulges_ldu=round(bulge, 1), slopes_deg=round(slope, 1)),
                         holes=dict(through_the_skin=through, in_the_edges=len(holes) - through),
                         colours_made=len(made), used=int(sum(made.values())) if made else 0,
                         _ax=ax, _sg=sg, _name=name, _made=made, _lo=lo, _hi=hi))
    by_title = {r["title"]: r for r in rows}
    for r in rows:
        t = r["title"]
        other = None
        for a, b in _PAIRS:
            for x, y in ((a, b), (b, a)):
                if x in t.split() or f" {x} " in f" {t} ":
                    other = by_title.get(t.replace(x, y))
        m = __import__("re").search(r"#(\d+)", t)
        if other is None and m:
            n = int(m.group(1))
            for n2 in ((n + 1,) if n % 2 else (n - 1,)):
                cand = by_title.get(t.replace(f"#{n}", f"#{n2}"))
                if cand is not None:
                    other = cand
        if other is not None and other is not r:
            r["mirror_image"] = other["part"]
    rows.sort(key=lambda r: (-r["used"], r["part"]))
    _PANEL_ROWS[key] = rows
    return rows


def _public(r, colour=None, names=None) -> dict:
    out = {k: v for k, v in r.items() if not k.startswith("_") and k != "used"}
    if colour is not None:
        out["in_this_colour"] = bool(r["_made"].get(colour))
    return out


def panels(s, kind=None, long=None, wide=None, color=None, limit=40) -> dict:
    rows = _panel_rows(s)
    col = s._color(color) if color not in (None, "") else None
    def ok(r):
        if kind and kind.lower() not in r["kind"]:
            return False
        for want, have in ((long, r["long"]), (wide, r["wide"])):
            if want is None:
                continue
            lo, hi = (want, want) if isinstance(want, (int, float)) else (want[0], want[-1])
            if not (lo - 0.6 <= have <= hi + 0.6):
                return False
        return col is None or bool(r["_made"].get(col)) or not r["_made"]
    hit = [r for r in rows if ok(r)]
    out = dict(n=len(hit), panels=[_public(r, col) for r in hit[:limit]],
               read=("long, wide, thick in studs (wide x long is the skin's outline, `fills` how much of that "
                     "rectangle it covers); skin.faces: the side of the part that is the smooth outside, in the "
                     "part's own axes; bulges_ldu: how far the skin is from flat; holes: how many run through "
                     "the skin and how many into the edges - hole_map(part) shows each"))
    if col is not None:
        out["colour"] = dict(asked=color, note="in_this_colour false: never made in it - colours(part=...) "
                                                "lists what it was made in")
    return out


def _in_poly(px, py, poly) -> np.ndarray:
    """Points inside a polygon (even-odd)."""
    inside = np.zeros(px.shape, bool)
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if abs(y1 - y0) < 1e-12:
            continue
        cond = ((y0 <= py) & (py < y1)) | ((y1 <= py) & (py < y0))
        xi = x0 + (py - y0) * (x1 - x0) / (y1 - y0)
        inside ^= cond & (px < xi)
    return inside


def _point(s, c, model):
    if isinstance(c, str):
        return np.asarray(s.conn_row(c, model)["at"], float)
    return np.asarray(c, float)


def cover(s, corners, outward=None, color=None, kind=None, model=None, limit=6, mount=True, place=None,
          pin="2780") -> dict:
    cell = 4.0
    if place is not None:
        mount = True
    P = np.array([_point(s, c, model) for c in corners])
    if len(P) < 3:
        raise ValueError("corners: three or four points round the area, each [x, y, z] or a connector \"p12:c3\"")
    c0 = P.mean(0)
    _, sv, vt = np.linalg.svd(P - c0)
    n = _unit(vt[2])
    flat_off = float(np.abs((P - c0) @ n).max())
    sc = _Scene(s, None, None, None, model, need_leaf=False)
    if outward is not None:
        o = _unit(_WAYS[outward.lower()] if isinstance(outward, str) else outward)
        if float(n @ o) < 0:
            n = -n
    elif sc.solid.any():
        ctr = (sc.lo0[sc.solid].min(0) + sc.hi0[sc.solid].max(0)) / 2.0
        if float(n @ (c0 - ctr)) < 0:
            n = -n
    edges = [(float(np.linalg.norm(P[(i + 1) % len(P)] - P[i])), i) for i in range(len(P))]
    i0 = max(edges)[1]
    e1 = P[(i0 + 1) % len(P)] - P[i0]
    e1 = _unit(e1 - (e1 @ n) * n)
    # (an edge that is nearly along one of the model's axes is taken as along it)
    for axv in np.eye(3):
        if abs(float(e1 @ axv)) > 0.985 and abs(float(n @ axv)) < 0.05:
            e1 = _unit(axv * np.sign(float(e1 @ axv)) - (axv * np.sign(float(e1 @ axv)) @ n) * n)
    e2 = np.cross(n, e1)
    Q = np.column_stack([(P - c0) @ e1, (P - c0) @ e2])
    qlo, qhi = Q.min(0), Q.max(0)
    L1, L2 = float(qhi[0] - qlo[0]), float(qhi[1] - qlo[1])
    pad = 60.0
    g0 = qlo - pad
    nx, ny = int(math.ceil((L1 + 2 * pad) / cell)), int(math.ceil((L2 + 2 * pad) / cell))
    gx, gy = np.meshgrid(g0[0] + (np.arange(nx) + 0.5) * cell, g0[1] + (np.arange(ny) + 0.5) * cell, indexing="ij")
    A = _in_poly(gx, gy, Q)
    nA = max(int(A.sum()), 1)
    col = s._color(color) if color not in (None, "") else None
    cands = []
    for r in _panel_rows(s):
        if kind and kind.lower() not in r["kind"]:
            continue
        if r["long"] * 20.0 > max(L1, L2) * 1.6 + 40.0:
            continue
        name, ax, sg = r["_name"], r["_ax"], r["_sg"]
        flat = sc.scope.flat(name)
        u0, v0, occ, top, bot = raster(flat, s.an._key(sc.scope, name), ax)
        h = top if sg > 0 else bot
        iu, iv = [i for i in range(3) if i != ax]
        ku, kv = np.nonzero(occ)
        pu, pv = u0 + (ku + 0.5) * cell, v0 + (kv + 0.5) * cell
        hs = float(np.nanmedian(h[occ]))
        uc, vc = (pu.min() + pu.max()) / 2.0, (pv.min() + pv.max()) / 2.0
        best = None
        for du, dv in ((e1, e2), (e1, -e2), (-e1, e2), (-e1, -e2), (e2, e1), (e2, -e1), (-e2, e1), (-e2, -e1)):
            R = np.zeros((3, 3))
            R[:, ax], R[:, iu], R[:, iv] = sg * n, du, dv
            if np.linalg.det(R) < 0.5:
                continue
            a_u = np.array([float(du @ e1), float(du @ e2)])     # the part's u in the area's frame
            a_v = np.array([float(dv @ e1), float(dv @ e2)])
            rel = np.outer(pu - uc, a_u) + np.outer(pv - vc, a_v)      # cells about the outline's middle
            ext_lo, ext_hi = rel.min(0), rel.max(0)
            mids = (qlo + qhi) / 2.0
            xs = {round(float(mids[0]), 1), round(float(qlo[0] - ext_lo[0]), 1), round(float(qhi[0] - ext_hi[0]), 1)}
            ys = {round(float(mids[1]), 1), round(float(qlo[1] - ext_lo[1]), 1), round(float(qhi[1] - ext_hi[1]), 1)}
            for cx in xs:
                for cy in ys:
                    ix = np.floor((rel[:, 0] + cx - g0[0]) / cell).astype(int)
                    iy = np.floor((rel[:, 1] + cy - g0[1]) / cell).astype(int)
                    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
                    S = np.zeros((nx, ny), bool)
                    S[ix[ok], iy[ok]] = True
                    nS = max(len(ix), 1)
                    covers = float((A & S).sum()) / nA
                    over = 1.0 - float((A & S).sum()) / nS
                    score = covers - 0.6 * over
                    if best is None or score > best[0] + 1e-9:
                        q = np.zeros(3)
                        q[ax], q[iu], q[iv] = hs, uc, vc
                        at = c0 + e1 * cx + e2 * cy - R @ q
                        best = (score, covers, over, R.copy(), at, (float(ext_hi[0] - ext_lo[0]), float(ext_hi[1] - ext_lo[1])))
        if best is None:
            continue
        cands.append((best, r))
    cands.sort(key=lambda x: -x[0][0])
    rows = []
    body = None
    # the room of what moves, where it is noted (room(keep=True)): a panel laid in it is said, and a pose
    # on the body's holes that is out of it is taken before one that is in it
    tst = None
    if mount:
        from . import room as _room
        tst = _room.tester(s, model, budget=90.0)

    def in_room(r_, R_, at_):
        if tst is None:
            return []
        m_ = np.eye(4)
        m_[:3, :3], m_[:3, 3] = R_, at_
        carried = set()
        for _, k_, _ in _pin_pairs(sc, r_, R_, at_, body, body_free):
            carried |= {sc.name(k_), sc.name(k_).split(".")[0]}
        return tst.hits(r_["_name"], m_, carried_by=carried)
    for (score, covers, over, R, at, ext), r in cands[:max(limit * 2, 8)]:
        row = dict(part=r["part"], title=r["title"], kind=r["kind"], covers=round(covers, 2),
                   beyond_the_area=round(over, 2), at=[round(float(v), 1) for v in at],
                   rot=[round(float(v), 4) for v in R.reshape(-1)])
        if col is not None:
            row["in_this_colour"] = bool(r["_made"].get(col)) if r["_made"] else None
        if r.get("mirror_image"):
            row["mirror_image"] = r["mirror_image"]
        if r["skin"]["bulges_ldu"] > 2.5:
            row["skin_bulges_ldu"] = r["skin"]["bulges_ldu"]
        n1, n2 = max(1, int(round(L1 / max(ext[0], 1.0)))), max(1, int(round(L2 / max(ext[1], 1.0))))
        if 2 <= n1 * n2 <= 8 and covers < 0.8 and r["fills"] > 0.8:
            row["side_by_side"] = dict(along_the_long_edge=n1, across=n2,
                                       steps=[[round(float(v), 1) for v in e1 * ext[0]], [round(float(v), 1) for v in e2 * ext[1]]],
                                       says=f"{n1 * n2} of them, {n1} x {n2}, fill the area: place one, then "
                                            "duplicate(ids, by=<a step>, times=...)")
        if mount:
            if body is None:
                lo_w = (P.min(0) - 80.0)
                hi_w = (P.max(0) + 80.0)
                near = [int(k) for k in np.where(sc.fixed & (sc.lo0 <= hi_w).all(1) & (sc.hi0 >= lo_w).all(1))[0]]
                used = set()
                for j in sc.rep.joints:
                    if j.kind not in ("align", "contact"):
                        used.add((j.a, j.ca))
                        used.add((j.b, j.cb))
                body = [h_ for h_ in _holes(sc, near)]
                body_free = [(h_[0], h_[1]) not in used for h_ in body]
            # where it lies, or moved a little onto the body's holes: the first such move that is in nothing
            # and in no motion's room; failing that one that is in nothing; failing that, left where it lay
            # if it is in nothing there (every move onto holes runs into something)
            tries = [(None, _panel_into(sc, r, R, at), in_room(r, R, at))]
            for d in _snap(sc, r, R, at, body, body_free):
                h_ = _panel_into(sc, r, R, at + d)
                tries.append((d, h_, [] if h_ else in_room(r, R, at + d)))
                if not h_ and not tries[-1][2]:
                    break
            best_i = min(range(len(tries)), key=lambda i_: (bool(tries[i_][1]), bool(tries[i_][2]),
                                                             tries[i_][0] is None, i_))
            moved, hit, rhit = tries[best_i]
            if moved is None and len(tries) > 1 and not hit and not rhit:
                row["on_the_holes_it_would_be"] = ("in " + ", ".join(tries[1][1][:3]) if tries[1][1] else
                                                   "in the room of " + tries[1][2][0]["motion"])
            if moved is not None and float(np.linalg.norm(moved)) > 0.05:
                at = at + moved
                row["at"] = [round(float(v), 1) for v in at]
                row["moved_to_meet_holes"] = [round(float(v), 1) for v in moved]
            row.update(_mount(sc, r, R, at, body, body_free))
            pairs = _pin_pairs(sc, r, R, at, body, body_free)
            row["pin_pairs"] = [[f"c{i_}", f"{sc.name(k_)}:c{bi_}"] for i_, k_, bi_ in pairs][:8]
            if len(pairs) >= 2 and _one_line(sc, r, R, at, [i_ for i_, _, _ in pairs]):
                row["pins_on_one_line"] = True
            if hit:
                row["runs_into"] = hit
            # (what it is in as the model stands is said by runs_into)
            rhit = [h_ for h_ in rhit if not (h_.get("as_it_stands") and h_["meets"] in hit)]
            if rhit:
                row["in_the_room_of"] = [{k_: v_ for k_, v_ in h_.items() if k_ != "travel"} for h_ in rhit]
        row["_pose"] = (R, at)
        rows.append(row)
    rows.sort(key=lambda x: (-(x.get("pins_ready", 0) >= 2), bool(x.get("runs_into")), bool(x.get("in_the_room_of")),
                             -(x["covers"] - 0.6 * x["beyond_the_area"])))
    rows = rows[:limit]
    if place is not None:
        return _lay(s, rows, int(place), col, pin, model)
    for x in rows:
        x.pop("_pose", None)
    out = dict(area=dict(corners=len(P), long=round(max(L1, L2) / 20.0, 1), wide=round(min(L1, L2) / 20.0, 1),
                         faces=_way(n), slopes_deg=round(math.degrees(math.acos(min(1.0, abs(float(n[1]))))), 1),
                         **({"corners_out_of_one_plane_ldu": round(flat_off, 1)} if flat_off > 2.0 else {})),
               n=len(rows), panels=rows,
               # (a designer laid the first row of each reply and took it out again when check() named what it
               # was in: the reply had named it too, under the row)
               **({"can_be_laid_as_they_lie": sum(1 for x in rows if x.get("pins_ready", 0) >= 2 and not x.get("runs_into")
                                                  and not x.get("in_the_room_of"))}
                  if mount else {}),
               read=("covers: the share of the area under the panel's outline; beyond_the_area: the share of the "
                     "panel that lies outside it; add_part(part, color, at=at, rot=rot) lays it there, its skin "
                     "on the area. Nothing holds it yet. pins_ready: how many of its holes are then on one line "
                     "with a free hole of the body, face to face - a pin through each pair (attach('2780', "
                     "to=[<its hole>, <the body's>], to_all=True)) holds it; the pose was moved a little to make "
                     "them meet (moved_to_meet_holes). Two pins on one line make a hinge, not a hold: a third "
                     "off that line, or strut_places() for a panel that is to stand at a slope. runs_into: the "
                     "parts a panel laid there stands in - not a row to lay as it is (can_be_laid_as_they_lie "
                     "counts the rows with two pins ready that are in nothing and in no motion's room). " +
                     ("in_the_room_of: a noted motion comes to where the panel would lie - the moving part it "
                      "meets there and the driver's value at which it does (a panel pinned to what a motion "
                      "moves goes with it, and is not asked of that motion). "
                      if tst is not None else
                      "What moves is taken as it stands: a panel in the way of a door's swing or a wheel's "
                      "travel is not seen here - room(keep=True) notes every motion's travel, and from then "
                      "on a panel in the room of one is said (in_the_room_of). ") +
                     "pin_pairs: the pairs a pin goes through. cover(..., place=<a row's number, from 0>) lays "
                     "that panel with a pin through each pair, as one step"))
    if not rows:
        out["says"] = "no panel of the library is near this size: the area in parts (each half of it), or beams"
    return out


def _pin_pairs(sc, r, R, at, body, body_free) -> list:
    """The panel's holes that are on one line with a free hole of the body, face to face, where the panel is
    laid: [(the panel's connector number, the body part's index, its connector number)], one a panel's hole."""
    ph = _panel_holes(sc, r, R, at)
    if not ph or not body:
        return []
    HP = np.array([h[1] for h in ph]); HA = np.array([h[2] for h in ph]); HL = np.array([h[3] for h in ph])
    BP = np.array([b[3] for b in body]); BA = np.array([b[4] for b in body]); BL = np.array([b[5] for b in body])
    free = np.array(body_free, bool)
    par = (np.abs(HA @ BA.T) > 0.9995) & free[None, :]
    V = BP[None, :, :] - HP[:, None, :]
    al = np.einsum("mkj,mj->mk", V, HA)
    la = np.linalg.norm(V - al[:, :, None] * HA[:, None, :], axis=2)
    ok = par & (la < 0.6) & (np.abs(np.abs(al) - (HL[:, None] + BL[None, :]) / 2.0) < 0.6)
    out, seen = [], set()
    for m_, k_ in zip(*np.nonzero(ok)):
        if int(m_) in seen:
            continue
        seen.add(int(m_))
        out.append((ph[int(m_)][0], body[int(k_)][0], body[int(k_)][1]))
    return out


def _one_line(sc, r, R, at, holes) -> bool:
    """Whether these holes of a panel laid at this pose all lie on one line, each along it: pins through
    them are a hinge, not a hold."""
    ph = {h[0]: h for h in _panel_holes(sc, r, R, at)}
    hs = [ph[i] for i in holes if i in ph]
    if len(hs) < 2:
        return False
    p0, a0 = hs[0][1], hs[0][2]
    for _, p_, a_, _ in hs[1:]:
        v = p_ - p0
        if abs(float(a_ @ a0)) < 0.9995 or float(np.linalg.norm(v - (v @ a0) * a0)) > 1.0:
            return False
    return True


_PIN_COLOUR = {"2780": 0, "6558": 1, "43093": 1, "4274": 71, "3673": 71, "32054": 0, "32556": 19, "6562": 19}


def _lay(s, rows, place, col, pin, model) -> dict:
    """cover(place=): the panel of that row laid where the row has it, a pin through each pair of holes that
    are face to face - as one step, taken back by one undo."""
    if not (0 <= place < len(rows)):
        raise ValueError(f"place={place}: the list has {len(rows)} panels (numbered from 0)")
    row = rows[place]
    R, at = row["_pose"]
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = R, at
    out = dict(panel=row["part"], covers=row["covers"])
    added, errs = [], []
    pin = str(pin or "2780")
    with s.one_step():
        pid = s.add(row["part"], col if col is not None else 71, m=m, model=model)
        for hole, ref in row.get("pin_pairs", []):
            try:
                ps = s.seats(pin, to=[f"{pid}:{hole}", ref], model=model, to_all=True, limit=4, budget=6.0)
                if ps:
                    added.append(s.attach(pin, _PIN_COLOUR.get(pin.removesuffix(".dat"), 0), seat=ps[0], model=model))
                else:
                    errs.append(f"{hole} and {ref}: no seat for {pin} through both")
            except Exception as e:
                errs.append(f"{hole} and {ref}: {e}"[:160])
    out.update(placed=dict(id=pid, pins=added), verdict=s.verdict([pid] + added, model, scene=True), rev=s.rev)
    if errs:
        out["no_pin_at"] = errs[:6]
    if row.get("runs_into"):
        out["runs_into"] = row["runs_into"]
    if len(added) < 2:
        out["next"] = ("fewer than two pins hold it" + (": " + "; ".join(x["hole"] + " " + x["meets"] for x in
                                                                        row.get("meets", [])[:3]) if row.get("meets") else
                                                        ": none of its holes is on a free hole of the body") +
                       " - a pin where two holes are on one line (attach(<pin>, to=[<its hole>, <the body's>], "
                       "to_all=True)), a beam across holes that look the same way (beam_between), join_holes() "
                       "for holes that cross")
    elif row.get("pins_on_one_line"):
        out["next"] = ("its pins are all on one line: a hinge, not a hold - a pin off that line, or "
                       "strut_places() where it is to stand at a slope")
    return out


def _mount(sc, r, R, at, body, body_free) -> dict:
    """What a panel's holes meet where the panel is laid: for each the nearest hole of the body, and how the
    two stand to each other."""
    from .session import _what
    cs = sc.s.an.cdb.of(r["_name"], sc.scope) or []
    rows, pins = [], 0
    for i, c in enumerate(cs):
        if c.kind != "cyl" or c.male or _what(c) not in ("pin hole", "axle hole"):
            continue
        mid = np.asarray(c.origin, float) + np.asarray(c.axis, float) * (c.s0 + c.total / 2)
        hp, ha = R @ mid + at, _unit(R @ np.asarray(c.axis, float))
        best = None
        for (k, bi, bw, bp, ba, blen), free in zip(body, body_free):
            v = bp - hp
            d = float(np.linalg.norm(v))
            if d > 130.0:
                continue
            par = abs(float(ha @ ba))
            if par > 0.9995:
                along = float(v @ ha)
                lat = float(np.linalg.norm(v - along * ha))
                gap = abs(along) - (c.total + blen) / 2.0
                if lat < 0.6:
                    rel = ("one_line", 0 if abs(gap) < 0.6 else 1, lat, gap)
                elif abs(lat / 20.0 - round(lat / 20.0)) < 0.03 and abs(along) < 0.6:
                    rel = ("studs_apart", 2, lat, 0.0)
                else:
                    rel = ("parallel", 4, lat, along)
            elif par < 0.02:
                w = np.cross(ha, ba)
                skew = abs(float(v @ _unit(w)))
                rel = ("crossing", 3, skew, 0.0)
            else:
                rel = ("at_an_angle", 5, math.degrees(math.acos(min(1.0, par))), 0.0)
            key = (rel[1], d, 0 if free else 1)
            if best is None or key < best[0]:
                best = (key, rel, k, bi, free, d)
        if best is None:
            continue
        _, rel, k, bi, free, d = best
        ref = f"{sc.name(k)}:c{bi}"
        axh = int(np.argmax(np.abs(ha)))
        row = dict(hole=f"c{i}", at=[round(float(v), 1) for v in hp],
                   runs=("along " + "xyz"[axh]) if abs(ha[axh]) > 0.999 else [round(float(v), 2) for v in ha])
        if rel[0] == "one_line":
            if rel[1] == 0:
                row["meets"] = f"{ref} on one line, face to face: a pin through both"
                if free:
                    pins += 1
                else:
                    row["but"] = "that hole has something in it already"
            else:
                row["meets"] = (f"{ref} on one line, {rel[3]:.0f} LDU of air between them" if rel[3] > 0 else
                                f"{ref} on one line, {-rel[3]:.0f} LDU into each other: the panel is in the body there")
        elif rel[0] == "studs_apart":
            row["meets"] = (f"{ref} looks the same way, {round(rel[2] / 20.0)} studs to the side: a beam of "
                            f"{round(rel[2] / 20.0) + 1} holes across both (beam_between)")
        elif rel[0] == "crossing" and rel[2] < 1.0 and d < 45.0:
            row["meets"] = f"{ref} at right angles, the two lines meeting: join_holes() lists the parts that take both"
        else:
            continue
        row["_rank"] = (rel[1], d)
        rows.append(row)
    rows.sort(key=lambda x: x["_rank"])
    return dict(pins_ready=pins, meets=[{k: v for k, v in x.items() if k != "_rank"} for x in rows[:5]])


def _panel_holes(sc, r, R, at):
    from .session import _what
    cs = sc.s.an.cdb.of(r["_name"], sc.scope) or []
    out = []
    for i, c in enumerate(cs):
        if c.kind != "cyl" or c.male or _what(c) not in ("pin hole", "axle hole"):
            continue
        mid = np.asarray(c.origin, float) + np.asarray(c.axis, float) * (c.s0 + c.total / 2)
        out.append((i, R @ mid + at, _unit(R @ np.asarray(c.axis, float)), float(c.total)))
    return out


def _snap(sc, r, R, at, body, body_free, most=30.0):
    """The small moves of a panel laid on an area that bring its holes onto one line with free holes of the
    body, face to face: those that bring most of them first. [] where no hole of the body is near."""
    ph = _panel_holes(sc, r, R, at)
    if not ph or not body:
        return []
    HP = np.array([h[1] for h in ph]); HA = np.array([h[2] for h in ph]); HL = np.array([h[3] for h in ph])
    BP = np.array([b[3] for b in body]); BA = np.array([b[4] for b in body]); BL = np.array([b[5] for b in body])
    free = np.array(body_free, bool)
    par = (np.abs(HA @ BA.T) > 0.9995) & free[None, :]
    V = BP[None, :, :] - HP[:, None, :]
    along = np.einsum("mkj,mj->mk", V, HA)
    lat = V - along[:, :, None] * HA[:, None, :]
    cand = []
    for sgn in (1.0, -1.0):
        d = lat + HA[:, None, :] * (along - sgn * (HL[:, None] + BL[None, :]) / 2.0)[:, :, None]
        ok = par & (np.linalg.norm(d, axis=2) <= most)
        cand.append(d[ok])
    cand = np.vstack(cand) if cand else np.zeros((0, 3))
    if not len(cand):
        return []
    cand = np.unique(np.round(cand, 1), axis=0)
    if len(cand) > 600:
        cand = cand[np.argsort(np.linalg.norm(cand, axis=1))[:600]]

    def count(d):
        V2 = V - d[None, None, :]
        al = np.einsum("mkj,mj->mk", V2, HA)
        la = np.linalg.norm(V2 - al[:, :, None] * HA[:, None, :], axis=2)
        ok = par & (la < 0.6) & (np.abs(np.abs(al) - (HL[:, None] + BL[None, :]) / 2.0) < 0.6)
        return int(ok.any(1).sum())
    ranked = sorted(((count(d), -float(np.linalg.norm(d)), i) for i, d in enumerate(cand)), reverse=True)
    return [cand[i] for n_, _, i in ranked[:10] if n_ > 0]


def _panel_into(sc, r, R, at) -> list:
    """The parts a panel laid at this pose is into."""
    from .document import Instance
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = R, at
    ins = Instance(r["_name"], 4, m, (), 0, 0, False, "part")
    f = sc.scope.flat(r["_name"])
    lo, hi = f.bbox()
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) @ R.T + at
    blo, bhi = c.min(0), c.max(0)
    key = sc.s.an._key(sc.scope, r["_name"])
    out = []
    for k in np.where(sc.fixed & (sc.lo0 <= bhi).all(1) & (sc.hi0 >= blo).all(1))[0]:
        k = int(k)
        try:
            if sc.col.test(ins, sc.insts[k], key, sc.keys[k], delta=INTO) is not None:
                out.append(sc.name(k))
        except Exception:
            pass
    return sorted(set(out))[:6]


# ------------------------------------------------------------------------------------- one part between two holes
#
# join_holes(): two holes that do not look the same way, or are not a whole number of studs apart - a panel's
# hole and the frame's, an actuator's eye and a bracket - and the single parts that take both: a connector
# with crossing holes, a bent beam, an axle joiner. Which parts of the library have two connectors standing
# to each other as these two holes do is looked up; whether one really goes in there, seats() says.
# (beam_between() is the same for two holes that look the same way.)

_ADAPT = {}
_ADAPT_WORDS = ("Connector", "Joiner", "Cross Block", "Pin with", "Axle and Pin", "Pin Connector", "Angle",
                "Beam", "Liftarm", "Bush", "Technic Pin", "Technic Axle Pin")


def _sig(p1, d1, p2, d2):
    """How two lines stand to each other: (the angle between them, how far apart they are at their nearest)."""
    c = abs(float(d1 @ d2))
    ang = math.degrees(math.acos(min(1.0, c)))
    v = p2 - p1
    if c > 0.9995:
        return 0.0, float(np.linalg.norm(v - (v @ d1) * d1))
    w = np.cross(d1, d2)
    return ang, abs(float(v @ w)) / float(np.linalg.norm(w))


def _adapters(s) -> list:
    """The small Technic parts with at least two connectors of a pin's or an axle's width, each with how
    every two of them stand to each other."""
    from .catalog import Catalog
    key = str(getattr(s.lib, "root", ""))
    if key in _ADAPT:
        return _ADAPT[key]
    cat = s.__dict__.get("_shape_cat")
    if cat is None:
        cat = s.__dict__["_shape_cat"] = Catalog(s.lib)
    scope = s.doc().scope
    out = []
    for r in cat._load():
        t = " ".join(str(r.get("title", "")).split())
        if not t.startswith("Technic") or not any(w in t for w in _ADAPT_WORDS):
            continue
        if "Pattern" in t or "Sticker" in t or "Panel" in t or "Gear" in t or "Flex" in t:
            continue
        name = s._part_name(str(r["part"]))
        try:
            cs = [c for c in (s.an.cdb.of(name, scope) or []) if c.kind == "cyl"
                  and 5.5 <= max((x[1] for x in c.secs), default=0.0) <= 8.5]
            flat = scope.flat(name)
        except Exception:
            continue
        if not (2 <= len(cs) <= 24) or flat is None or not len(flat.tris):
            continue
        lo, hi = flat.bbox()
        if float(np.max(hi - lo)) > 150.0:
            continue
        sigs = set()
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                a, d = _sig(np.asarray(cs[i].origin, float), _unit(cs[i].axis), np.asarray(cs[j].origin, float),
                            _unit(cs[j].axis))
                sigs.add((round(a), round(d * 2) / 2))
        try:
            made = cat.colours_of(name.removesuffix(".dat")) or {}
        except Exception:
            made = {}
        out.append(dict(part=name.removesuffix(".dat"), title=t, sigs=sigs, used=int(sum(made.values())) if made else 0,
                        males=sum(1 for c in cs if c.male)))
    out.sort(key=lambda x: (-x["used"], x["part"]))          # (ties broken by part number: scandir order is not stable)
    _ADAPT[key] = out
    return out


def join_holes(s, a, b, model=None, limit=6, place=None, color=None, budget=20.0) -> dict:
    import time as _t
    ra, rb = s.conn_row(str(a), model), s.conn_row(str(b), model)
    pa, da = np.asarray(ra["at"], float), _unit(ra["axis"])
    pb, db = np.asarray(rb["at"], float), _unit(rb["axis"])
    ang, dist = _sig(pa, da, pb, db)
    out = dict(a=a, b=b, stand=dict(angle_deg=round(ang, 1), lines_apart_ldu=round(dist, 1),
                                    middles_apart_ldu=round(float(np.linalg.norm(pb - pa)), 1)))
    if ang < 0.5:
        along = float((pb - pa) @ da)
        out["stand"]["says"] = ("they look the same way" + (
            ", on one line: a pin or an axle through both" if dist < 0.6 else
            f", {dist / 20.0:.2f} studs to the side" + (f" and {abs(along):.0f} LDU apart along their own "
                                                        "direction" if abs(along) > 0.6 else "") +
            ": beam_between() lays a straight beam where that is a whole number"))
    elif abs(ang - 90.0) < 0.5:
        out["stand"]["says"] = "at right angles" + (", their lines meeting" if dist < 0.6 else
                                                    f", their lines passing {dist:.1f} LDU from each other")
    else:
        out["stand"]["says"] = f"at {ang:.1f} degrees"
    want = (round(ang), round(dist * 2) / 2)
    pool = [r for r in _adapters(s) if any(abs(sa - want[0]) <= 1 and abs(sd - want[1]) <= 0.5 for sa, sd in r["sigs"])]
    t0 = _t.time()
    rows = []
    for r in pool:
        if _t.time() - t0 > budget or len(rows) >= max(limit, 1) * 2:
            break
        for holes in (False, True):
            try:
                ss = s.seats(r["part"], to=[str(a), str(b)], model=model, holes=holes, to_all=True, limit=3, budget=3.0)
            except Exception:
                ss = []
            if ss:
                rows.append(dict(part=r["part"], title=r["title"], ways=len(ss),
                                 how=("its holes on the two holes: pins or axles through each pair hold it" if holes
                                      else "its own pin or axle ends go into the holes" if r["males"] else
                                      "it goes on what is in the holes"),
                                 in_sets=r["used"], _m=ss[0].m))
                break
    out["tried"] = len(pool)
    if place is not None:
        if not (0 <= int(place) < len(rows)):
            raise ValueError(f"place={place}: the list has {len(rows)} parts (numbered from 0)")
        row = rows[int(place)]
        rid = s.add(row["part"], color if color is not None else 71, m=row["_m"], model=model)
        out.update(placed=dict(id=rid, part=row["part"]), verdict=s.verdict(rid, model, scene=True), rev=s.rev)
        if "holes on the two holes" in row["how"]:
            out["next"] = "it lies on the holes and nothing holds it yet: attach a pin or an axle through each pair"
        return out
    out["n"] = len(rows)
    out["parts"] = [{k: v for k, v in r.items() if k != "_m"} for r in rows[:limit]]
    if not rows:
        out["says"] = ("no single small part of the library takes both holes as they stand" +
                       (f" ({len(pool)} have two connectors standing so to each other; none goes in there without "
                        f"running into something)" if pool else "") +
                       ": move one end a hole or half a stud, or go by way of a third hole (a beam on one of them, "
                       "then this again)")
    else:
        out["next"] = "join_holes(a, b, place=<its number in this list, from 0>) puts it in"
    return out
