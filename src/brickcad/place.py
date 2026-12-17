"""Where can an item (a part or a rigid group of parts) go? Enumerate seats on an assembly.

A seat comes from pairing one connector of the item with one connector of the assembly:
  1. turn the item so the two axes line up (both directions where the connectors allow it),
  2. slide it along the axis to an exact offset: flush ends for fixed-depth connectors, and for sliding
     ones every offset where a section boundary of one meets a section boundary of the other,
  3. spin it about the axis: quarter turns when the fit locks rotation, otherwise the angles at which a
     second connector of the item lands on a second connector of the assembly (plus quarter turns of the
     item's frame against the target's frame).
Each pose is then checked as a whole: every joint it makes (not just the pair it came from) and
collisions with the assembly. Seats are ranked by joints made, then engagement.
"""
from __future__ import annotations

import collections
import copy
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from .connect import LAT_TOL, MIN_ENGAGE, SLIDE_ENGAGE, SPIN_TOL, WorldConns, _shape, fit, test_pair, world_connectors

STEP = 20.0          # LDU lattice for sliding positions (solved offsets add the exact ones)


def rot(axis: np.ndarray, th: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def frame(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    x = x - a * (x @ a)
    x /= np.linalg.norm(x)
    return np.column_stack([a, x, np.cross(a, x)])


def compatible(ci, cj) -> bool:
    """Could these two connectors ever join (ignoring where they are)?"""
    if ci.kind == "gen" or cj.kind == "gen":
        return (ci.kind == cj.kind and ci.male != cj.male and ci.group == cj.group
                and (ci.match == "group" or ci.bounding[:1] == cj.bounding[:1])
                and (ci.match != "size" or np.allclose(ci.bounding[1:], cj.bounding[1:], atol=0.1)))
    if ci.group != cj.group:
        return False
    if ci.kind == "fgr" or cj.kind == "fgr":
        return ci.kind == cj.kind and abs(ci.radius - cj.radius) <= 0.3
    if ci.kind == "clp" or cj.kind == "clp":
        if ci.kind == cj.kind:
            return False
        bar = cj if ci.kind == "clp" else ci
        clp = ci if ci.kind == "clp" else cj
        return bar.kind == "cyl" and bar.male and any(_shape(s) in ("R", "A") and abs(r - clp.radius) <= 0.3
                                                      for s, r, _ in bar.secs)
    if ci.male == cj.male:
        return False
    m, f = (ci, cj) if ci.male else (cj, ci)
    return any(fit(ms, mr, fs, fr)[0] == "snug" for ms, mr, _ in m.secs for fs, fr, _ in f.secs)


def _locks(m, f) -> bool:
    return any(fit(ms, mr, fs, fr) == ("snug", True) for ms, mr, _ in m.secs for fs, fr, _ in f.secs)


_CUBE = []


def _cube_rotations():
    """The 24 rotations that map the axes onto the axes."""
    if not _CUBE:
        import itertools
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product((1.0, -1.0), repeat=3):
                R = np.zeros((3, 3))
                for i, (p, s) in enumerate(zip(perm, signs)):
                    R[i, p] = s
                if np.linalg.det(R) > 0:
                    _CUBE.append(R)
    return _CUBE


def _fingers(c) -> list:
    """A finger hinge's fingers along its axis: (from, to, solid?) - solid and gap by turns."""
    out, x, solid = [], c.s0, c.first_male
    for w in c.seq:
        out.append((x, x + w, solid))
        x += w
        solid = not solid
    return out


def axial_offsets(cs, ct, sigma: float, lattice: bool = True) -> list[float]:
    """Offsets u (target axial coordinate of the item connector's origin) worth trying."""
    if cs.kind in ("gen",):
        return [0.0]
    if cs.kind in ("fgr", "clp") or ct.kind in ("fgr", "clp"):
        a = [cs.s0, cs.s0 + cs.total]
        b = [ct.s0, ct.s0 + ct.total]
        us = {b[0] - min(sigma * a[0], sigma * a[1]), b[1] - max(sigma * a[0], sigma * a[1]),
              (b[0] + b[1]) / 2 - sigma * (a[0] + a[1]) / 2}
        if cs.slide or ct.slide:
            us |= {bb - sigma * aa for aa in a for bb in b}
        if cs.kind == "fgr" and ct.kind == "fgr" and not (cs.slide or ct.slide):
            # fingers go between fingers: a finger of one in a gap of the other, never finger on finger (a
            # door's one long finger fits its frame's gap between two stubs at one height only)
            fs, ft = _fingers(cs), _fingers(ct)
            cand = set(us)
            for x0, x1, _ in fs:
                for y0, y1, _ in ft:
                    cand |= {y0 - sigma * x0, y0 - sigma * x1, y1 - sigma * x0, y1 - sigma * x1}
            good = []
            for u in cand:
                mm = mf = 0.0
                for x0, x1, xm in fs:
                    p0, p1 = sorted((u + sigma * x0, u + sigma * x1))
                    for y0, y1, ym in ft:
                        ov = min(p1, y1) - max(p0, y0)
                        if ov > 0:
                            if xm and ym:
                                mm += ov
                            elif xm != ym:
                                mf += ov
                if mm <= 0.5 and mf >= 0.5 * min(cs.total, ct.total):
                    good.append((round(-mf, 3), abs(u), round(u, 4)))
            if good:
                return [u for _, _, u in sorted(set(good))]
        return sorted(us)
    if not cs.male and not ct.male:
        # two holes lined up (no pin yet): faces meeting either way, or centred
        a = [cs.s0, cs.s0 + cs.total]
        b = [ct.s0, ct.s0 + ct.total]
        return sorted({round(bb - sigma * aa, 4) for aa in a for bb in b} |
                      {round((b[0] + b[1]) / 2 - sigma * (a[0] + a[1]) / 2, 4)})
    m, f, male_is_s = (cs, ct, True) if cs.male else (ct, cs, False)
    fb = [f.s0]
    for _, _, ln in f.secs:
        fb.append(fb[-1] + ln)
    mb = [m.s0]
    for _, _, ln in m.secs:
        mb.append(mb[-1] + ln)
    out = set()
    # u -> where the male interval lands in female coordinates
    def male_span(u):
        if male_is_s:
            a, b = u + sigma * mb[0], u + sigma * mb[-1]
            return min(a, b), max(a, b), fb[0], fb[-1]
        # item is female: target (male) coordinates are fixed; female maps by u + sigma * y
        a, b = u + sigma * fb[0], u + sigma * fb[-1]
        return mb[0], mb[-1], min(a, b), max(a, b)

    def u_for(x, y):
        # male coordinate x meets female coordinate y
        return y - sigma * x if male_is_s else x - sigma * y

    if not (m.slide or f.slide):
        for x, y in [(mb[0], fb[0]), (mb[-1], fb[-1]), (mb[0], fb[-1]), (mb[-1], fb[0])]:
            out.add(round(u_for(x, y), 4))
        # ... and the socket's mouth down on a step of the shaft (a collar): a round plate on a 4274's stud end
        # rests on the collar, 1 LDU short of the stud's tip touching the socket's bottom
        if len(mb) > 2:
            for x in mb[1:-1]:
                for y in (fb[0], fb[-1]):
                    out.add(round(u_for(x, y), 4))
    else:
        # a sliding joint forms a continuous family (seats carry its free slide range), so a few
        # representatives do: ends flush, centred, and each section boundary of the shorter connector
        # on the other's centre; the offsets where other connectors line up are solved separately
        ends = [(mb[0], fb[0]), (mb[-1], fb[-1]), (mb[0], fb[-1]), (mb[-1], fb[0]),
                ((mb[0] + mb[-1]) / 2, (fb[0] + fb[-1]) / 2)]
        for x, y in ends:
            out.add(round(u_for(x, y), 4))
        if len(mb) * len(fb) <= 16:
            for x in mb:
                for y in fb:
                    out.add(round(u_for(x, y), 4))
        u0 = u_for((mb[0] + mb[-1]) / 2, (fb[0] + fb[-1]) / 2)
        us = sorted(out)
        lo, hi = us[0], us[-1]
        k0, k1 = int(np.floor((lo - u0) / STEP)), int(np.ceil((hi - u0) / STEP))
        for k in range(k0, k1 + 1) if lattice else ():
            for base in (u0, u_for(mb[0], (fb[0] + fb[-1]) / 2), u_for(mb[-1], (fb[0] + fb[-1]) / 2)):
                out.add(round(base + STEP * k, 4))
    keep = []
    for u in out:
        a, b, c, d = male_span(u)
        if min(b, d) - max(a, c) >= MIN_ENGAGE - 1e-6:
            keep.append(u)
    return sorted(keep)


@dataclass
class Seat:
    """One way to join the item to the assembly: a set of joints. Poses that make the same joints and differ
    only by sliding along / turning about the joint axis are members of one seat (see slide, spins)."""
    m: np.ndarray                    # 4x4 pose of the item (item space -> world)
    joints: list = field(default_factory=list)       # (item instance, assembly instance, kind, engage)
    engage: float = 0.0
    collisions: list = field(default_factory=list)   # (item instance, assembly instance, depth)
    via: tuple = ()                  # (item conn index, target conn index) that generated it
    members: list = field(default_factory=list)      # [(offset LDU, angle deg, Seat)] incl. itself at (0, 0)
    axis: np.ndarray | None = None
    point: np.ndarray | None = None

    @property
    def slide(self):
        offs = [o for o, _, _ in self.members] or [0.0]
        full = getattr(self, "slide_full", None)
        if full is not None:
            return (min(full[0], min(offs)), max(full[1], max(offs)))
        return (min(offs), max(offs))

    @property
    def spins(self):
        return sorted({a for _, a, _ in self.members}) or [0.0]

    def moved(self, d_offset=0.0, d_angle=0.0) -> "Seat":
        """This seat slid by d_offset along its axis and turned by d_angle degrees about it."""
        k, p = self.axis, self.point
        th = np.radians(d_angle)
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
        M = self.m.copy()
        M[:3, :3] = R @ M[:3, :3]
        M[:3, 3] = R @ (M[:3, 3] - p) + p + k * d_offset
        st = Seat(M, list(self.joints), self.engage, [], self.via)
        st.regions = []
        for a, b, r in getattr(self, "regions", []):
            st.regions.append((a, b, r))
        return st

    def pick(self, offset=None, angle=None) -> "Seat":
        """The pose at the wanted offset (LDU along `axis`, same scale as `slide`) and angle (degrees about
        it, relative to this seat). Free seats take any value in range; others the closest member that does
        not collide (checked on demand)."""
        if offset is None and angle is None:
            return self
        chk = getattr(self, "checker", None)
        if getattr(self, "free_spin", False) or getattr(self, "free_slide", False):
            lo, hi = self.slide
            do = 0.0
            # a seat that slides freely but turns in steps (an axle in a cross hole: 0, 90, 180, 270): an asked
            # angle that is one of the steps keeps the slide free - it used to fall through to the listed members
            # only, and attach(slide_to=..., angle=0) landed 35 LDU along and a quarter turn off (stage I)
            disc = None
            if angle is not None and not getattr(self, "free_spin", False) and getattr(self, "free_slide", False):
                for _, a_, _ in self.members:
                    if abs((a_ - float(angle) + 180) % 360 - 180) <= 1.0:
                        disc = float(a_)
                        break
                if disc is None and abs((float(angle) + 180) % 360 - 180) <= 1.0:
                    disc = 0.0
            if offset is not None and getattr(self, "free_slide", False):
                want = float(offset)
                fr = getattr(self, "free_slides", None)
                if fr and not (disc is not None and abs((disc + 180) % 360 - 180) > 1.0):
                    # the free intervals were found at this seat's own angle
                    want = min((min(max(want, a), b) for a, b in fr), key=lambda v: abs(v - want))
                do = float(np.clip(want, lo, hi)) - getattr(self, "offset0", 0.0)
            if angle is not None and getattr(self, "free_spin", False):
                # angles count from the pose the free intervals (`angles`) are measured in; this seat may itself
                # stand at another one (angle0: the middle of the widest free interval, a door's shut pose).
                # An asked angle that is not free goes to the nearest end of a free interval, not to wherever
                # the seat happens to stand (a door asked shut stayed 68 degrees open without a word)
                want = float(angle)
                fs = [(float(a), float(b)) for a, b in (getattr(self, "free_spins", None) or [])]
                if fs and fs != [(0.0, 360.0)]:
                    inside = any(((want - a) % 360) <= (((b - a) % 360) or 360) + 1e-6 for a, b in fs)
                    if not inside:
                        ends = [(a + 0.02) % 360 for a, _ in fs] + [(b - 0.02) % 360 for _, b in fs]
                        want = min(ends, key=lambda e: abs((e - want + 180) % 360 - 180))
                da = want - float(getattr(self, "angle0", 0.0) or 0.0)
            else:
                da = disc or 0.0
            if (offset is None or getattr(self, "free_slide", False)) and \
                    (angle is None or getattr(self, "free_spin", False) or disc is not None):
                st = self.moved(do, da)
                if chk is not None:
                    pl, item, assembly, ctx = chk
                    st2 = pl._reevaluate(st, self)
                    st = st2 if st2 is not None else st
                    pl._collide(item, assembly, st, ctx)
                    if st.collisions:
                        # the asked position collides: the nearest free one of the family instead
                        off_ang = lambda a_: disc is not None and abs((a_ - disc + 180) % 360 - 180) > 1.0
                        cands = [m_ for _, a_, m_ in sorted(self.members, key=lambda t: off_ang(t[1]))]
                        rank = {id(m_): off_ang(a_) for _, a_, m_ in self.members}
                        for q in sorted(cands, key=lambda q: (rank[id(q)], np.linalg.norm(q.m[:3, 3] - st.m[:3, 3]))):
                            q2 = pl._reevaluate(q, self)
                            if q2 is not None:
                                pl._collide(item, assembly, q2, ctx)
                                if not q2.collisions:
                                    return q2
                        return self
                return st
        if not self.members:
            return self
        def cost(mem):
            o, a, _ = mem
            c = 0.0
            if offset is not None:
                c += abs(o - offset)
            if angle is not None:
                d = abs((a - angle + 180) % 360 - 180)
                # an asked angle comes first: a member at that angle further along beats one nearer at another
                # angle (S3: angle=90 with slide_to gave 0 - the turned members only free 10 LDU further on)
                c += d / 9.0 if d <= 1.0 else 1000.0 + d
            return c
        for _, _, m_ in sorted(self.members, key=cost):
            if chk is None or m_ is self:
                return m_
            pl, item, assembly, ctx = chk
            pl._collide(item, assembly, m_, ctx)
            if not m_.collisions:
                return m_
        return self

    def closest_to(self, M: np.ndarray, pts=None) -> "Seat":
        """The pose of this seat's family nearest to pose M (e.g. a rough pose read off a picture).
        pts (item_points): compare poses by geometry, so symmetric twins count as equal."""
        def dist(q):
            if pts is not None:
                return pose_distance(pts, q.m, M)
            return np.linalg.norm(q.m[:3, 3] - M[:3, 3]) + 20 * np.linalg.norm(q.m[:3, :3] - M[:3, :3])
        best = min((m_ for _, _, m_ in (self.members or [(0, 0, self)])), key=dist)
        c = getattr(self, "ball", None)
        if c is not None:
            # a ball joint takes any orientation about its centre
            Rrel = M[:3, :3] @ self.m[:3, :3].T
            u, _, vt = np.linalg.svd(Rrel)
            Rrel = u @ vt
            if np.linalg.det(Rrel) < 0:
                return best
            Mb = self.m.copy()
            Mb[:3, :3] = Rrel @ self.m[:3, :3]
            Mb[:3, 3] = Rrel @ (self.m[:3, 3] - c) + c
            st = Seat(Mb, list(self.joints), self.engage, [], self.via)
            st.regions = list(getattr(self, "regions", []))
            return st
        if self.axis is None or not (getattr(self, "free_spin", False) or getattr(self, "free_slide", False)):
            return best
        k = self.axis
        # turns: the members' (quarter turns, ...) and, for a free spin, the exact one about the axis
        turns = [m_ for _, _, m_ in (self.members or [])] + [self]
        if getattr(self, "free_spin", False):
            Rrel = M[:3, :3] @ self.m[:3, :3].T
            if np.allclose(Rrel @ k, k, atol=2e-2):
                x = _perp(k)
                y = Rrel @ x
                turns.append(self.moved(0.0, float(np.degrees(np.arctan2(np.cross(x, y) @ k, x @ y)))))
        cand = [best]
        lo, hi = self.slide
        o0 = getattr(self, "offset0", 0.0)
        for q in turns:
            if getattr(self, "free_slide", False):
                q_off = o0 + float((q.m[:3, 3] - self.m[:3, 3]) @ k)
                d = float((M[:3, 3] - q.m[:3, 3]) @ k)
                d = float(np.clip(q_off + d, lo, hi)) - q_off
                m2 = q.m.copy()
                m2[:3, 3] = m2[:3, 3] + k * d
                q2 = Seat(m2, list(self.joints), self.engage, [], self.via)
                q2.regions = list(getattr(self, "regions", []))
                cand.append(q2)
            else:
                cand.append(q)
        return min(cand, key=dist)

    @property
    def score(self):
        return (len(self.joints), round(self.engage, 1))


def _signature_points(item, S, an, scope):
    """Points that tell poses of the item apart up to its own symmetry: bounding box corners of each
    part and connector origins/axis tips."""
    pts = []
    for ins in item:
        f = scope.flat(ins.part) if scope is not None else an.lib.flat(ins.part)
        if f is None or not len(f.tris):
            continue
        p = f.tris.reshape(-1, 3)
        lo, hi = p.min(0), p.max(0)
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        pts.append(c @ ins.m[:3, :3].T + ins.m[:3, 3])
    pts.append(S.O)
    # a centred connector looks the same either way round: no direction tip, so flipped twins match
    tips = [S.O[k] + S.A[k] * 3.0 for k, c in enumerate(S.conns) if not c.center or not _palindrome(c)]
    if tips:
        pts.append(np.array(tips))
    P = np.vstack(pts)
    if len(P) > 256:
        # a big subassembly: a fixed spread of its points tells poses apart just as well, much faster
        lo, hi = P.min(0), P.max(0)
        box = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        P = np.vstack([box, P[np.linspace(0, len(P) - 1, 248).astype(int)]])
    return P


def _palindrome(c) -> bool:
    """A connector that reads the same from both ends (so turning it end for end changes nothing)."""
    if c.kind != "cyl":
        return True
    sw = {"L_": "_L", "_L": "L_"}
    rev = tuple((sw.get(s, s), r, l) for s, r, l in reversed(c.secs))
    return tuple(c.secs) == rev


def item_points(item, an, scope):
    """Points of an item (box corners and connector origins/tips) for symmetry-aware pose comparison."""
    from .connect import world_connectors
    S = world_connectors(item, an.cdb, scope, skip=lambda i: i.role not in ("part", "chain"))
    return _signature_points(item, S, an, scope)


def pose_distance(pts, M1, M2) -> float:
    """Mean distance from each point of pose M1 to the nearest point of pose M2 (0 for symmetric twins)."""
    a = pts @ M1[:3, :3].T + M1[:3, 3]
    b = pts @ M2[:3, :3].T + M2[:3, 3]
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    return float((d.min(1).mean() + d.min(0).mean()) / 2)


def _sig(pts, M):
    w = pts @ M[:3, :3].T + M[:3, 3]
    q = np.round(w * 2).astype(np.int64)          # 0.5 LDU grid
    q = q[np.lexsort(q.T[::-1])]
    return q.tobytes()


class Placer:
    def __init__(self, analyzer, scope=None):
        self.an = analyzer
        self.cdb = analyzer.cdb
        self.scope = scope

    def _wc(self, instances):
        # (each part's connectors kept by its part and very matrix: the model a part is placed on has not moved)
        if hasattr(self.an, "world"):
            return self.an.world(instances, self.scope, skip=lambda i: i.role not in ("part", "chain"))
        return world_connectors(instances, self.cdb, self.scope, skip=lambda i: i.role not in ("part", "chain"))

    def seats(self, item, assembly, targets=None, item_conns=None, limit=50, check_collisions=True,
              near=None, within=None, max_poses=6000, target_conns=None, group=True, holes=False, budget=15.0,
              prefer=None):
        """item: instances in item space; assembly: instances in world.

        targets: restrict to these assembly instance indices; item_conns: restrict to these
        (item instance, connector index) pairs; near/within: only target connectors within `within` of `near`;
        prefer: (the item's middle in item space, a point in the world) - the poses that put it nearest that
        point are kept when there are more than max_poses, whatever their votes.
        """
        import time as _time
        self._deadline = _time.time() + budget
        self._budget = budget
        self.timed_out = False
        S = self._wc(item)
        T = self._wc(assembly)
        if not len(S.conns) or not len(T.conns):
            return []
        tmask = np.ones(len(T.conns), bool)
        if targets is not None:
            tmask &= np.isin(T.inst, list(targets))
        if near is not None:
            tmask &= near_distance(T, near) <= (within or 40.0)
        if target_conns is not None:
            tmask &= np.array([(int(T.inst[k]), int(T.idx[k])) in target_conns for k in range(len(T.conns))])
        self.filled_targets = []
        self.filled_fitting = []
        self._full_keys = set()
        full_idx, by = None, {}
        if SKIP_FILLED and not holes:
            # a hole with its pin in, a stud under a brick, a ball in its socket takes nothing more: leaving them
            # out spends the pose budget on connectors that can still join
            full, by = _filled(T, partners=True)
            full_idx = np.where(tmask & full)[0]
            self.filled_targets = [(int(T.inst[k]), int(T.idx[k]), int(T.inst[by[k]]) if k in by else -1)
                                   for k in full_idx[:20]]
            self._full_keys = {(int(T.inst[k]), int(T.idx[k])) for k in np.where(full)[0]}
            tmask &= ~full
        smask = np.ones(len(S.conns), bool)
        if len(item) > 1 and item_conns is None:
            smask &= ~self._occupied(item, S)
        if item_conns is not None:
            smask[:] = False
            for k in range(len(S.conns)):
                if (int(S.inst[k]), int(S.idx[k])) in item_conns:
                    smask[k] = True
        tree = cKDTree(T.O)
        radius = _item_radius(S) + 2
        poses = {}
        sig_pts = _signature_points(item, S, self.an, self.scope)
        tidx = np.where(tmask)[0]
        cc = _CompatCache(holes)
        # unique-prototype compatibility for the vectorised spin search
        s_uid, s_protos = _uids(S.conns)
        t_uid, t_protos = _uids(T.conns)
        CM = np.array([[cc(a, b) for b in t_protos] for a in s_protos], bool) if s_protos and t_protos else None
        if full_idx is not None and len(full_idx) and CM is not None and smask.any():
            # the filled ones a connector of this part could have taken: a refusal names those - a suitcase asked
            # into a hand heard of the hand's wrist, filled by its arm, where the facade was in the way (round 33)
            fits_t = CM[np.unique(s_uid[smask])].any(axis=0)
            self.filled_fitting = [(int(T.inst[k]), int(T.idx[k]), int(T.inst[by[k]]) if k in by else -1)
                                   for k in full_idx if fits_t[t_uid[k]]][:20]
        offs = {}
        gen_deadline = _time.time() + 0.6 * budget          # leave time to evaluate what was generated
        for si in np.where(smask)[0]:
            if _time.time() > gen_deadline:
                self.timed_out = True
                break
            cs = S.conns[si]
            ok_t = tidx[CM[s_uid[si], t_uid[tidx]]] if CM is not None else tidx
            for ti in ok_t:
                if _time.time() > gen_deadline:       # one item connector against many targets can take long
                    self.timed_out = True
                    break
                ct = T.conns[ti]
                for sigma in (1.0, -1.0):
                    if not self._direction_ok(cs, ct, sigma):
                        continue
                    key = (id(cs), id(ct), sigma)
                    us = offs.get(key)
                    if us is None:
                        us = offs[key] = axial_offsets(cs, ct, sigma, lattice=len(item) == 1)
                    if not us:
                        continue
                    R0, thetas = self._thetas(S, T, tree, radius, si, ti, sigma, CM, s_uid, t_uid)
                    a_t, o_t = T.A[ti], T.O[ti]
                    Rs = [rot(a_t, th) @ R0 for th in thetas]
                    slide = cs.slide or ct.slide
                    for R in Rs:
                        if _time.time() > gen_deadline:
                            break
                        uu = us
                        if slide and len(S.conns) > 1:
                            uu = sorted(set(us) | set(self._slide_events(S, T, tree, radius, si, ti, R, us, CM, s_uid, t_uid)))
                        for u in uu:
                            M = np.eye(4)
                            M[:3, :3], M[:3, 3] = R, o_t + a_t * u - R @ S.O[si]
                            k = _sig(sig_pts, M)
                            hit = poses.get(k)
                            if hit is None:
                                poses[k] = [M, (int(S.inst[si]), int(S.idx[si]), int(T.inst[ti]), int(T.idx[ti]), int(si), int(ti)), 1]
                            else:
                                hit[2] += 1       # another connector pair agrees on this pose
                    if len(poses) >= 10 * max_poses:
                        break
                if len(poses) >= 10 * max_poses:
                    break
            if len(poses) >= 10 * max_poses:
                break
        # a part with two ball sockets (a link) spanning two balls: the axis-aligned search above cannot find it
        # (a ball joint turns any way); put the sockets on the balls directly and spin about the line between them
        self._two_ball_poses(S, T, smask, tidx, cc, sig_pts, poses,
                             [np.asarray(i_.m, float)[:3, 3] for i_ in assembly])
        # evaluate the poses most connector pairs agree on first (multi-point seats get many votes)
        self.poses_made = len(poses)
        if len(poses) > max_poses:
            items_ = list(poses.items())
            keep = sorted(items_, key=lambda kv: -kv[1][2])[:max_poses]
            if prefer is not None:
                # ... and the poses nearest the place asked for, whatever their votes: LEGO's bogie plate, its pin
                # asked into a train base's round hole, lost to 6,000 poses of its 24 holes on the studs on top
                # (a pose of one pin has one vote; round 37)
                c_, p_ = (np.asarray(v, float) for v in prefer)
                Ms_ = np.stack([kv[1][0] for kv in items_])
                d_ = np.linalg.norm(np.einsum("nij,j->ni", Ms_[:, :3, :3], c_) + Ms_[:, :3, 3] - p_, axis=1)
                have_ = {kv[0] for kv in keep}
                near_ = [items_[i] for i in np.argsort(d_)[:max_poses // 6] if items_[i][0] not in have_]
                keep = keep[:max_poses - len(near_)] + near_
            poses = dict(keep)
        ev = _Evaluator(S, T, cc)
        self._ev = ev
        self.gen_stats = dict(item_connectors=int(smask.sum()), target_connectors=int(len(tidx)),
                              compatible_pairs=int(sum(1 for si in np.where(smask)[0] for ti in tidx
                                                      if cc(S.conns[si], T.conns[ti]))) if len(tidx) < 3000 else -1,
                              poses=len(poses))
        seats = []
        for n_, (M, via, _, *fc) in enumerate(poses.values()):
            if n_ % 200 == 0 and _time.time() > self._deadline:
                self.timed_out = True
                break
            st = ev(M, via)
            if st is not None:
                if fc:
                    st.facing = fc[0]
                seats.append(st)
        # (a clip that catches under 3 LDU of a bar's end holds nothing: a flag on one of a row of handles end to end
        # was slid along their line until its third clip caught the next one's bar - each clip at a bar's end -
        # and it beat the seat of two clips full on its own handle's bar; round 33's market)
        weak_ = lambda s: sum(1 for j in s.joints if j[2] == "clip" and j[3] < 3.0)
        # (of seats with as many joints, the one by a snap made for the pair - a generic snap, "fixed": a
        # projectile in its shooter's barrel, a glass in its frame - before a stud's or a bar's that any part of
        # the size would take: a spring shooter's projectile went upright into a stud on top of it, round 37)
        made_ = lambda s: sum(1 for j in s.joints if j[2] == "fixed")
        # (track onto track: end to end by the track's own joint first - a straight asked on at the next one's
        # end had 36 seats stacking it on the sleepers' studs before the two that join the ends; round 37)
        trk_ = any(getattr(c_, "group", None) == "traintrk" for c_ in S.conns)
        stk_ = (lambda s: made_(s) == 0) if trk_ else (lambda s: False)
        seats.sort(key=lambda s: (stk_(s), -(len(s.joints) - weak_(s)), -len(s.joints), -made_(s), -s.engage,
                                  -(getattr(s, "facing", None) or -9.0)))
        if group:
            seats = self._group(seats, S, T)
        if check_collisions:
            # a part held by one ball only turns any way about it, and the few poses found along the connectors'
            # axes may all run into the ball's own stem (a link's cup on a tow ball under a beam: "all 4
            # candidate seats collide"): the other quarter-turn orientations about the ball as well
            extra = []
            for st in seats:
                c = getattr(st, "ball", None)
                if c is None:
                    continue
                for R in _cube_rotations():
                    if np.allclose(R, np.eye(3)):
                        continue
                    Mb = st.m.copy()
                    Mb[:3, :3] = R @ st.m[:3, :3]
                    Mb[:3, 3] = R @ (st.m[:3, 3] - c) + c
                    q = Seat(Mb, list(st.joints), st.engage, [], st.via)
                    for k in ("axis", "point", "free_spin", "free_slide", "ball", "slide_full"):
                        if hasattr(st, k):
                            setattr(q, k, getattr(st, k))
                    extra.append(q)
            return self.filter_collisions(item, assembly, seats + extra, limit)
        return seats[:limit]

    @staticmethod
    def _two_ball_poses(S, T, smask, tidx, cc, sig_pts, poses, origins, tol=0.6, step=15):
        def sph(c):
            return c.kind == "gen" and str(getattr(c, "bounding", ("",))[0]).startswith("sph")
        sk = [k for k in np.where(smask)[0] if sph(S.conns[k])]
        tk = [k for k in tidx if sph(T.conns[k])]
        if len(sk) < 2 or len(tk) < 2 or len(tk) > 60:
            return
        for a in sk:
            for b in sk:
                if a == b:
                    continue
                vs = S.O[b] - S.O[a]; ls = float(np.linalg.norm(vs))
                if ls < 1:
                    continue
                for i in tk:
                    if not cc(S.conns[a], T.conns[i]):
                        continue
                    for j in tk:
                        if i == j or int(T.inst[i]) == int(T.inst[j]) or not cc(S.conns[b], T.conns[j]):
                            continue
                        vt = T.O[j] - T.O[i]; lt = float(np.linalg.norm(vt))
                        if abs(lt - ls) > tol:
                            continue
                        R0 = _rotation_onto(vs / ls, vt / lt)
                        u = vt / lt
                        # the cups must open towards each ball's stem (from its part's origin to the ball)
                        stems = []
                        for sc, tc in ((a, i), (b, j)):
                            d = T.O[tc] - origins[int(T.inst[tc])]
                            stems.append((sc, d / np.linalg.norm(d) if np.linalg.norm(d) > 2 else None))
                        def facing(th):
                            # a cup's axis lies along its ball's stem (its sign is not reliable across parts:
                            # some links have cups opening opposite ways); the sign only breaks ties
                            R = rot(u, np.radians(th)) @ R0
                            dots = [float((R @ S.A[sc]) @ dv) for sc, dv in stems if dv is not None]
                            return min(abs(d) for d in dots) + 0.01 * float(np.mean(dots)) if dots else 0.0
                        best = max(np.arange(0, 360, 1.0), key=facing) if any(d is not None for _, d in stems) else 0.0
                        # the best-facing spin first, then the rest of the turn (the collision check takes the
                        # best-facing free one)
                        for th in [best, best + 15, best - 15] + [best + d for d in range(30, 360, 30)]:
                            R = rot(u, np.radians(th)) @ R0
                            M = np.eye(4)
                            M[:3, :3], M[:3, 3] = R, T.O[i] - R @ S.O[a]
                            k = _sig(sig_pts, M)
                            if k not in poses:
                                poses[k] = [M, (int(S.inst[a]), int(S.idx[a]), int(T.inst[i]), int(T.idx[i]), int(a), int(i)), 2,
                                            facing(th)]
                            elif len(poses[k]) == 3:
                                poses[k].append(facing(th))     # found by the axis search too

    @staticmethod
    def _group(seats, S, T):
        """Merge poses with the same joints (same connectors, same direction) into one seat."""
        groups: dict = {}
        order = []
        for st in seats:
            si, ti = st.via[4], st.via[5]
            a = T.A[ti]
            sgn = 1 if (st.m[:3, :3] @ S.A[si]) @ a > 0 else -1
            key = (frozenset((j[0], j[4], j[1], j[5]) for j in st.joints), sgn)
            g = groups.get(key)
            if g is None:
                groups[key] = g = []
                order.append(key)
            g.append(st)
        out = []
        for key in order:
            g = groups[key]
            rep = g[0]
            si, ti = rep.via[4], rep.via[5]
            ax, pt = T.A[ti], T.O[ti]
            # offsets are measured between connector midpoints: 0 = the item's connector centred on the target's
            cs_, ct_ = S.conns[si], T.conns[ti]
            smid = S.O[si] + S.A[si] * (cs_.s0 + cs_.total / 2)
            tmid = pt + ax * (ct_.s0 + ct_.total / 2)
            mem = []
            for st in g:
                # where the item's connector sits along the target connector's axis (0 = its origin)
                off = float((st.m[:3, :3] @ smid + st.m[:3, 3] - tmid) @ ax)
                Rrel = st.m[:3, :3] @ rep.m[:3, :3].T
                # angle of Rrel about the axis
                x = _perp(ax)
                y = Rrel @ x
                ang = float(np.degrees(np.arctan2(np.cross(x, y) @ ax, x @ y)))
                mem.append((round(off, 2), round(ang % 360, 2), st))
            # representative: the best-engaged member closest to no turn; angles relative to it
            if any(getattr(m_[2], "facing", None) is not None for m_ in mem):
                # a link on two balls: cups facing the balls' stems first
                mem.sort(key=lambda m_: -(getattr(m_[2], "facing", None) or -9.0))
            else:
                mem.sort(key=lambda m_: (-m_[2].engage, min(m_[1], 360 - m_[1]), abs(m_[0])))
            rep = mem[0][2]
            base_a = mem[0][1]
            rep.members = [(o, round((a - base_a) % 360, 2), st) for o, a, st in mem]
            rep.axis, rep.point = ax.copy(), pt.copy()
            js = getattr(rep, "jobjs", [])
            par = bool(js) and all(abs(abs(j.axis @ ax) - 1) < 1e-3 for j in js)
            coax = par and all(np.linalg.norm((j.point - pt) - ax * ((j.point - pt) @ ax)) < 0.6 for j in js)
            rep.free_spin = coax and not any(j.lock or j.kind in ("ball", "fixed") for j in js)
            # joints on parallel axes (two pins, an axle and a pin) still let the part slide along them together
            # (for subassemblies: single parts on parallel pins keep their lattice positions, which are the
            # flush ones, and scanning them all costs time)
            multi = len(set(S.inst.tolist())) > 1
            rep.free_slide = (par if SLIDE_PARALLEL and not multi else coax) and all(j.slide for j in js)
            if rep.free_slide:
                sgn_ = 1.0 if float((rep.m[:3, :3] @ S.A[si]) @ ax) > 0 else -1.0
                er = engaged_range(S.conns[si], T.conns[ti], sgn_)
                if er is not None:
                    rep.slide_full = er
            balls = [j for j in js if j.kind == "ball"]
            rep.ball = balls[0].point.copy() if js and len(balls) == len(js) and \
                all(np.linalg.norm(j.point - balls[0].point) < 0.6 for j in balls) else None
            rep.offset0 = float((rep.m[:3, :3] @ smid + rep.m[:3, 3] - tmid) @ ax)
            out.append(rep)
        return out

    def _occupied(self, item, S):
        """Connectors of a multi-part item already filled by its own parts (a hole with its pin in)."""
        from .connect import STRICT, candidate_pairs
        occ = np.zeros(len(S.conns), bool)
        eng = np.zeros(len(S.conns))
        for i, j in candidate_pairs(S):
            jt = test_pair(S, int(i), int(j), tol=STRICT)
            if jt is not None:
                eng[i] += jt.engage
                eng[j] += jt.engage
        for k, c in enumerate(S.conns):
            if c.kind == "cyl" and eng[k] >= c.total - 1.0:
                occ[k] = True
        return occ

    @staticmethod
    def _direction_ok(cs, ct, sigma):
        if cs.kind == "gen":
            return sigma > 0
        if cs.kind != "cyl" or ct.kind != "cyl":
            return True
        m, f = (cs, ct) if cs.male else (ct, cs)
        # a male closed at its base can only enter a female from her open end. With one cap each, work it out
        # from the caps, not the axis convention (a socket from a mirrored primitive, e.g. stud4o upside
        # down under round tiles, has its axis the other way round and the cap at the other end)
        if m.capA != m.capB and f.capA != f.capB:
            tip = 1.0 if m.capA else -1.0           # male: base at the capped end, tip along +axis if capA
            push = 1.0 if f.capB else -1.0          # female: from the open end towards the capped one
            return sigma == tip * push
        if (m.capA or m.capB) and (f.capA or f.capB):
            return sigma > 0
        return True

    def _slide_events(self, S, T, tree, radius, si, ti, R, us, CM, s_uid, t_uid):
        """Offsets along the target axis at which a second item connector lines up with a second target
        connector (the item turned by R, its connector si on the axis of ti)."""
        k, o_t = T.A[ti], T.O[ti]
        lo, hi = min(us), max(us)
        near = np.array([j for j in tree.query_ball_point(o_t, radius + (hi - lo)) if j != ti], int)
        if not len(near):
            return []
        sj = np.array([j for j in range(len(S.conns)) if j != si], int)
        ok = CM[s_uid[sj][:, None], t_uid[near][None, :]] if CM is not None else np.ones((len(sj), len(near)), bool)
        I, J = np.nonzero(ok)
        if not len(I):
            return []
        SJ, TJ = sj[I], near[J]
        V = S.A[SJ] @ R.T
        A2 = T.A[TJ]
        par = np.abs(np.einsum("ij,ij->i", V, A2))
        m = par > 1 - 1e-3                        # second connector parallel to its target
        if not m.any():
            return []
        Q = (S.O[SJ[m]] - S.O[si]) @ R.T + o_t   # its origin when u = 0
        O2, a2 = T.O[TJ[m]], A2[m]
        # u such that Q + k u lies on the line (O2, a2): remove the a2 component, solve along k
        Pk = k - a2 * (a2 @ k)[:, None]
        d = (Q - O2) - a2 * np.einsum("ij,ij->i", Q - O2, a2)[:, None]
        den = np.einsum("ij,ij->i", Pk, Pk)
        out = []
        sel = den > 1e-6                          # connector not parallel to the slide axis
        if sel.any():
            u = -np.einsum("ij,ij->i", Pk[sel], d[sel]) / den[sel]
            res = np.linalg.norm(d[sel] + Pk[sel] * u[:, None], axis=1)
            good = (res <= LAT_TOL) & (u >= lo - 1e-6) & (u <= hi + 1e-6)
            out += np.round(u[good], 4).tolist()
        return out[:64]

    def _thetas(self, S, T, tree, radius, si, ti, sigma, CM, s_uid, t_uid):
        """Base rotation and the spins about the target axis worth trying (independent of the offset)."""
        cs, ct = S.conns[si], T.conns[ti]
        k, x_t, o_t = T.A[ti], T.X[ti], T.O[ti]
        R0 = frame(sigma * k, x_t) @ frame(S.A[si], S.X[si]).T
        if cs.kind == "gen" and cs.placement == "abs":
            return R0, [0.0]
        lock = cs.kind == "cyl" and ct.kind == "cyl" and _locks(*((cs, ct) if cs.male else (ct, cs)))
        quarter = [j * np.pi / 2 for j in range(4)]
        if lock or cs.kind == "gen" or len(S.conns) < 2:
            return R0, quarter
        near = np.array([j for j in tree.query_ball_point(o_t, radius) if j != ti], int)
        if not len(near):
            return R0, quarter
        sj = np.array([j for j in range(len(S.conns)) if j != si], int)
        ok = CM[s_uid[sj][:, None], t_uid[near][None, :]] if CM is not None else np.ones((len(sj), len(near)), bool)
        I, J = np.nonzero(ok)
        if not len(I):
            return R0, quarter
        SJ, TJ = sj[I], near[J]
        V = (S.A[SJ] @ R0.T)                        # item directions after the base turn
        Q = (S.O[SJ] - S.O[si]) @ R0.T              # item origins relative to the seated connector
        A2, O2 = T.A[TJ], T.O[TJ] - o_t
        vk, ak = V @ k, A2 @ k
        out = set(quarter)
        # (a) second connector parallel to the axis: radii must agree, angle between radial vectors
        par = (np.abs(np.abs(vk) - 1) < 1e-3) & (np.abs(np.abs(ak) - 1) < 1e-3) & (np.abs(vk - ak) < 1e-3)
        if par.any():
            qp = Q[par] - np.outer(Q[par] @ k, k)
            op = O2[par] - np.outer(O2[par] @ k, k)
            rq, ro = np.linalg.norm(qp, axis=1), np.linalg.norm(op, axis=1)
            good = (rq > 1e-3) & (np.abs(rq - ro) <= LAT_TOL)
            th = np.arctan2(np.cross(qp[good], op[good]) @ k, np.einsum("ij,ij->i", qp[good], op[good]))
            out |= set(np.round(th % (2 * np.pi), 5).tolist())
        # (b) second connector at an angle to the axis: directions must be able to meet, and the two
        # lines must be equally far from the axis (both are kept by turning about it)
        for sg in (1.0, -1.0):
            m = (~par) & (np.abs(vk - sg * ak) < 1e-3) & (np.abs(np.abs(vk) - 1) > 1e-3)
            if not m.any():
                continue
            vp = V[m] - np.outer(vk[m], k)
            ap = sg * A2[m] - np.outer(sg * ak[m], k)
            th = np.arctan2(np.cross(vp, ap) @ k, np.einsum("ij,ij->i", vp, ap))
            dq = _line_axis_dist(Q[m], V[m], k)
            do = _line_axis_dist(O2[m], A2[m], k)
            good = np.abs(dq - do) <= LAT_TOL
            out |= set(np.round(th[good] % (2 * np.pi), 5).tolist())
        return R0, sorted(out)

    def _prepare(self, item, assembly):
        from .collide import Collider
        an = self.an
        scope = self.scope
        flat_of = (lambda ins: scope.flat(ins.part)) if scope is not None else (lambda ins: an.lib.flat(ins.part))
        col = Collider(flat_of, an.cache)
        akeys = [an._key(scope, i.part) for i in assembly]
        lo, hi = col.aabbs(assembly, akeys)
        for k, i in enumerate(assembly):
            if i.role not in ("part", "chain"):
                lo[k], hi[k] = np.inf, -np.inf
        ikeys = [an._key(scope, i.part) for i in item]
        return dict(col=col, akeys=akeys, lo=lo, hi=hi, ikeys=ikeys)

    def _collide(self, item, assembly, st: Seat, ctx=None, stop_after: int = 1):
        from .collide import _rigid
        from .fits import explain
        ctx = ctx or self._prepare(item, assembly)
        col = ctx["col"]
        aobj = ctx.setdefault("aobj", {})
        iobj = ctx.setdefault("iobj", {})
        regs = {}
        for a, b, r in getattr(st, "regions", []):
            regs.setdefault((a, b), []).append(r)
        st.collisions = []
        if "ibox" not in ctx:
            # item part boxes in item space (8 corners each)
            ib = []
            for ii, ins in enumerate(item):
                f = col.flat_of(ins)
                if f is None or not len(f.tris) or ins.role not in ("part", "chain"):
                    ib.append(None)
                    continue
                lo, hi = f.bbox()
                cc = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                ib.append(cc @ ins.m[:3, :3].T + ins.m[:3, 3])
            ctx["ibox"] = ib
        L, H = ctx["lo"], ctx["hi"]
        # pairs that collided for earlier candidates are the likeliest to collide again: try them first
        hot = ctx.setdefault("hot", collections.Counter())
        order = sorted(range(len(item)), key=lambda ii: -sum(v for (a, _), v in hot.items() if a == ii))
        for ii in order:
            ins = item[ii]
            box = ctx["ibox"][ii]
            if box is None:
                continue
            w = box @ st.m[:3, :3].T + st.m[:3, 3]
            lo, hi = w.min(0) + 0.1, w.max(0) - 0.1
            hit = np.where((L[:, 0] <= hi[0]) & (H[:, 0] >= lo[0]) & (L[:, 1] <= hi[1]) & (H[:, 1] >= lo[1])
                           & (L[:, 2] <= hi[2]) & (H[:, 2] >= lo[2]))[0]
            if not len(hit):
                continue
            mm = st.m @ ins.m
            c = copy.copy(ins)
            c.m = mm
            if _rigid(mm):
                oi = iobj.get(ii)
                if oi is None:
                    oi = iobj[ii] = col.obj(c, ctx["ikeys"][ii])[0]
                if oi is None:
                    continue
                col.place(oi, mm)
            else:
                oi = col.obj(c, ctx["ikeys"][ii])[0]
                if oi is None:
                    continue
            for j in hit:
                other = assembly[j]
                if c.role == "chain" and other.role == "chain":
                    continue
                oj = aobj.get(int(j), False)
                if oj is False:
                    oj = aobj[int(j)] = col.obj(other, ctx["akeys"][j])[0]
                if oj is None:
                    continue
                pts = col.collide_objs(oi, oj)
                if pts is None:
                    continue
                rr = regs.get((ii, int(j)))
                ka = self.an.kind_of(c, self.scope)
                kb = self.an.kind_of(other, self.scope)
                special = ka.kind != "other" and kb.kind != "other"
                if rr:
                    # as the verdict: exactly joined parts may overlap shallowly (< 0.9 LDU) away from the joint.
                    # Asked first: a yes/no test, before the contact points are gathered (they can be thousands).
                    # Each of the three below excuses the pair alone, so the order changes no answer
                    ci_, _ = col.obj(c, ctx["ikeys"][ii], 0.45)
                    cj_, _ = col.obj(other, ctx["akeys"][j], 0.45)
                    if ci_ is not None and cj_ is not None and col.collide_objs(ci_, cj_) is None:
                        continue
                    from .analysis import _drawn_into
                    if _drawn_into(c.part, other.part):
                        # (a saddle on a horse: LDraw draws them up to 2 LDU into each other, as the verdict
                        # lets them be)
                        ci_, _ = col.obj(c, ctx["ikeys"][ii], 1.0)
                        cj_, _ = col.obj(other, ctx["akeys"][j], 1.0)
                        if ci_ is not None and cj_ is not None and col.collide_objs(ci_, cj_) is None:
                            continue
                if rr or special:
                    pts = col.collide_objs(oi, oj, max_contacts=4000)
                    if rr:
                        inside = np.zeros(len(pts), bool)
                        for r in rr:
                            inside |= r.contains(pts)
                        pts = pts[~inside]
                    if not len(pts):
                        continue
                    if special and explain(c, other, ka, kb, pts):
                        continue
                if not rr and (TIGHT_AS_THE_VERDICT or getattr(self, "_tight", False)):
                    # (as the verdict: two parts not joined that are less than 0.9 LDU into each other - a file's
                    # rounding - are tight, not in each other. attach() said every seat collided where add_part()
                    # at the very pose was clean: a rail depot's brick against its turntable; round 32. Only on a
                    # second pass, when no seat is clear (Session.seats): a stud pushed past a pin hole's
                    # counterbore is less than 0.9 LDU into it too, and the seats clear of everything come first)
                    ci_, _ = col.obj(c, ctx["ikeys"][ii], 0.45)
                    cj_, _ = col.obj(other, ctx["akeys"][j], 0.45)
                    if ci_ is not None and cj_ is not None and col.collide_objs(ci_, cj_) is None:
                        continue
                st.collisions.append((ii, int(j), 0.2))
                hot[(ii, int(j))] += 1
                if len({c_[1] for c_ in st.collisions}) >= stop_after:
                    return st             # one collision is enough to reject a candidate
        return st

    def filter_collisions(self, item, assembly, seats, limit, max_members=16, ranges=True):
        """Keep seats with a collision-free pose. For seats that slide or turn freely, find the free
        intervals (their ends are where the item meets a neighbour: flush positions) and use a free pose
        as the representative."""
        out = []
        ctx = self._prepare(item, assembly)
        self.last_stats = dict(candidates=len(seats), collided=0, hot=None)
        self.blocked = []                 # rejected seats (to say what blocks a better one)
        self._ctx = ctx
        import time as _time
        dl = getattr(self, "_deadline", float("inf"))
        hard = dl + 0.5 * getattr(self, "_budget", 15.0)
        for st in seats:
            now = _time.time()
            if (now > dl and out) or now > hard:
                self.timed_out = True
                break
            free_st = None
            if ranges and (getattr(st, "free_slide", False) or getattr(st, "free_spin", False)):
                free_st = self._free_ranges(item, assembly, st, ctx)
                if free_st is None and st.members and not getattr(st, "free_slide", False):
                    # it turns freely but sits at one of several depths: the representative's depth may be the
                    # blocked one, so scan the turn at the other depths too
                    tried = {round(float(o), 1) for o, _, m_ in st.members if m_ is st}
                    for o, a, mst in st.members:
                        if round(float(o), 1) in tried or len(tried) > 4:
                            continue
                        if getattr(self, "keep_turn", False) and not getattr(st, "align_spin_free", False) and \
                                not np.allclose(mst.m[:3, :3], st.m[:3, :3], atol=1e-6):
                            continue              # (align=: turned otherwise than asked)
                        tried.add(round(float(o), 1))
                        for k in ("axis", "point", "free_spin", "free_slide", "ball", "slide_full"):
                            if getattr(mst, k, None) is None and getattr(st, k, None) is not None:
                                setattr(mst, k, getattr(st, k))
                        mst.members = [(o_, a_, m_) for o_, a_, m_ in st.members if abs(o_ - o) < 0.05]
                        free_st = self._free_ranges(item, assembly, mst, ctx)
                        if free_st is not None:
                            break
            elif st.members:
                mem = st.members
                if len(mem) > max_members:
                    o0 = mem[0][0]
                    near = sorted(range(1, len(mem)), key=lambda i: abs(mem[i][0] - o0) + min(mem[i][1], 360 - mem[i][1]) / 9)
                    idx = [0] + near[:max_members // 2] + list(np.linspace(1, len(mem) - 1, max_members // 2).astype(int))
                    mem = [mem[i] for i in dict.fromkeys(idx)]
                for o, a, mst in mem:
                    self._collide(item, assembly, mst, ctx)
                    if not mst.collisions:
                        free_st = mst
                        ba = a
                        mst.members = [(o_, round((a_ - ba) % 360, 2), m_) for o_, a_, m_ in st.members]
                        mst.offset0 = o
                        break
            else:
                self._collide(item, assembly, st, ctx)
                if not st.collisions:
                    free_st = st
            if free_st is None:
                self.last_stats["collided"] += 1
                if len(self.blocked) < 400:
                    self.blocked.append(st)
                continue
            for k in ("axis", "point", "free_spin", "free_slide", "ball", "slide_full"):
                if getattr(free_st, k, None) is None and getattr(st, k, None) is not None:
                    setattr(free_st, k, getattr(st, k))
            if free_st is not st and not free_st.members and st.members:
                free_st.members = st.members
            free_st.checker = (self, item, assembly, ctx)
            out.append(free_st)
            if len(out) >= limit:
                break
        hot = ctx.get("hot")
        if hot:
            (ii, j), n = hot.most_common(1)[0]
            self.last_stats["hot"] = (ii, j, n)
        return out

    def nearly_free(self, item, assembly, seats, more_than: int, max_blockers: int = 2, budget: float = 3.0):
        """Among rejected seats making more than `more_than` joints, the one with the most joints that collides
        with at most `max_blockers` parts (counting stops past that). Poses pushed through the model make many
        connector contacts and many collisions: they are passed over."""
        import time as _time
        ctx = getattr(self, "_ctx", None) or self._prepare(item, assembly)
        t_end = _time.time() + budget
        full = getattr(self, "_full_keys", set())
        for st in sorted((s for s in seats if len(s.joints) > more_than), key=lambda s: -len(s.joints)):
            if _time.time() > t_end:
                break
            if any((j[1], j[5]) in full for j in st.joints):
                continue                          # it would use a hole another part already fills
            q = copy.copy(st)
            self._collide(item, assembly, q, ctx, stop_after=max_blockers + 1)
            hit = {c[1] for c in q.collisions}
            # a pose that runs into a part it also joins is wrong itself, not blocked
            if hit and len(hit) <= max_blockers and not hit & {j[1] for j in st.joints}:
                return st
        return None

    def _reevaluate(self, q, like):
        """Joints of a pose made by moving a seat (they can differ from the seat it came from)."""
        ev = getattr(self, "_ev", None)
        if ev is None:
            return q
        r = ev(q.m, q.via or like.via)
        if r is None:
            return None
        for k in ("axis", "point", "free_spin", "free_slide", "ball", "slide_full", "angle0", "collisions"):
            if hasattr(q, k) and getattr(q, k) is not None:
                setattr(r, k, getattr(q, k))
            elif getattr(like, k, None) is not None and not hasattr(r, k):
                setattr(r, k, getattr(like, k))
        r.members = q.members or like.members
        return r

    def _past_closed_end(self, item, assembly, q, tol: float = 0.1) -> bool:
        """Has a shaft in this pose run on through the closed end of a hole it slides in - the hub face behind a
        wheel's axle hole, the wall between an axle joiner's two holes? The mesh test lets it a few LDU into
        such a wall before it calls it a collision (thin walls); the hole's own end is where a hand stops."""
        ev = getattr(self, "_ev", None)
        if ev is None or not q.joints:
            return False
        S, T = ev.S, ev.T
        try:
            srow = getattr(ev, "_srow", None)
            if srow is None:
                srow = ev._srow = {(int(S.inst[k]), int(S.idx[k])): k for k in range(len(S.conns))}
            trow = getattr(ev, "_trow", None)
            if trow is None:
                trow = ev._trow = {(int(T.inst[k]), int(T.idx[k])): k for k in range(len(T.conns))}
            R, t = q.m[:3, :3], q.m[:3, 3]
            for j in q.joints:
                ks, kt = srow.get((j[0], j[4])), trow.get((j[1], j[5]))
                if ks is None or kt is None:
                    continue
                cs, ct = S.conns[ks], T.conns[kt]
                if cs.kind != "cyl" or ct.kind != "cyl" or cs.male == ct.male or not (cs.slide or ct.slide):
                    continue
                so, sa = R @ S.O[ks] + t, R @ S.A[ks]
                if cs.male:
                    m, mo, ma, f, fo, fa = cs, so, sa, ct, T.O[kt], T.A[kt]
                    closed = self.an.hole_closed(assembly[int(T.inst[kt])].part, self.scope, int(T.idx[kt]))
                else:
                    m, mo, ma, f, fo, fa = ct, T.O[kt], T.A[kt], cs, so, sa
                    closed = self.an.hole_closed(item[int(S.inst[ks])].part, self.scope, int(S.idx[ks]))
                if not any(closed):
                    continue
                fa = fa / max(float(np.linalg.norm(fa)), 1e-9)
                e0, e1 = sorted((float((mo + ma * m.s0 - fo) @ fa), float((mo + ma * (m.s0 + m.total) - fo) @ fa)))
                if (closed[0] and e0 < f.s0 - tol) or (closed[1] and e1 > f.s0 + f.total + tol):
                    return True
        except (KeyError, AttributeError, IndexError):
            return False
        return False

    def _flush_offsets(self, item, st, o0: float) -> list:
        """Offsets at which a section boundary of the part's joined connector lies on a section boundary of the
        target connector it joins (ends, collars, counterbores): the positions a real part stops at."""
        ev = getattr(self, "_ev", None)
        ax = getattr(st, "axis", None)
        if ev is None or ax is None or not st.joints:
            return []
        S, T = ev.S, ev.T
        k_ = np.asarray(ax, float) / max(np.linalg.norm(ax), 1e-9)
        out = set()
        try:
            srow = getattr(ev, "_srow", None)
            if srow is None:
                srow = ev._srow = {(int(S.inst[k]), int(S.idx[k])): k for k in range(len(S.conns))}
            trow = getattr(ev, "_trow", None)
            if trow is None:
                trow = ev._trow = {(int(T.inst[k]), int(T.idx[k])): k for k in range(len(T.conns))}
            def bounds(c):
                s, b = c.s0, [c.s0]
                for _, _, ln in c.secs:
                    s += ln; b.append(s)
                return b
            for j in st.joints[:4]:
                ks, kt = srow[(j[0], j[4])], trow[(j[1], j[5])]
                cs, ct = S.conns[ks], T.conns[kt]
                if cs.kind != "cyl" or ct.kind != "cyl":
                    continue
                so = st.m[:3, :3] @ S.O[ks] + st.m[:3, 3]
                sa = st.m[:3, :3] @ S.A[ks]
                for a in bounds(cs):
                    pa = float((so + sa * a) @ k_)
                    for b in bounds(ct):
                        pb = float((T.O[kt] + T.A[kt] * b) @ k_)
                        out.add(round(o0 + (pb - pa), 3))
        except (KeyError, AttributeError, IndexError):
            return []
        return sorted(out)[:64]

    def _centred_offset(self, item, st, o0: float) -> float:
        """For one part whose shaft (pin, axle) goes through holes: the offset that puts the shaft's middle at the
        middle of the holes it joins. Anything else: the seat's own offset."""
        ev = getattr(self, "_ev", None)
        ax = getattr(st, "axis", None)
        if ev is None or ax is None or len(item) != 1 or not st.joints:
            return o0
        S, T = ev.S, ev.T
        try:
            srow = {(int(S.inst[k]), int(S.idx[k])): k for k in range(len(S.conns))}
            trow = getattr(ev, "_trow", None)
            if trow is None:
                trow = ev._trow = {(int(T.inst[k]), int(T.idx[k])): k for k in range(len(T.conns))}
            sk = {srow[(j[0], j[4])] for j in st.joints}
            if len(sk) != 1:
                return o0                         # several connectors of the part in play: not one shaft
            k = sk.pop()
            c = S.conns[k]
            if c.kind != "cyl" or not c.male:
                return o0
            mid = st.m[:3, :3] @ (S.O[k] + S.A[k] * (c.s0 + c.total / 2)) + st.m[:3, 3]
            tm = []
            for j in st.joints:
                r = trow[(j[1], j[5])]
                tc = T.conns[r]
                if tc.kind != "cyl" or tc.male:
                    return o0
                tm.append(T.O[r] + T.A[r] * (tc.s0 + tc.total / 2))
            return float(o0 + (np.mean(tm, 0) - mid) @ (ax / np.linalg.norm(ax)))
        except (KeyError, AttributeError, IndexError):
            return o0

    def _room(self, q, ctx, st) -> float:
        """The volume of the box round the item at pose q together with the parts it joins."""
        pts = []
        for ib in ctx.get("ibox") or []:
            if ib is not None and len(ib):
                pts.append(np.asarray(ib, float).reshape(-1, 3) @ q.m[:3, :3].T + q.m[:3, 3])
        lo, hi = ctx["lo"], ctx["hi"]
        for k in {j[1] for j in st.joints}:
            if np.all(np.isfinite(lo[k])) and np.all(np.isfinite(hi[k])):
                pts.append(np.array([lo[k], hi[k]]))
        if not pts:
            return 0.0
        P = np.vstack(pts)
        return float(np.prod(np.maximum(P.max(0) - P.min(0), 1.0)))

    def _free_ranges(self, item, assembly, st, ctx, step_o=2.5, step_a=20.0):
        """Collision-free slide intervals (at the seat's angle) and spin intervals (at a free offset)."""
        eng_floor = [0.0]
        clash_cap = [np.inf]
        # align= asked for this orientation (session.seats): a seat that turns freely is taken turned so, or not
        # at all - not at the middle of some other free stretch of its turn. (Every blocked one-stud seat of a
        # bogie under a train base was turned all the way round: 15 s an attach, and a seat found free turned
        # away from the asked orientation was returned as if aligned)
        keep_ = bool(getattr(self, "keep_turn", False)) and not getattr(st, "align_spin_free", False)
        worst = lambda q: max((j.clash_depth for j in getattr(q, "jobjs", None) or ()), default=0.0)
        # only=True (session.seats): the parts the item may join. A pose that joins another is not free, and the
        # seat's own joints with others are not asked of the poses it is slid to
        only_ = getattr(self, "only_insts", None)
        need_ = len(st.joints) if only_ is None else max(1, sum(1 for j in st.joints if j[1] in only_))
        def free(do, da):
            # the joints (and so the regions excused) are those of the moved pose, not of the seat
            q = self._reevaluate(st.moved(do, da), st)
            if q is None or len(q.joints) < need_:
                return None
            if only_ is not None and any(j[1] not in only_ for j in q.joints):
                return None
            if q.engage < eng_floor[0] - 1e-6:
                return None
            if worst(q) > clash_cap[0]:
                return None
            if self._past_closed_end(item, assembly, q):
                return None
            self._collide(item, assembly, q, ctx)
            return q if not q.collisions else None

        def refine(f, a, b, tol):
            # a is free, b is not (or the other way round): bisect to the boundary, return the free end
            fa = f(a) is not None
            while abs(b - a) > tol:
                m = (a + b) / 2
                if (f(m) is not None) == fa:
                    a = m
                else:
                    b = m
            return a if fa else b

        o0 = getattr(st, "offset0", 0.0)
        lo, hi = st.slide
        slides, spins = [], []
        base_do = 0.0
        if getattr(st, "free_slide", False) and hi - lo > 1e-6:
            mem_o = [o for o, _, _ in st.members if lo - 1e-6 <= o <= hi + 1e-6]
            # a grid aligned to 0 (connector midpoints level): along an axle parts sit on the half-module
            # lattice, and a part that just fits a gap is free at one offset only (a zero-width interval)
            grid = np.arange(np.ceil(lo / step_o) * step_o, hi + 1e-9, step_o)
            # ... and the world lattice: an axle placed off it (centre at x=29.5) puts the gap a bush exactly
            # fits (between parts on the lattice) between two points of the first grid (S3: a half bush between
            # a thin beam at x=-15 and a beam face at x=0 was never offered)
            k_ = np.asarray(st.axis, float) / max(np.linalg.norm(st.axis), 1e-9)
            c0 = float(st.m[:3, 3] @ k_)
            wgrid = np.array([])
            if abs(c0 / step_o - round(c0 / step_o)) > 0.01 and np.max(np.abs(k_)) > 0.999:
                d_lo, d_hi = lo - o0, hi - o0
                wgrid = np.arange(np.ceil((c0 + d_lo) / step_o) * step_o, c0 + d_hi + 1e-9, step_o) - c0 + o0
            # ... and where an end of one of the part's connector sections meets an end of a target's (a plate's
            # socket down on a pin's collar, a bush against a stop): such a seat is free at that one offset, on no
            # lattice (a round plate on a 4274's stud end sits at z=-142)
            fl = [o for o in self._flush_offsets(item, st, o0) if lo - 1e-6 <= o <= hi + 1e-6]
            xs = np.unique(np.round(np.concatenate([grid, wgrid, fl, [lo, hi, o0], mem_o]), 4))
            # a seat that also turns freely (a bar in a clip, a beam on a pin) is looked along at other turns too
            # when it is blocked all along at its own: a suitcase hung from a figure's hand by its handle goes into
            # the floor, tilted back it stands on its wheels; a bar in a clip under a platform ran into the
            # platform, turned down it hangs (fire station, train station: "all candidate seats collide")
            turns = [0.0] + ([90.0, 270.0, 180.0, 45.0, 315.0, 135.0, 225.0, 30.0, 330.0, 60.0, 300.0]
                             if getattr(st, "free_spin", False) and not keep_ else [])
            import time as _time
            for a_try in turns:
                if a_try and _time.time() > getattr(self, "_deadline", float("inf")):
                    break
                qs_ = [free(x - o0, a_try) for x in xs]
                if max((q.engage for q in qs_ if q is not None), default=0.0) >= SLIDE_ENGAGE - 1e-6:
                    # where this seat grips over a full length, a position held only by a shoulder (a half pin's
                    # stud end just inside the hole's mouth) is another seat, not somewhere to slide to: prefer=
                    # and slide_to= pulled half pins out to it, long end in the air (stage J, segment 1)
                    eng_floor[0] = SLIDE_ENGAGE
                    qs_ = [q if q is not None and q.engage >= SLIDE_ENGAGE - 1e-6 else None for q in qs_]
                cl_ = [worst(q) for q in qs_ if q is not None]
                if cl_ and min(cl_) <= CLASH_FREE:
                    # where the shaft can stand clear, a pose with its end run past a shoulder inside the hole is
                    # no place to slide to: the mesh test lets it nearly 1 LDU into the narrower bore, and check()
                    # then calls the pose a stop pushed into a hole (a cone put on an axle's end by attach():
                    # stage L). (The ends of the range are found by bisection between the points looked at here:
                    # the cap holds for those too.)
                    clash_cap[0] = CLASH_FREE
                    qs_ = [q if q is not None and worst(q) <= CLASH_FREE else None for q in qs_]
                ok = [q is not None for q in qs_]
                fo = lambda v, a_=a_try: free(v - o0, a_)
                for i, x in enumerate(xs):
                    if ok[i] and (i == 0 or not ok[i - 1]):
                        start = x if i == 0 else _snap_end(fo, refine(fo, x, xs[i - 1], 0.05), +1)
                    if ok[i] and (i == len(xs) - 1 or not ok[i + 1]):
                        end = x if i == len(xs) - 1 else _snap_end(fo, refine(fo, x, xs[i + 1], 0.05), -1)
                        slides.append((round(float(start), 2), round(float(end), 2)))
                if slides:
                    break
            if not slides:
                return None
            # stand at the free offset closest to the representative's - but a single pin or axle through holes
            # stands centred on them (a pin through a motor's two ears was offered 20 LDU to one side; agents
            # left it there and the next part did not fit): the free offset nearest the centred one, the
            # representative's breaking ties
            want = self._centred_offset(item, st, o0)
            dist = lambda r, o: 0 if r[0] <= o <= r[1] else min(abs(r[0] - o), abs(r[1] - o))
            # an axle pin in a round hole: where its pin end grips before where its axle end merely turns in the
            # hole (the default put the axle end of a 43093 in a beam's pin hole: stage K, segment 6)
            def turns_only(r):
                q_ = fo((r[0] + r[1]) / 2)
                return q_ is not None and bool(q_.joints) and all(j[2] == "axle" for j in q_.joints)
            loose = {r: turns_only(r) for r in slides} if len(slides) > 1 else {}
            if not (any(loose.values()) and not all(loose.values())):
                loose = {}
            best = min(slides, key=lambda r: (loose.get(r, False), round(dist(r, want), 2), dist(r, o0)))
            target = min(max(want, best[0]), best[1])
            if loose and not (best[0] <= want <= best[1]):
                # the gripping interval was chosen over the centred one: stand where the pin is pushed home
                # (the end of the interval nearer the hole's centre)
                target = best[1] if abs(best[1] - want) < abs(best[0] - want) else best[0]
            if best[1] - best[0] <= 1.0:
                # a seat that exists only where a shoulder meets a mouth (a stud in a pin hole up to its plate):
                # stand exactly there, not at an end of the tolerance
                inside = [o for o in fl if best[0] - 1e-6 <= o <= best[1] + 1e-6]
                if inside:
                    target = min(inside, key=lambda o: abs(o - target))
            base_do = target - o0
        rep = free(base_do, 0.0)
        if rep is None and slides and not getattr(st, "free_spin", False):
            # the end of a free stretch as found by halving, and rounded: a hair's breadth inside it
            lo_b, hi_b = best
            for back in (0.05, 0.15, 0.5, 1.0):
                t2 = min(max(target + (back if target <= (lo_b + hi_b) / 2 else -back), lo_b), hi_b)
                rep = free(t2 - o0, 0.0)
                if rep is not None:
                    base_do = t2 - o0
                    break
        if getattr(st, "free_spin", False):
            if rep is None and keep_:
                return None
            angs = np.unique(np.round(np.concatenate([np.arange(0.0, 360.0, step_a), [0.0, 90.0, 180.0, 270.0],
                                                      [a % 360 for _, a, _ in st.members]]), 3))
            step_a = float(np.diff(np.append(angs, 360.0)).max())
            ok = [free(base_do, a) is not None for a in angs]
            if not any(ok):
                return None
            if all(ok):
                spins = [(0.0, 360.0)]
            else:
                k0 = ok.index(False)                      # walk round from a blocked angle
                n = len(angs)
                i = 1
                while i <= n:
                    k = (k0 + i) % n
                    if ok[k] and not ok[(k - 1) % n]:
                        prev = angs[(k - 1) % n] - (360.0 if k == 0 else 0.0)
                        a0 = refine(lambda v: free(base_do, v), angs[k], prev, 0.25)
                        j = k
                        while ok[(j + 1) % n] and (j + 1) % n != k:
                            j = (j + 1) % n
                        nxt = angs[(j + 1) % n] + (360.0 if (j + 1) % n == 0 else 0.0)
                        a1 = refine(lambda v: free(base_do, v), angs[j], nxt, 0.25)
                        spins.append((round(a0 % 360, 2), round(a1 % 360, 2)))
                        i += (j - k) % n + 1
                    i += 1
            if rep is None:
                # the representative's own angle is blocked: use the middle of the widest free interval
                a0, a1 = max(spins, key=lambda r: (r[1] - r[0]) % 360 or 360)
                mid = a0 + (((a1 - a0) % 360) or 360) / 2
                rep = free(base_do, mid)
                if rep is None:
                    return None
                rep.angle0 = mid
        if rep is None:
            return None
        js = getattr(st, "jobjs", None) or []
        if getattr(st, "free_spin", False) and js and all(j.kind == "hinge" for j in js) and spins != [(0.0, 360.0)] \
                and not keep_:
            # a door on its frame, a shutter, a lid, a hinge plate: of the quarter turns that are free, stand in
            # the one that takes least room - shut, or flat - not wherever the first pose found happened to be
            a_rep = float(getattr(rep, "angle0", 0.0) or 0.0)
            cands = [(self._room(q_, ctx, st), a_, q_) for a_, q_ in
                     [(a_rep, rep)] + [(a_, free(base_do, a_)) for a_ in (0.0, 90.0, 180.0, 270.0) if abs(a_ - a_rep) > 1e-6]
                     if q_ is not None]
            v_min = min(c_[0] for c_ in cands)
            v_, a_, q_ = min((c_ for c_ in cands if c_[0] <= v_min * 1.02 + 1.0), key=lambda c_: c_[1])
            if q_ is not rep:
                rep = q_
                rep.angle0 = a_
        rep.free_slides = slides
        rep.free_spins = spins
        rep.offset0 = o0 + base_do
        rep.angle0 = getattr(rep, "angle0", 0.0)
        rep.members = [(round(o, 2), a, m_) for o, a, m_ in st.members]
        # flush positions (ends of the free slide intervals) are members you can ask for by offset
        for r0, r1 in slides:
            for x in {r0, r1}:
                q = st.moved(x - o0, 0.0)
                rep.members.append((round(x, 2), 0.0, q))
        rep.slide_range = (lo, hi)
        return rep


def engaged_range(cs, ct, sigma, step=0.5):
    """Midpoint offsets (item connector centre minus target connector centre, along the target axis) over
    which this pair stays joined: enough snug overlap and nothing blocked."""
    from .connect import SLIDE_ENGAGE, _intervals
    if cs.kind != "cyl" or ct.kind != "cyl" or cs.male == ct.male:
        return None
    m, f, male_is_s = (cs, ct, True) if cs.male else (ct, cs, False)
    need = min(SLIDE_ENGAGE, 0.9 * m.total, 0.9 * f.total)
    fsec = _intervals(f, 1.0, 0.0)
    smid = cs.s0 + cs.total / 2
    tmid = ct.s0 + ct.total / 2
    span = cs.total + ct.total
    ok = []
    for u in np.arange(-span, span + 1e-9, step):
        # u = target coordinate of the item connector's origin
        if male_is_s:
            msec = _intervals(m, sigma, u)
            fs = fsec
        else:
            msec = _intervals(m, 1.0, 0.0)
            fs = _intervals(f, sigma, u)
        eng, blocked = 0.0, False
        for a, b, msh, mr in msec:
            for c, e, fsh, fr in fs:
                ov = min(b, e) - max(a, c)
                if ov <= 0.05:
                    continue
                how, _ = fit(msh, mr, fsh, fr)
                if how == "snug":
                    eng += ov
                elif how == "block":
                    blocked = True
        if eng >= need - 1e-6 and not blocked:
            ok.append(u + sigma * smid - tmid)
    if not ok:
        return None
    return (min(ok), max(ok))


def _snap_end(free, e, inward):
    """A contact found by bisection sits within the collision tolerance of the true face: move it to the
    nearest half-LDU on the free side if that is free (the faces then touch exactly)."""
    c = np.ceil(e * 2) / 2 if inward > 0 else np.floor(e * 2) / 2
    if abs(c - e) <= 0.3 and free(c) is not None:
        return float(c)
    return float(e)


def _perp(v):
    a = np.array([1.0, 0, 0]) if abs(v[0]) < 0.9 else np.array([0, 0, 1.0])
    p = a - v * (a @ v)
    return p / np.linalg.norm(p)


def _line_axis_dist(P, D, k):
    """Distance between lines (P_i, D_i) and the axis line through the origin along k."""
    n = np.cross(D, k)
    nn = np.linalg.norm(n, axis=1)
    out = np.abs(np.einsum("ij,ij->i", P, n)) / np.where(nn > 1e-9, nn, 1)
    par = nn <= 1e-9
    if par.any():
        q = P[par] - np.outer(P[par] @ k, k)
        out[par] = np.linalg.norm(q, axis=1)
    return out


def _uids(conns):
    ids, protos, uid = {}, [], np.zeros(len(conns), int)
    for i, c in enumerate(conns):
        j = ids.get(id(c))
        if j is None:
            j = ids[id(c)] = len(protos)
            protos.append(c)
        uid[i] = j
    return uid, protos


class _CompatCache:
    def __init__(self, holes=False):
        self.d = {}
        self.holes = holes

    def __call__(self, a, b):
        key = (id(a), id(b))
        v = self.d.get(key)
        if v is None:
            v = compatible(a, b)
            if not v and self.holes:
                from .connect import hole_like
                v = hole_like(a, b)
            self.d[key] = v
        return v


class _Evaluator:
    """All joints a pose of the item makes with the assembly."""

    def __init__(self, S, T, cc):
        from .connect import _samples
        self.S, self.T, self.cc = S, T, cc
        P, owner = _samples(T)
        self.tree = cKDTree(P) if len(P) else None
        self.towner = owner
        # item sample points in item space
        sp, so = _samples(S)
        self.sp, self.so = sp, so
        self.n = len(T.conns)
        self.base = WorldConns(np.concatenate([T.inst, S.inst + 10 ** 7]), np.concatenate([T.idx, S.idx]),
                               np.concatenate([T.O, S.O]), np.concatenate([T.A, S.A]), np.concatenate([T.X, S.X]),
                               T.conns + S.conns, np.concatenate([T.rscale, S.rscale]))

    def __call__(self, M, via):
        S, T, n = self.S, self.T, self.n
        if self.tree is None:
            return None
        R, t = M[:3, :3], M[:3, 3]
        W = self.base
        W.O[n:] = S.O @ R.T + t
        W.A[n:] = S.A @ R.T
        W.X[n:] = S.X @ R.T
        P = self.sp @ R.T + t
        hits = self.tree.query_ball_point(P, 1.2 + LAT_TOL)
        pairs = set()
        for k, lst in zip(self.so, hits):
            for j in lst:
                pairs.add((int(k), int(self.towner[j])))
        joints, eng, regions, jobjs = [], 0.0, [], []
        for k, j in pairs:
            if not self.cc(S.conns[k], T.conns[j]):
                continue
            jt = test_pair(W, n + k, j, align=self.cc.holes, strict=True)
            if jt is not None and SPIN_TOL < jt.spin < 45.0 - SPIN_TOL:
                return None                       # an axle turned against the cross of a hole it is in: no pose
            if jt is not None:
                joints.append((int(S.inst[k]), int(T.inst[j]), jt.kind, round(jt.engage, 1),
                               int(S.idx[k]), int(T.idx[j])))
                # nothing is inserted between two lined-up holes (holes=True): no overlap is excused there, as
                # the verdict will not excuse it either; nor a collar pushed into a hole
                if jt.clash_depth <= 0.5 and jt.kind != "align":
                    regions.append((int(S.inst[k]), int(T.inst[j]), jt.region()))
                jobjs.append(jt)
                eng += jt.engage
        if not joints:
            return None
        joints.sort(key=lambda x: (x[0], x[4]))
        st = Seat(M.copy(), joints, eng, [], via)
        st.jobjs = jobjs
        st.regions = regions
        return st


SKIP_FILLED = True
SLIDE_PARALLEL = True
TIGHT_AS_THE_VERDICT = False    # every search judges as check() does (< 0.9 LDU into a neighbour: tight) - off:
                                # Session.seats asks that only when no seat is clear (Planner._tight)
CLASH_FREE = 0.05           # LDU of a section in a bore too narrow for it that a free pose of a sliding seat may have


def _filled(W, partners: bool = False):
    """Connectors of W already taken by a joint with another connector of W (little or no free length left);
    partners=True also gives, for each, the connector index that fills it."""
    from .connect import STRICT, candidate_pairs
    eng = np.zeros(len(W.conns))
    by = {}
    for i, j in candidate_pairs(W):
        jt = test_pair(W, int(i), int(j), tol=STRICT)
        if jt is not None:
            eng[i] += jt.engage
            eng[j] += jt.engage
            by.setdefault(int(i), int(j))
            by.setdefault(int(j), int(i))
    tot = np.array([c.total for c in W.conns], float)
    full = (eng > 0) & (tot - eng < np.minimum(4.0, 0.5 * tot))
    return (full, by) if partners else full


def near_distance(W, near) -> np.ndarray:
    """Distance from a point to each connector of W, measured to the connector's whole length (a point half way
    along an axle is near that axle, not only its end)."""
    p = np.asarray(near, float)
    s0 = np.array([c.s0 for c in W.conns], float)
    ln = np.array([c.total for c in W.conns], float)
    a = W.O + W.A * s0[:, None]
    t = np.clip(np.einsum("ij,ij->i", p - a, W.A), 0.0, np.maximum(ln, 0.0))
    return np.linalg.norm(a + W.A * t[:, None] - p, axis=1)


def _rotation_onto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest rotation taking unit vector a onto unit vector b."""
    v = np.cross(a, b); c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        return rot(_perp(a), np.pi)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1 / (1 + c))


def _item_radius(S: WorldConns) -> float:
    if not len(S.O):
        return 0.0
    c = S.O.mean(0)
    ext = [np.linalg.norm(S.O[k] - c) + S.conns[k].total for k in range(len(S.O))]
    return float(max(ext)) * 2
