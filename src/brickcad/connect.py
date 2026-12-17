"""Which connectors of placed parts are actually joined.

A joint between a male and a female cylindrical connector needs coaxial axes and axial overlap of
sections that fit snugly (same radius, compatible cross-section). We also note sections that cannot
pass each other (a too-wide male inside a narrow female: a clash) and whether the joint locks rotation
(axle in axle hole, square in square).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .snap import Conn, Connectors

LAT_TOL = 0.6          # LDU, distance between axes
COS_TOL = np.cos(np.radians(3.0))
SNUG = 0.3             # LDU radius difference that still counts as a snug fit
MIN_ENGAGE = 1.0       # LDU of snug overlap for a joint
SPIN_TOL = 4.0         # degrees an axle may sit turned in a cross hole (official models: 99.5% within 2)
FLUSH = 0.35           # LDU: how far a non-sliding connector may sit from flush
SLIDE_ENGAGE = 4.0     # LDU a sliding joint (pin, axle) must be in to hold
TUBE_R = 8.0           # LDU: the tube under a 1 x 1 round part, as a 2 x 2 brick's - it fits among four studs
FOUR_GAP = 10.0 * 2 ** 0.5   # LDU from the middle of four studs (a 2 x 2's) to each of them


def _shape(sh: str) -> str:
    return "L" if sh in ("L_", "_L") else sh


def fit(ms: str, mr: float, fs: str, fr: float) -> tuple[str, bool]:
    """How a male section sits in a female section: ('snug'|'loose'|'block', locks_rotation)."""
    ms, fs = _shape(ms), _shape(fs)
    if fs == "L":
        fs = "R"
    if fs == "A":
        if ms == "A":
            clear = fr
        elif ms == "S":
            return "block", False
        else:
            clear = fr * 2 / 3
    elif fs == "S":
        clear = fr
    else:  # R
        if ms == "S":
            # a square peg needs its corners to clear the round hole
            mr = mr * 1.41421356
        clear = fr
    if mr > clear + SNUG:
        return "block", False
    if ms == "L":
        return "loose", False      # a lock ridge only ever sits in a wider counterbore or outside
    if abs(mr - clear) <= SNUG:
        lock = (ms == "A" and fs == "A") or (ms == "S" and fs == "S")
        return "snug", lock
    return "loose", False


def _intervals(c: Conn, sign: float, offset: float):
    """Sections of c in another connector's axial frame: s_other = offset + sign * s_c."""
    s = c.s0
    out = []
    for sh, r, ln in c.secs:
        a, b = offset + sign * s, offset + sign * (s + ln)
        out.append((min(a, b), max(a, b), sh, r))
        s += ln
    return out


def _through_web(mi, fsec, eng: float) -> bool:
    """The hole grips over a short web only (its sections that fit any of the male's snugly add up to less than
    a sliding joint normally needs), the male fills all of that web and runs at least 1 LDU beyond it both ways."""
    web = [(c, e) for c, e, fsh, fr in fsec if any(fit(msh, mr, fsh, fr)[0] == "snug" for _, _, msh, mr in mi)]
    if not web:
        return False
    cap = sum(e - c for c, e in web)
    if cap >= SLIDE_ENGAGE or eng < 0.95 * cap:
        return False
    lo, hi = min(c for c, _ in web), max(e for _, e in web)
    ma, mb = mi[0][0], mi[-1][1]
    if min(ma, mb) > lo - 1.0 or max(ma, mb) < hi + 1.0:
        return False
    # nothing of the male may be blocked on its way through
    return not any(min(b, e) - max(a, c) > 0.05 and fit(msh, mr, fsh, fr)[0] == "block"
                   for a, b, msh, mr in mi for c, e, fsh, fr in fsec)


def _at_shoulder(mi, fsec) -> bool:
    """A fixed-depth male (sections mi in the hole's frame) is in as far as it goes: a section too wide for the
    hole's mouth lies outside with its face on the mouth, and everything beyond it is inside the hole."""
    fa, fb = fsec[0][0], fsec[-1][1]
    for k, (a, b, sh, r) in enumerate(mi):
        rest = mi[:k] + mi[k + 1:]
        if not rest:
            continue
        if abs(b - fa) <= FLUSH and fit(sh, r, fsec[0][2], fsec[0][3])[0] == "block":
            if all(a2 >= fa - FLUSH and b2 <= fb + FLUSH for a2, b2, _, _ in rest if a2 >= b - FLUSH) and \
                    any(a2 >= b - FLUSH for a2, _, _, _ in rest):
                return True
        if abs(a - fb) <= FLUSH and fit(sh, r, fsec[-1][2], fsec[-1][3])[0] == "block":
            if all(a2 >= fa - FLUSH and b2 <= fb + FLUSH for a2, b2, _, _ in rest if b2 <= a + FLUSH) and \
                    any(b2 <= a + FLUSH for _, b2, _, _ in rest):
                return True
    return False


DEEP_CLASH = 8.5     # a stop/collar this far inside a hole is driven in, not sitting in a counterbore


@dataclass
class Joint:
    a: int                  # instance index (male side for cyl joints)
    b: int
    ca: int                 # connector index within the part
    cb: int
    kind: str               # stud, axle, pin, bar, clip, hinge, ball, fixed, align, contact
    engage: float = 0.0     # snug overlap length (LDU)
    lock: bool = False      # rotation about the axis is locked
    slide: bool = False
    clash: float = 0.0      # length of sections that cannot pass each other
    axis: np.ndarray | None = None
    point: np.ndarray | None = None
    lo: float = 0.0         # engaged span along `axis` from `point`
    hi: float = 0.0
    r: float = 0.0          # radius of the joint's region
    err: float = 0.0        # misalignment (LDU): lateral axis offset, or ball centre distance
    clash_depth: float = 0.0  # how far a blocked section reaches into the hole from its nearer end
    spin: float = 0.0       # degrees an axle's cross is turned from the cross-shaped hole it locks in (mod 90)

    @property
    def excuses(self) -> bool:
        """Overlap inside this joint's region is the joint itself (not for a collar driven deep into a hole)."""
        return self.exact and self.clash_depth <= DEEP_CLASH

    @property
    def exact(self) -> bool:
        # press fits of brick-scale connectors (studs, pins, axles) are precise; small ones (minifig
        # joints, bars, clips) and balls have play, and hand-made models place them less exactly
        if self.kind == "ball":
            return self.err <= max(LAT_TOL, 0.15 * self.r)
        return self.err <= (LAT_TOL if self.r >= 5.9 else 2 * LAT_TOL)

    def region(self):
        from .collide import Region
        if self.kind == "ball" or self.axis is None:
            return Region("sph", self.point, None, 0, 0, max(self.r, 6.0) + 2.0)
        return Region("cyl", self.point, self.axis, self.lo - 2.0, self.hi + 2.0, max(self.r + 2.0, 10.0))

    def dof(self) -> str:
        if self.kind == "ball":
            return "ball"
        if self.kind in ("fixed", "stud", "contact", "glass", "tyre"):
            return "fixed"
        if self.lock:
            return "slide" if self.slide else "fixed"
        return "revolute"


@dataclass
class WorldConns:
    inst: np.ndarray        # (K,) instance index
    idx: np.ndarray         # (K,) connector index within its part
    O: np.ndarray           # (K,3) origin
    A: np.ndarray           # (K,3) axis direction
    X: np.ndarray           # (K,3) local x direction
    conns: list             # (K,) Conn prototypes (part-local)
    rscale: np.ndarray      # (K,) radial scale (mirror/scale aware), almost always 1


def world_connectors(instances, cdb: Connectors, scope=None, skip=None, keys=None, memo=None, room=0) -> WorldConns:
    """Every connector of the model in world space. keys (each instance's Scope.key) with memo (a dict kept
    between calls): each part's connectors kept as they were worked out for its part and very matrix.
    Those not kept are worked out a kind of part at a time, all its instances at once - the same numbers (a scene
    of 375,000 parts one at a time: 8 s; round 36). room: the parts of the model being worked on (Analyzer.room) -
    what is kept is let go past three times that, or 200,000."""
    # (a campus of 375,000 parts was past 200,000: all that was kept was let go before every check, and each check
    # after an edit worked out all its connectors again; round 36)
    if memo is not None and len(memo) > max(200000, 3 * room):
        memo.clear()
    res: list = [None] * len(instances)            # each instance's (lst, o_, a_, x_, r_), or None: skipped / none
    todo: dict = {}
    for k, ins in enumerate(instances):
        if skip is not None and skip(ins):
            continue
        if memo is not None and keys is not None:
            mk = (keys[k], ins.m.tobytes())
            got = memo.get(mk)
            if got is not None:
                if got[0]:
                    res[k] = got
                continue
        todo.setdefault(ins.part, []).append(k)
    for part, ks in todo.items():
        lst = cdb.of(part, scope)
        if not lst:
            if memo is not None and keys is not None:
                for k in ks:
                    memo[(keys[k], instances[k].m.tobytes())] = ([], None, None, None, None)
            continue
        o = np.array([c.origin for c in lst]); a = np.array([c.axis for c in lst])
        x = np.array([c.m[:3, 0] for c in lst])
        M = np.stack([instances[k].m for k in ks]).astype(float)
        R = M[:, :3, :3]
        RT = np.transpose(R, (0, 2, 1))
        wa = np.matmul(a[None], RT)
        n = np.linalg.norm(wa, axis=2, keepdims=True)
        wx = np.matmul(x[None], RT)
        nx = np.linalg.norm(wx, axis=2, keepdims=True)
        wo = np.matmul(o[None], RT) + M[:, None, :3, 3]
        wa, wx = wa / n, wx / nx
        rr = np.cbrt(np.abs(np.linalg.det(R)))
        for i, k in enumerate(ks):
            got = (lst, wo[i], wa[i], wx[i], float(rr[i]))
            res[k] = got
            if memo is not None and keys is not None:
                memo[(keys[k], instances[k].m.tobytes())] = got
    inst, idx, O, A, X, protos, rs = [], [], [], [], [], [], []
    for k, got in enumerate(res):
        if got is None:
            continue
        lst, o_, a_, x_, r_ = got
        inst.append(np.full(len(lst), k)); idx.append(np.arange(len(lst)))
        O.append(o_); A.append(a_); X.append(x_)
        protos += lst
        rs.append(np.full(len(lst), r_))
    if not inst:
        z = np.zeros((0, 3))
        return WorldConns(np.zeros(0, int), np.zeros(0, int), z, z, z, [], np.zeros(0))
    return WorldConns(np.concatenate(inst), np.concatenate(idx), np.concatenate(O), np.concatenate(A),
                      np.concatenate(X), protos, np.concatenate(rs))


def _samples(w: WorldConns, step: float = 2.0, tubes: list | None = None):
    """Points along each connector, `step` apart (its origin alone for one of no length), and the connector
    each is of. Worked out for all connectors at once, the very numbers np.linspace gave one by one (a
    9,000-part model: 0.8 s that way, 40 ms so - round 31). tubes: a list the connectors that end in a tube
    (_tube_ends) are put in."""
    K = len(w.conns)
    if not K:
        return np.zeros((0, 3)), np.zeros(0, int)
    # (each connector's length, start and tube end read once for each kind of connector met: the list is long -
    # 5.9 million in a scene of 375,000 parts - and its kinds few)
    ids = np.fromiter(map(id, w.conns), np.int64, K)
    _, at, code = np.unique(ids, return_index=True, return_inverse=True)
    kinds = [w.conns[i] for i in at.tolist()]
    Lk = np.array([c.total for c in kinds], float)
    s0k = np.array([c.s0 for c in kinds], float)
    L, s0 = Lk[code], s0k[code]
    if tubes is not None:
        tk = np.array([bool(c.male and _tube_ends(c) is not None) for c in kinds])
        tubes += np.nonzero(tk[code])[0].tolist()
    pos = L > 0
    n = np.ones(K, dtype=np.int64)
    n[pos] = np.maximum(2, np.ceil(L[pos] / step).astype(np.int64) + 1)
    owner = np.repeat(np.arange(K), n)
    first = np.cumsum(n) - n                                  # (where each connector's points start)
    i = np.arange(len(owner)) - first[owner]                  # (the point's place along its connector)
    # np.linspace(0, L, n): arange(n) * (L / (n - 1)), its last point L itself
    stp = np.zeros(K)
    stp[pos] = L[pos] / (n[pos] - 1)
    y = i.astype(float) * stp[owner]
    last = (i == n[owner] - 1) & pos[owner]
    y[last] = L[owner[last]]
    ts = s0[owner] + y
    P = w.O[owner] + ts[:, None] * w.A[owner]
    zero = ~pos[owner]
    P[zero] = w.O[owner[zero]]
    return P, owner


SLABS_FROM = 1_000_000      # points along connectors: past this many, their close pairs are found a slab at a time


class _TreeWhenAsked:
    """The tree of the points, built the first time it is asked of (a tube among four studs asks it)."""

    def __init__(self, P):
        self.P, self._tree = P, None

    def query_ball_point(self, *a, **k):
        if self._tree is None:
            self._tree = cKDTree(self.P, balanced_tree=False, compact_nodes=False)
        return self._tree.query_ball_point(*a, **k)


def _close_pairs(P: np.ndarray, radius: float, threads: int | None = None) -> np.ndarray:
    """The pairs of points within `radius` of each other, as cKDTree(P).query_pairs finds them - past SLABS_FROM
    points in slabs across x, each on a thread of its own (scipy lets go of the interpreter while it looks): the
    other point of a pair one of whose points lies in a slab is within `radius` past the slab's ends, so every pair
    is found in a slab - some in two, made one by the caller. A campus of 375,000 parts, 10 million points: a pair
    search of 8 s became 2; round 36."""
    import os
    k = threads if threads is not None else min(8, os.cpu_count() or 1)
    if len(P) < SLABS_FROM or k < 2:
        return cKDTree(P, balanced_tree=False, compact_nodes=False).query_pairs(radius, output_type="ndarray")
    from concurrent.futures import ThreadPoolExecutor
    x = P[:, 0]
    cut = np.quantile(x, np.linspace(0.0, 1.0, k + 1))
    cut[0], cut[-1] = -np.inf, np.inf

    def slab(i):
        lo, hi = cut[i], cut[i + 1]
        mine = (x >= lo) & (x < hi)
        near = np.nonzero((x >= lo - radius - 1e-6) & (x < hi + radius + 1e-6))[0]
        pp = cKDTree(P[near], balanced_tree=False, compact_nodes=False).query_pairs(radius, output_type="ndarray")
        pp = near[pp]                              # (in order still: `near` goes up)
        return pp[mine[pp[:, 0]] | mine[pp[:, 1]]]
    with ThreadPoolExecutor(max_workers=k) as ex:
        got = list(ex.map(slab, range(k)))
    return np.concatenate(got) if got else np.zeros((0, 2), np.int64)


def candidate_pairs(w: WorldConns, radius: float = 1.2 + LAT_TOL, keep: dict | None = None) -> np.ndarray:
    """The pairs of connectors of two parts that come within `radius` of each other somewhere along them. keep (a
    dict): the tree of their points, the connector each point is of and those ending in a tube are put in it
    (keep["tree"], keep["owner"], keep["tubes"])."""
    tubes = [] if keep is not None else None
    P, owner = _samples(w, tubes=tubes)
    if keep is not None:
        keep["tubes"], keep["owner"] = tubes, owner
    if len(P) < 2:
        return np.zeros((0, 2), int)
    if len(P) >= SLABS_FROM:
        pairs = _close_pairs(P, radius)
        if keep is not None:
            keep["tree"] = _TreeWhenAsked(P)
    else:
        # (a tree split at the middle of each box, not at the median: the pairs within the radius are the same
        # set - put in order below - and it is built in three quarters of the time; round 34)
        tree = cKDTree(P, balanced_tree=False, compact_nodes=False)
        if keep is not None:
            keep["tree"] = tree
        pairs = tree.query_pairs(radius, output_type="ndarray")
    cp = owner[pairs]
    cp = cp[w.inst[cp[:, 0]] != w.inst[cp[:, 1]]]
    cp.sort(axis=1)
    # the distinct pairs, in order: as np.unique(cp, axis=0) gives them, each pair one number (i * K + j)
    K = np.int64(max(len(w.conns), 1))
    code = np.unique(cp[:, 0].astype(np.int64) * K + cp[:, 1])
    return np.stack([code // K, code % K], axis=1)


# Reading a file: lateral LDU, axis cosine, ball offset / radius. 2.3 LDU sideways: official files have parts
# drawn one step of a 2 LDU grid off what they sit on - a gear on its axle, a window's pane in its frame, a
# monorail track on its plates (191 such joints in 162 files, 165 of them 2.0 off; 42082's motor reached nothing
# through a 24-tooth gear drawn so: no joint, the gear turned free on its axle). Found, such a joint is
# approximate - check() lists the pair as misaligned with how far off, and does not count it as holding
# (analysis.APPROX_HOLDS) - and the mechanism reads the model as it was meant.
LOOSE = (2.3, np.cos(np.radians(6.0)), 0.45)
STRICT = (LAT_TOL, COS_TOL, 0.08)


def test_pair(w: WorldConns, i: int, j: int, align: bool = False, tol=STRICT, strict: bool = False) -> Joint | None:
    """The joint connectors i and j make, or None. strict (new placements): also refuse a stud whose base would
    be buried inside a deep socket; existing files are read without it (cap data is not always consistent)."""
    ci, cj = w.conns[i], w.conns[j]
    ki, kj = ci.kind, cj.kind
    if ki == "gen" or kj == "gen":
        return _test_gen(w, i, j, tol)
    if ci.group != cj.group:
        return None
    dot = float(w.A[i] @ w.A[j])
    clip_play = (ki == "clp" or kj == "clp") and tol[0] > LAT_TOL     # clips flex: hand-made models place them loosely
    if abs(dot) < (min(tol[1], np.cos(np.radians(15))) if clip_play else tol[1]):
        return None
    d = w.O[j] - w.O[i]
    lat = d - w.A[i] * (d @ w.A[i])
    err = float(np.linalg.norm(lat))
    if err > (max(tol[0], 2.5) if clip_play else tol[0]):
        return None
    err = max(err, 10.0 * float(np.sqrt(max(0.0, 1 - dot * dot))))   # a tilt counts as offset at 10 LDU
    sign = 1.0 if dot > 0 else -1.0
    if ki == "fgr" or kj == "fgr":
        if ki != kj or abs(ci.radius - cj.radius) > SNUG:
            return None
        # (the other hinge's fingers start s0 along ITS axis: with the two axes opposed that is -s0 along this one.
        # Taken as +s0 it put a hinge mated the other way round a whole hinge's length off, and the seat search
        # never offered a click hinge upright and in line with its other half)
        oi, oj = ci.s0, sign * cj.s0 + float(d @ w.A[i])
        a0, a1 = oi, oi + ci.total
        b0, b1 = sorted((oj, oj + sign * cj.total))
        ov = min(a1, b1) - max(a0, b0)
        if ov < 0.5 * min(ci.total, cj.total):
            return None
        return Joint(int(w.inst[i]), int(w.inst[j]), int(w.idx[i]), int(w.idx[j]), "hinge", ov,
                     axis=w.A[i].copy(), point=w.O[i].copy(), lo=max(a0, b0), hi=min(a1, b1), r=ci.radius + 2,
                     err=err)
    if ki == "clp" or kj == "clp":
        if ki == kj:
            return None
        clp, bar, ic, ib = (ci, cj, i, j) if ki == "clp" else (cj, ci, j, i)
        if bar.kind != "cyl" or not bar.male:
            return None
        dd = w.O[ib] - w.O[ic]
        sg = 1.0 if float(w.A[ic] @ w.A[ib]) > 0 else -1.0
        c0, c1 = clp.s0, clp.s0 + clp.length
        eng = 0.0
        for a, b, sh, r in _intervals(bar, sg, float(dd @ w.A[ic])):
            if _shape(sh) in ("R", "A") and abs(r - clp.radius) <= SNUG:
                eng += max(0.0, min(b, c1) - max(a, c0))
        if eng <= 0.5:
            return None
        return Joint(int(w.inst[ib]), int(w.inst[ic]), int(w.idx[ib]), int(w.idx[ic]), "clip", eng,
                     slide=clp.slide or bar.slide, axis=w.A[ic].copy(), point=w.O[ic].copy(),
                     lo=c0, hi=c1, r=clp.radius + 2, err=err)
    if ci.male == cj.male:
        if align and not ci.male:
            return _test_align(w, i, j, sign, d)
        return None
    m, f, im, jf = (ci, cj, i, j) if ci.male else (cj, ci, j, i)
    dd = w.O[im] - w.O[jf]
    eng = clash = cdepth = 0.0
    lock = False
    eng_sh = set()
    fsec = _intervals(f, 1.0, 0.0)
    lo, hi, rmax = np.inf, -np.inf, 0.0
    for a, b, msh, mr in _intervals(m, sign, float(dd @ w.A[jf])):
        mr *= w.rscale[im]
        blocks, fits_here = [], False
        for c, e, fsh, fr in fsec:
            ov = min(b, e) - max(a, c)
            if ov <= 0.05:
                continue
            how, lk = fit(msh, mr, fsh, fr * w.rscale[jf])
            lo, hi, rmax = min(lo, max(a, c)), max(hi, min(b, e)), max(rmax, mr, fr)
            if how == "snug":
                eng += ov; lock |= lk
                if ov >= 1.0:
                    eng_sh.add(_shape(msh))
            elif how == "block":
                clash += ov
                blocks.append((c, e))
            fits_here |= how != "block"
        for c, e in blocks:
            if fits_here:
                # this section does fit the hole, and has run past a shoulder inside it into a narrower bore (an
                # axle's end in the bar bore above a cone's axle hole; a collar a little past its counterbore):
                # the depth is how far the shaft must be slid back to be clear - not how far the shoulder lies
                # from the hole's mouth (a cone on an axle's end, 0.9 LDU too far on, was "a stop 12.9 LDU inside
                # the hole")
                cdepth = max(cdepth, min(b - c, e - a))
            else:
                o0, o1 = max(a, c), min(b, e)
                cdepth = max(cdepth, min(o1 - fsec[0][0], fsec[-1][1] - o0))
    if eng < MIN_ENGAGE:
        return None
    if (m.slide or f.slide) and eng < min(SLIDE_ENGAGE, 0.9 * m.total, 0.9 * f.total):
        # a pin or axle that only just touches a hole holds nothing ... but a stud pushed into a pin hole up to
        # its plate does: the counterbore leaves 2 of its 4 LDU gripped, and it can go no further (round plates
        # as lamps in beam holes: 42031's 30057 in a 32013)
        mi_ = _intervals(m, sign, float(dd @ w.A[jf]))
        # ... and so does a thin rod threaded through a hole whose gripping web is short (a flower's centre on
        # a stem's 1.5 mm rod: the web is 2 LDU, all of it gripped, the rod running on past it both ways)
        if not _at_shoulder(mi_, fsec) and not _through_web(mi_, fsec, eng):
            return None
    if not (m.slide or f.slide):
        mi = _intervals(m, sign, float(dd @ w.A[jf]))
        ma, mb = mi[0][0], mi[-1][1]
        fa, fb = fsec[0][0], fsec[-1][1]
        if any(_shape(sh) == "L" for sh, _, _ in m.secs):
            # a pin with a snap ridge (wheel pins, clips): it must be mostly in
            if eng < 0.5 * min(mb - ma, fb - fa):
                return None
        elif min(abs(ma - fa), abs(mb - fb)) > FLUSH:
            # fixed-depth connectors (studs and the like) only seat with one end flush
            return None
        elif strict and m.capA != m.capB and f.capA != f.capB:
            # ... but never with the stud's base buried inside the socket (a 1x1 brick sunk onto a stud with its
            # deep socket's closed end flush): the caps say which ends are base and mouth, whatever the axis
            # convention. A long peg in a short socket (minifig arm on a shoulder) may stand off the mouth.
            base = (ma if sign > 0 else mb) if m.capA else (mb if sign > 0 else ma)
            tip = mb if base == ma else ma
            depth = (lambda x: x - fa) if f.capB else (lambda x: fb - x)
            # only when the caps describe a stud going in tip first (some minifig data has them the other way
            # round: tip towards the mouth, base inside; leave those alone)
            if depth(tip) > depth(base) and depth(base) > FLUSH:
                return None
    kind = _kind(m, f, lock, eng_sh)
    return Joint(int(w.inst[im]), int(w.inst[jf]), int(w.idx[im]), int(w.idx[jf]), kind, eng, lock,
                 m.slide or f.slide, clash, w.A[jf].copy(), w.O[jf].copy(), lo, hi, rmax, err, float(cdepth),
                 _spin(w, im, jf) if lock else 0.0)


def _spin(w, im: int, jf: int) -> float:
    """How far (degrees, 0..45) the male's cross is turned from the female's about their shared axis, mod 90.
    The connector data's x directions follow the crosses: 99.3% of 8637 locked joints in 30 official Technic
    models sit within 1 degree."""
    ax = w.A[jf] / max(np.linalg.norm(w.A[jf]), 1e-9)
    u = w.X[im] - ax * (w.X[im] @ ax)
    v = w.X[jf] - ax * (w.X[jf] @ ax)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-6 or nv < 1e-6:
        return 0.0
    a = float(np.degrees(np.arctan2(np.cross(u, v) @ ax, (u @ v) / 1.0)) % 90.0)
    return min(a, 90.0 - a)


def _kind(m: Conn, f: Conn, lock: bool, engaged=None) -> str:
    """engaged: the shapes of the male's sections that grip (an axle pin is one connector, pin + axle: which
    end is in the hole is what the joint should say - "axle" was reported whichever it was)."""
    shapes = {_shape(s) for s, _, _ in m.secs}
    if lock:
        return "axle"
    r = max(r for _, r, _ in m.secs)
    if not m.slide and not f.slide and shapes <= {"R"} and r <= 6.5 and m.total <= 6:
        return "stud"
    if engaged and "A" not in engaged and "A" in shapes:
        rr = max((r_ for s_, r_, _ in m.secs if _shape(s_) == "R"), default=r)
        return "bar" if rr <= 4.5 else "pin"      # the round end of an axle pin holds
    if "A" in shapes:
        return "axle"       # an axle turning in a round hole
    if r <= 4.5:
        return "bar"
    return "pin"


def _test_gen(w, i, j, tol=STRICT):
    ci, cj = w.conns[i], w.conns[j]
    if ci.kind != cj.kind or ci.male == cj.male or ci.group != cj.group:
        return None
    size = max(list(ci.bounding[1:]) + [4.0])
    err = float(np.linalg.norm(w.O[i] - w.O[j]))
    if err > max(LAT_TOL, tol[2] * size):
        return None
    if ci.match in ("shape", "size") and ci.bounding[:1] != cj.bounding[:1]:
        return None
    if ci.match == "size" and not np.allclose(ci.bounding[1:], cj.bounding[1:], atol=0.1):
        return None
    m, f, im, jf = (ci, cj, i, j) if ci.male else (cj, ci, j, i)
    free = ci.placement == "free" or cj.placement == "free"
    rad = max([x for x in (m.bounding[1:] + f.bounding[1:])] or [4.0])
    return Joint(int(w.inst[im]), int(w.inst[jf]), int(w.idx[im]), int(w.idx[jf]),
                 "ball" if free else "fixed", 1.0, not free, False, 0.0, w.A[jf].copy(), w.O[jf].copy(),
                 -rad, rad, rad, err)


def _test_align(w, i, j, sign, d):
    """Two female holes on one axis that meet or overlap: they could take a pin or axle through both."""
    ci, cj = w.conns[i], w.conns[j]
    if not hole_like(ci, cj):
        return None
    a = _intervals(ci, 1.0, 0.0)
    b = _intervals(cj, sign, float(d @ w.A[i]))
    lo_a, hi_a = a[0][0], a[-1][1]
    lo_b, hi_b = min(x[0] for x in b), max(x[1] for x in b)
    gap = max(lo_a, lo_b) - min(hi_a, hi_b)
    if gap > 0.5:
        return None
    return Joint(int(w.inst[i]), int(w.inst[j]), int(w.idx[i]), int(w.idx[j]), "align", 0.0,
                 slide=True, axis=w.A[i].copy(), point=w.O[i].copy(), lo=min(lo_a, lo_b), hi=max(hi_a, hi_b),
                 r=8.0)


def hole_like(ci, cj) -> bool:
    """Two female cylinders a common pin or axle could pass through (same round/axle radius somewhere)."""
    if ci.kind != "cyl" or cj.kind != "cyl" or ci.male or cj.male:
        return False
    if not (ci.slide or cj.slide):
        return False                       # stud holes do not line up into a through-hole
    ri = {(_shape(s), round(r, 1)) for s, r, _ in ci.secs if _shape(s) in ("R", "A")}
    rj = {(_shape(s), round(r, 1)) for s, r, _ in cj.secs if _shape(s) in ("R", "A")}
    rads_i = {r for _, r in ri}
    rads_j = {r for _, r in rj}
    return bool(rads_i & rads_j)


def _tube_ends(c: Conn) -> tuple | None:
    """A male cylinder whose first or last section is a tube of radius 8 - a 1 x 1 round plate's, brick's or
    cone's underside (6141, 3062b, 4589, 59900): ((its free end, its other end) along the axis from the
    origin, ...) for each such end, or None. Kept on the connector."""
    got = c.__dict__.get("_tube", False)
    if got is not False:
        return got
    out = None
    if c.kind == "cyl" and c.male and c.secs:
        t, spans = c.s0, []
        for sh, r, ln in c.secs:
            spans.append((_shape(sh), float(r), t, t + float(ln)))
            t += float(ln)
        opts = []
        for k_, (sh, r, a, b) in enumerate(spans):
            if sh == "R" and abs(r - TUBE_R) <= SNUG and b - a >= 3.5:
                if k_ == len(spans) - 1:
                    opts.append((b, a))
                if k_ == 0:
                    opts.append((a, b))
        out = tuple(opts) or None
    c.__dict__["_tube"] = out
    return out


def _stud_len(c: Conn) -> float:
    """A stud's length (a male cylinder of radius 6 from its base), 0 for any other connector. Kept on it."""
    got = c.__dict__.get("_stud", None)
    if got is None:
        got = 0.0
        if c.kind == "cyl" and c.male and c.secs and _shape(c.secs[0][0]) == "R" and abs(c.secs[0][1] - 6.0) <= SNUG \
                and 3.5 <= float(c.secs[0][2]) <= 5.0:
            got = float(c.secs[0][2])
        c.__dict__["_stud"] = got
    return got


def _tube_joints(w: WorldConns, keep: dict, joints: list, mask=None) -> list:
    """A 1 x 1 round part sunk among four studs - its underside's tube in the gap in the middle of a 2 x 2 of
    them, gripping them as a 2 x 2 brick's tube does: the official way to put a dish 4740 on a round brick
    3941 (5571, 6355, 7347, 7410; 45 such in the official models). No connector of the two meets the other's, so it was joined to nothing (round 34). A
    stud joint for each stud it grips - three or four, or two across from each other - its own end not on a stud.
    joints: those found between connectors (a part on a stud is not looked at again); mask: the parts a check
    of an edit is about (only tubes within reach of them are looked at)."""
    tree, owner, tubes = keep.get("tree"), keep.get("owner"), keep.get("tubes")
    if tree is None or not tubes:
        return []
    tubes = np.asarray(tubes, dtype=np.int64)
    # (a round plate on a stud - nearly all of them: 1,139 in a 13,907-part city centre, none among four studs -
    # is held by that stud, a joint found already)
    tin = set(w.inst[tubes].tolist())
    seated = {j.b for j in joints if j.kind == "stud" and j.b in tin}
    if seated:
        tubes = tubes[~np.isin(w.inst[tubes], np.fromiter(seated, dtype=np.int64))]
    if mask is not None and len(tubes):
        near = mask[w.inst]
        if not near.any():
            return []
        lo, hi = w.O[near].min(0) - (FOUR_GAP + 12.0), w.O[near].max(0) + (FOUR_GAP + 12.0)
        tubes = tubes[((w.O[tubes] >= lo) & (w.O[tubes] <= hi)).all(1)]
    if not len(tubes):
        return []
    rows = []                                      # (tube connector, its free end, into its part, its length)
    for K in tubes.tolist():
        for tip_t, oth_t in _tube_ends(w.conns[K]):
            rows.append((K, w.O[K] + w.A[K] * tip_t, w.A[K] * (1.0 if oth_t > tip_t else -1.0), abs(oth_t - tip_t)))
    tips = np.array([r_[1] for r_ in rows])
    near = tree.query_ball_point(tips, FOUR_GAP + 1.5)
    out = []
    for (K, tip, into, ln_), got in zip(rows, near):
        if not got:
            continue
        ks = np.unique(owner[np.asarray(got, int)])
        ks = ks[w.inst[ks] != w.inst[K]]
        grip, seated = [], False
        for K2 in ks.tolist():
            sl = _stud_len(w.conns[K2])
            if not sl:
                continue
            a2 = w.A[K2]
            if float(a2 @ into) < COS_TOL:
                continue                           # (only a stud that points into the tube's part counts)
            base = w.O[K2] + a2 * w.conns[K2].s0
            d = base - tip
            if abs(float(d @ a2)) > FLUSH + 0.25:
                continue                           # (its base where the tube ends: the part sits on its studs' top)
            lat = d - a2 * float(d @ a2)
            r_ = float(np.linalg.norm(lat))
            if r_ < 2.0:
                seated = True                      # (on a stud: an ordinary joint)
                break
            if abs(r_ - FOUR_GAP) <= LAT_TOL + 0.4:
                grip.append((K2, base, lat / r_, r_, sl))
        if seated or len(grip) < 2:
            continue
        if len(grip) == 2 and float(grip[0][2] @ grip[1][2]) > -0.9:
            continue                               # (two studs side by side hold it from one side only)
        for K2, base, _, r_, sl in grip:
            out.append(Joint(int(w.inst[K2]), int(w.inst[K]), int(w.idx[K2]), -1, "stud", min(sl, ln_), False,
                             False, 0.0, w.A[K2].copy(), base.copy(), 0.0, sl, 6.0, abs(r_ - FOUR_GAP), 0.0, 0.0))
    return out


def find_joints(instances, cdb: Connectors, scope=None, skip=None, tol=LOOSE, only=None, memo=None,
                keys=None, room=0) -> tuple[list[Joint], WorldConns]:
    """All joints in a model (or only those touching the instances in `only`).
    tol=LOOSE accepts the small misplacements hand-made models have.
    memo (a dict kept between calls) with keys (each instance's part key, Scope.key): each pair of connectors'
    answer kept by what decides it - the two parts, their very matrices, which connectors - so a model checked
    again after an edit tests only the connectors that moved (a 9,000-part model: 33,612 tests, 0.5 s).
    room: the parts of the model being worked on (Analyzer.room) - what is kept is let go past twelve pairs a
    part, or 600,000."""
    w = world_connectors(instances, cdb, scope, skip, keys=keys,
                         memo=None if memo is None else memo.setdefault("world", {}), room=room)
    joints = []
    keep = {}
    pairs = candidate_pairs(w, 1.2 + tol[0], keep)
    mask = None
    if only is not None:
        mask = np.zeros(len(instances), bool)
        mask[list(only)] = True
    if only is not None and len(pairs):
        pairs = pairs[mask[w.inst[pairs[:, 0]]] | mask[w.inst[pairs[:, 1]]]]

    def tubed():
        # (1 x 1 round parts sunk among four studs: joined by their tube, which meets no connector)
        if not keep.get("tubes"):
            return []
        got = _tube_joints(w, keep, joints, mask)
        return [j for j in got if mask[j.a] or mask[j.b]] if mask is not None else got
    if memo is None or keys is None:
        for i, j in pairs:
            jt = test_pair(w, int(i), int(j), tol=tol)
            if jt is not None:
                joints.append(jt)
        return joints + tubed(), w
    # (a campus of 375,000 parts has 2,250,000 pairs of connectors: past 600,000 they were all let go before every
    # check - and the check after each edit tested them all again, 40 of its 60 seconds; round 36)
    if len(memo) > max(600000, 12 * room):
        memo.clear()
    sig: dict = {}
    inst, idx = w.inst.tolist(), w.idx.tolist()
    for i, j in pairs.tolist():
        a, b = inst[i], inst[j]
        sa = sig.get(a)
        if sa is None:
            sa = sig[a] = (keys[a], instances[a].m.tobytes())
        sb = sig.get(b)
        if sb is None:
            sb = sig[b] = (keys[b], instances[b].m.tobytes())
        mk = (sa, idx[i], sb, idx[j], tol)
        got = memo.get(mk, _UNSEEN)
        if got is _UNSEEN:
            jt = test_pair(w, i, j, tol=tol)
            memo[mk] = None if jt is None else (jt, jt.a != a)
            if jt is not None:
                joints.append(jt)
        elif got is not None:
            tmpl, swapped = got
            jt = object.__new__(Joint)
            jt.__dict__.update(tmpl.__dict__)
            jt.a, jt.b = (b, a) if swapped else (a, b)
            joints.append(jt)
    return joints + tubed(), w


_UNSEEN = object()


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[a] = b


def components(n: int, edges, members=None) -> list[list[int]]:
    d = DSU(n)
    for a, b in edges:
        d.union(a, b)
    groups: dict[int, list[int]] = {}
    for k in (members if members is not None else range(n)):
        groups.setdefault(d.find(k), []).append(k)
    return sorted(groups.values(), key=len, reverse=True)
