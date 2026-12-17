"""Collisions between placed parts.

Each part's triangles are shrunk by `delta` (moved inward along their outward normal and inset toward
their incentre), so parts that merely touch - studs in anti-studs, faces resting on faces - do not
collide. Interference that a joint explains (a hub pressed onto a pin, an axle through a hole) is
excused only inside that joint's region, never for the whole pair of parts.
"""
from __future__ import annotations

from dataclasses import dataclass

import coal
import numpy as np

DELTA = 0.1
DEPTHS = (0.25, 0.45, 1.0, 2.0, 4.0)   # re-test shrinks; colliding at d means interference > 2d


def shrink(tris: np.ndarray, ok: np.ndarray, delta: float) -> np.ndarray:
    if not len(tris):
        return tris
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    n = np.cross(b - a, c - a)
    area2 = np.linalg.norm(n, axis=1)
    la, lb, lc = (np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1), np.linalg.norm(b - a, axis=1))
    per = la + lb + lc
    good = (area2 > 1e-9) & (per > 1e-9)
    r = np.where(good, area2 / np.where(per > 0, per, 1), 0)
    keep = good & (r > delta * 1.01)
    a, b, c, n, area2, la, lb, lc, per, r = (x[keep] for x in (a, b, c, n, area2, la, lb, lc, per, r))
    inc = (a * la[:, None] + b * lb[:, None] + c * lc[:, None]) / per[:, None]
    f = ((r - delta) / r)[:, None, None]
    t = np.stack([a, b, c], 1)
    t = inc[:, None, :] + (t - inc[:, None, :]) * f
    nn = n / area2[:, None]
    off = np.where(ok[keep][:, None], nn * delta, 0.0)
    return t - off[:, None, :]


class MeshCache:
    def __init__(self):
        self._bvh: dict = {}

    def get(self, key, flat, delta: float, m: np.ndarray | None = None):
        """BVH of a part's shrunk triangles (in part space, or baked through m for mirrored/scaled parts)."""
        k = (key, delta, None if m is None else m.tobytes())
        hit = self._bvh.get(k)
        if hit is not None:
            return hit
        tris = flat.tris
        if m is not None:
            tris = tris.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
            tris = tris.reshape(-1, 3, 3)
            if np.linalg.det(m[:3, :3]) < 0:
                tris = tris[:, [0, 2, 1]]
        hit = self._bvh[k] = _tree(shrink(tris, flat.tri_ok, delta))
        return hit

    def shaped(self, key, flat, delta: float, A: np.ndarray):
        """For a mirrored or scaled part (A, its matrix's 3x3, is not a turn): the BVH of its shrunk triangles
        baked through A0, the first such matrix met with A's shape - A^T A, which a turn leaves as it is, and
        its handedness - with the turn R = A A0^-1 that takes the bake to A, and the key the bake is kept by.
        Shrinking does not care how a mesh is turned, so every pose of a mirrored part shares one tree: a
        motion's steps and a review's way-outs built one per pose before (10179's review built 31,147 - round 31)."""
        G = np.round(A.T @ A, 6) + 0.0
        k = ("shaped", key, delta, G.tobytes(), bool(np.linalg.det(A) > 0))
        hit = self._bvh.get(k)
        if hit is None:
            tris = (flat.tris.reshape(-1, 3) @ A.T).reshape(-1, 3, 3)
            if np.linalg.det(A) < 0:
                tris = tris[:, [0, 2, 1]]
            model, t = _tree(shrink(tris, flat.tri_ok, delta))
            hit = self._bvh[k] = (model, t, np.linalg.inv(A))
        model, t, A0inv = hit
        R = A @ A0inv
        if np.abs(R.T @ R - np.eye(3)).max() > 1e-9:      # a shape met within the rounding, not the same one
            U, _, Vt = np.linalg.svd(R)
            R = U @ Vt
        return model, t, R, k


def _tree(t: np.ndarray):
    if not len(t):
        return None, t
    model = coal.BVHModelOBBRSS()
    verts = t.reshape(-1, 3).astype(np.float64)
    idx = np.arange(len(verts), dtype=np.int64).reshape(-1, 3)
    model.beginModel(len(idx), len(verts))
    model.addVertices(verts)
    model.addTriangles(idx)
    model.endModel()
    return model, t


@dataclass
class Collision:
    a: int
    b: int
    contacts: int                   # triangle pairs found (capped)
    point: np.ndarray               # a representative world point
    depth: float                    # interference is at least this deep (LDU), from re-tests with larger shrink
    excused: int = 0                # contacts excused by joints
    kind: str = "collision"         # collision | tight (< 0.5 LDU) | misaligned (inside an approximate joint)
    err: float = 0.0                # for misaligned: how far the joint is off (LDU)
    note: str = ""                  # "blocked": a stop or collar pushed into a hole that only the shaft fits


_RIGID: dict = {}
_I3 = np.eye(3)


def _rigid(m: np.ndarray) -> bool:
    """A turn and no more (no mirror, no scale). Kept per matrix: asked twice for every pair of parts a check
    tests, and a 9,000-part model's check spent a second on it (round 31)."""
    key = m.tobytes() if (m.dtype == np.float64 and m.shape == (4, 4)) else None
    if key is not None:
        hit = _RIGID.get(key)
        if hit is not None:
            return hit
    R = m[:3, :3]
    # (np.allclose(R.T @ R, I, atol=1e-3) written out - the same test, a fifth of the time: a scene of 375,000
    # parts asked it 370,000 times; round 36)
    out = bool(abs(np.linalg.det(R) - 1) < 1e-3 and np.all(np.abs(R.T @ R - _I3) <= 1e-3 + 1e-5 * _I3))
    if key is not None:
        if len(_RIGID) > 400000:
            _RIGID.clear()
        _RIGID[key] = out
    return out


def _xform(m):
    return coal.Transform3s(np.ascontiguousarray(m[:3, :3]), np.ascontiguousarray(m[:3, 3]))


class Collider:
    def __init__(self, flat_of, cache: MeshCache | None = None, per_pose: bool = False):
        """flat_of(instance) -> Flat (part geometry in part space).
        per_pose: a mirrored or scaled part's triangles baked through its very matrix, as a model's check has
        always had them (a pair whose overlap is just at a shrink's depth goes the same way it went). Without
        it, such a part shares one tree across its poses (MeshCache.shaped) - unless its pose has a bake of its
        own already, so a motion's first step sees what the check saw."""
        self.flat_of = flat_of
        self.cache = cache or MeshCache()
        self.per_pose = per_pose
        # (a test's objects, kept per part, shrink and very pose - a rigid pose only - for the next test: what
        # hangs, tried at eight thousand angles against what is round it, had its own object and every
        # neighbour's made again for each pair, a third of a 7,800-part review - round 31)
        self._kept: dict = {}
        self._inv_memo: dict = {}

    def _obj(self, inst, key, delta):
        flat = self.flat_of(inst)
        if flat is None or not len(flat.tris):
            return None, None
        if _rigid(inst.m):
            model, t = self.cache.get(key, flat, delta)
            if model is None:
                return None, None
            return coal.CollisionObject(model, _xform(inst.m)), (t, inst.m)
        if self.per_pose or abs(np.linalg.det(inst.m[:3, :3])) < 1e-9 or \
                (key, delta, inst.m.tobytes()) in self.cache._bvh:   # (flattened to nothing on some axis: per pose)
            model, t = self.cache.get(key, flat, delta, inst.m)
            if model is None:
                return None, None
            return coal.CollisionObject(model, coal.Transform3s()), (t, np.eye(4))
        model, t, R, _ = self.cache.shaped(key, flat, delta, inst.m[:3, :3])
        if model is None:
            return None, None
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = R, inst.m[:3, 3]
        return coal.CollisionObject(model, _xform(M)), (t, M)

    def aabbs(self, instances, keys, delta=DELTA):
        lo = np.full((len(instances), 3), np.inf)
        hi = np.full((len(instances), 3), -np.inf)
        # (each part's box kept per mesh and pose, as it was worked out: a check asks for every part's box, and
        # in an edit all but one stand where they stood - round 31)
        memo = self.cache.__dict__.setdefault("_aabb_memo", {})
        if len(memo) > 400000:
            memo.clear()
        todo: dict = {}
        for k, ins in enumerate(instances):
            mk = (keys[k], delta, ins.m.tobytes())
            hit = memo.get(mk)
            if hit is None:
                todo.setdefault((keys[k], ins.part), []).append((k, mk))
                continue
            if hit is False:
                continue
            lo[k], hi[k] = hit
        # (those not kept: a kind of part at a time, its own box worked out once and all its instances' corners at
        # once - the same numbers; 375,000 parts one at a time were 19 s, each box from all its triangles again)
        for (_, _), got in todo.items():
            flat = self.flat_of(instances[got[0][0]])
            if flat is None or not len(flat.tris):
                for _, mk in got:
                    memo[mk] = False
                continue
            p = flat.tris.reshape(-1, 3)
            b0, b1 = p.min(0), p.max(0)
            corners = np.array([[x, y, z] for x in (b0[0], b1[0]) for y in (b0[1], b1[1]) for z in (b0[2], b1[2])])
            M = np.stack([instances[k].m for k, _ in got]).astype(float)
            w = np.matmul(corners[None], np.transpose(M[:, :3, :3], (0, 2, 1))) + M[:, None, :3, 3]
            wl, wh = w.min(1) + delta, w.max(1) - delta
            for i, (k, mk) in enumerate(got):
                hit = memo[mk] = (wl[i], wh[i])
                lo[k], hi[k] = hit
        return lo, hi

    @staticmethod
    def overlapping(lo, hi, subset=None, others=None) -> np.ndarray:
        """Pairs of boxes that overlap. subset: only pairs with at least one member in it."""
        n = len(lo)
        idx = np.arange(n)
        valid = np.isfinite(lo).all(1)
        order = idx[valid][np.argsort(lo[valid, 0])]
        if subset is not None and len(subset) * 40 < n:
            # a few parts in a big model (a part put down in a street of 8,000): each one's box against all, at
            # once - the same pairs, in the order the sweep below gives them (by the x-rank of the first, then of
            # the second), without going through the 8,000
            rank = np.full(n, -1)
            rank[order] = np.arange(len(order))
            got = set()
            for i in subset:
                i = int(i)
                if not (0 <= i < n) or not valid[i]:
                    continue
                m = valid & (lo[:, 0] <= hi[i, 0]) & (hi[:, 0] >= lo[i, 0]) & (lo[:, 1] <= hi[i, 1]) & \
                    (hi[:, 1] >= lo[i, 1]) & (lo[:, 2] <= hi[i, 2]) & (hi[:, 2] >= lo[i, 2])
                m[i] = False
                for j in np.nonzero(m)[0]:
                    j = int(j)
                    got.add((min(i, j), max(i, j)))
            if not got:
                return np.zeros((0, 2), int)
            return np.array(sorted(got, key=lambda q: (min(rank[q[0]], rank[q[1]]), max(rank[q[0]], rank[q[1]]))))
        out = []
        xs_lo = lo[order, 0]
        for pos, i in enumerate(order):
            # candidates whose lo.x <= hi.x of i, after i in the sorted order
            end = np.searchsorted(xs_lo, hi[i, 0], side="right")
            cand = order[pos + 1:end]
            if not len(cand):
                continue
            m = (lo[cand, 1] <= hi[i, 1]) & (hi[cand, 1] >= lo[i, 1]) & (lo[cand, 2] <= hi[i, 2]) & (hi[cand, 2] >= lo[i, 2])
            for j in cand[m]:
                out.append((min(i, j), max(i, j)))
        if not out:
            return np.zeros((0, 2), int)
        arr = np.array(out)
        if subset is not None:
            s = np.zeros(n, bool); s[list(subset)] = True
            arr = arr[s[arr[:, 0]] | s[arr[:, 1]]]
        return arr

    def test(self, ia, ib, key_a, key_b, delta=DELTA, max_contacts=1):
        """Contact points (world) between two instances' meshes shrunk by delta, or None. Results are kept
        per (meshes, relative pose, delta, contacts) in the shared cache, in a's frame."""
        if not (_rigid(ia.m) and _rigid(ib.m)):          # mirrored/scaled meshes are baked per instance
            return self._test(ia, ib, key_a, key_b, delta, max_contacts)
        ka_ = ia.m.tobytes()
        inv = self._inv_memo.get(ka_)
        if inv is None:
            if len(self._inv_memo) > 50000:
                self._inv_memo.clear()
            inv = self._inv_memo[ka_] = np.linalg.inv(ia.m)
        rel = inv @ ib.m
        ck = (key_a, key_b, delta, max_contacts, np.round(rel, 3).tobytes())
        memo = self.cache.__dict__.setdefault("_pair_memo", {})
        if ck in memo:
            loc = memo[ck]
            return None if loc is None else [ia.m[:3, :3] @ p + ia.m[:3, 3] for p in loc]
        pts = self._test(ia, ib, key_a, key_b, delta, max_contacts)
        if len(memo) > 300000:
            memo.clear()
        Ri, ti = ia.m[:3, :3], ia.m[:3, 3]
        memo[ck] = None if pts is None else [np.linalg.solve(Ri, p - ti) for p in pts]
        return pts

    def _obj_kept(self, inst, key, delta):
        """_obj(), kept for the next test of the same part in the same pose. Only a test's own objects: they are
        never moved (obj() gives out objects of their own, for place())."""
        m = inst.m
        if not _rigid(m):
            return self._obj(inst, key, delta)
        k = (key, delta, m.tobytes())
        hit = self._kept.get(k)
        if hit is None:
            if len(self._kept) > 50000:
                self._kept.clear()
            hit = self._kept[k] = self._obj(inst, key, delta)
        return hit

    def _test(self, ia, ib, key_a, key_b, delta=DELTA, max_contacts=1):
        oa, ga = self._obj_kept(ia, key_a, delta)
        ob, gb = self._obj_kept(ib, key_b, delta)
        if oa is None or ob is None:
            return None
        req = coal.CollisionRequest()
        req.num_max_contacts = max_contacts
        req.enable_contact = max_contacts > 1
        res = coal.CollisionResult()
        coal.collide(oa, ob, req, res)
        if not res.isCollision():
            return None
        pts = [np.array(c.pos) for c in res.getContacts()]
        if not pts:
            pts = [(ia.m[:3, 3] + ib.m[:3, 3]) / 2]
        return pts

    def obj(self, inst, key, delta=DELTA):
        """A collision object for an instance (reuse it; move it with place())."""
        return self._obj(inst, key, delta)

    @staticmethod
    def place(o, m):
        o.setTransform(_xform(m))

    @staticmethod
    def collide_objs(oa, ob, max_contacts=1):
        req = coal.CollisionRequest()
        req.num_max_contacts = max_contacts
        req.enable_contact = max_contacts > 1
        res = coal.CollisionResult()
        coal.collide(oa, ob, req, res)
        if not res.isCollision():
            return None
        pts = [np.array(c.pos) for c in res.getContacts()]
        return np.array(pts) if pts else np.zeros((1, 3))

    def distance(self, ia, ib, key_a, key_b, delta=DELTA) -> float:
        oa, _ = self._obj(ia, key_a, delta)
        ob, _ = self._obj(ib, key_b, delta)
        if oa is None or ob is None:
            return np.inf
        req = coal.DistanceRequest()
        res = coal.DistanceResult()
        return float(coal.distance(oa, ob, req, res))


@dataclass
class Region:
    """Where a joint's two parts are allowed to interpenetrate."""
    kind: str                       # cyl | sph
    p: np.ndarray
    d: np.ndarray | None
    lo: float
    hi: float
    r: float

    def contains(self, x: np.ndarray) -> np.ndarray:
        v = x - self.p
        if self.kind == "sph":
            return np.linalg.norm(v, axis=-1) <= self.r
        s = v @ self.d
        rad = np.linalg.norm(v - np.outer(s, self.d) if v.ndim > 1 else v - s * self.d, axis=-1)
        return (s >= self.lo) & (s <= self.hi) & (rad <= self.r)
