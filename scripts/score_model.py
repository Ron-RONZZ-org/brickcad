"""Score a rebuilt model against the official one: best rigid alignment (24 axis-aligned turns plus the
translation suggested by each same-part pair), then parts of the same type within 4 LDU of an official one.

usage: score_model.py BUILT.mpd OFFICIAL.mpd
"""
import itertools, sys
import numpy as np
sys.path.insert(0, "src")
from brickcad.ldraw import Library, base_name
from brickcad.document import Document


def centres(doc):
    out = []
    for i in doc.instances():
        if i.role not in ("part", "chain"):
            continue
        f = doc.scope.flat(i.part)
        if f is None or not len(f.tris):
            continue
        lo, hi = f.bbox()
        out.append((base_name(i.part), i.m[:3, :3] @ ((lo + hi) / 2) + i.m[:3, 3]))
    return out


def poses(doc_or_list):
    """(base name, bbox centre, 4x4 pose) of every part of a document (or pass such a list through)."""
    if isinstance(doc_or_list, list):
        return doc_or_list
    out = []
    for i in doc_or_list.instances():
        if i.role not in ("part", "chain"):
            continue
        f = doc_or_list.scope.flat(i.part)
        if f is None or not len(f.tris):
            continue
        lo, hi = f.bbox()
        out.append((base_name(i.part), i.m[:3, :3] @ ((lo + hi) / 2) + i.m[:3, 3], i.m))
    return out


def score_pose(a, b, tol=4.0, same=None):
    """Parts of b matched by a after the best rigid transform taken from one same-type part pair's poses
    (official pose times the built one's inverse): handles subassemblies built at any angle, which the 24
    axis-aligned turns of score() cannot. Returns (hits, transform)."""
    same = same or (lambda x, y: x == y)
    best = (0, None)
    for na, pa, Ma in a:
        for nb, pb, Mb in b:
            if not same(na, nb):
                continue
            T = Mb @ np.linalg.inv(Ma)
            if abs(abs(np.linalg.det(T[:3, :3])) - 1) > 0.05:
                continue
            used, hit = set(), 0
            for n, p, _ in a:
                q = T[:3, :3] @ p + T[:3, 3]
                for k, (m, pp, _) in enumerate(b):
                    if k not in used and same(m, n) and np.linalg.norm(pp - q) <= tol:
                        used.add(k); hit += 1
                        break
            if hit > best[0]:
                best = (hit, T)
    return best


def rotations():
    rs = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3))
            for r, (c, sg) in enumerate(zip(perm, signs)):
                R[r, c] = sg
            if np.linalg.det(R) > 0:
                rs.append(R)
    return rs


_EQ = {}


def equivalent(lib, x, y) -> bool:
    """Same part for scoring: same number, or a mould/print variant with the same box and the same connectors
    in the same places (48989 / 65489, 32523p01 / 32523, 15100 / 65487)."""
    if x == y:
        return True
    key = (min(x, y), max(x, y))
    if key not in _EQ:
        import collections
        from brickcad.snap import Connectors
        from brickcad.session import _what
        if "cdb" not in _EQ:
            _EQ["cdb"] = Connectors(lib)
        cdb = _EQ["cdb"]
        fx, fy = lib.flat(x), lib.flat(y)
        ok = fx is not None and fy is not None and len(fx.tris) and len(fy.tris)
        if ok:
            bx, by = fx.bbox(), fy.bbox()
            ok = np.abs(bx[0] - by[0]).max() <= 0.5 and np.abs(bx[1] - by[1]).max() <= 0.5
        if ok:
            sig = lambda n: collections.Counter((_what(c), tuple(np.round(c.origin).astype(int))) for c in cdb.of(n))
            ok = bool(cdb.of(x)) and sig(x) == sig(y)
        _EQ[key] = bool(ok)
    return _EQ[key]


def score(a, b, tol=4.0, same=None):
    """How many of b's parts have a part of a (same type, or `same(x, y)`) within tol after the best alignment."""
    same = same or (lambda x, y: x == y)
    best = (0, None)
    for R in rotations():
        A = [(n, R @ p) for n, p in a]
        for (na, pa) in A[:40]:
            for (nb, pb) in b:
                if not same(na, nb):
                    continue
                t = pb - pa
                used = set(); hit = 0
                for n, p in A:
                    q = p + t
                    for k, (m, pp) in enumerate(b):
                        if k not in used and same(m, n) and np.linalg.norm(pp - q) <= tol:
                            used.add(k); hit += 1
                            break
                if hit > best[0]:
                    best = (hit, (R, t))
    return best[0]


def score_clusters(a, b, tol=4.0, same=None, min_size=3):
    """Parts right within their own subassembly: best rigid alignment, take its matches out, align the rest
    again ... while a cluster has at least min_size parts. A subassembly built right but attached in the wrong
    place still counts here (score() counts only the largest consistent cluster)."""
    same = same or (lambda x, y: x == y)
    a, b = list(a), list(b)
    bidx = list(range(len(b)))          # positions in the original b of what is left
    total, sizes = 0, []
    members = []
    while a and b:
        best = (0, None, None)
        for R in rotations():
            A = [(n, R @ p) for n, p in a]
            for (na, pa) in A[:60]:
                for (nb, pb) in b:
                    if not same(na, nb):
                        continue
                    t = pb - pa
                    used, ua = set(), set()
                    for i, (n, p) in enumerate(A):
                        q = p + t
                        for k, (m, pp) in enumerate(b):
                            if k not in used and same(m, n) and np.linalg.norm(pp - q) <= tol:
                                used.add(k); ua.add(i)
                                break
                    if len(used) > best[0]:
                        best = (len(used), used, ua)
        if best[0] < min_size:
            break
        total += best[0]; sizes.append(best[0])
        members.append(sorted(bidx[k] for k in best[1]))
        bidx = [bidx[k] for k in range(len(b)) if k not in best[1]]
        b = [x for k, x in enumerate(b) if k not in best[1]]
        a = [x for i, x in enumerate(a) if i not in best[2]]
    score_clusters.members = members          # official indices in each cluster (for analysis)
    return total, sizes


if __name__ == "__main__":
    lib = Library()
    a = centres(Document.load(lib, sys.argv[1]))
    b = centres(Document.load(lib, sys.argv[2]))
    n = int(sys.argv[3]) if len(sys.argv) > 3 else len(b)
    s = score(a, b[:n])
    v = score(a, b[:n], same=lambda x, y: equivalent(lib, x, y))
    pa, pb = poses(Document.load(lib, sys.argv[1])), poses(Document.load(lib, sys.argv[2]))[:n]
    w = score_pose(pa, pb, same=lambda x, y: equivalent(lib, x, y))[0]
    print(f"{s}/{n} parts at their official place, {v}/{n} counting mould/print variants, {w}/{n} aligned at any "
          f"angle (built {len(a)})")
