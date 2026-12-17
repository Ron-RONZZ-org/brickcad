"""Will it stand, where is it weak, and how does it move.

stability(): mass from mesh volume, the model's centre of mass against the support polygon of the parts
touching the ground, and joints that carry a large overhanging weight on few studs (clutch is limited).
mechanism(): rigid bodies (parts joined by joints that lock all motion), the joints between bodies that let
them turn or slide, gear meshes, and speed ratios propagated from a driving body.
"""
from __future__ import annotations

import collections
import re

import numpy as np

from .connect import DSU

DENSITY = 6.72e-5          # g per LDU^3 (ABS 1.05 g/cm^3; 1 LDU = 0.4 mm, 1 LDU^3 = 6.4e-5 cm^3)
CLUTCH_PER_STUD = 2.68     # N per stud, calibrated: StableLego stairs of 2x4 bricks hold at 19 steps, break at 20
G = 9.81


def part_mass(flat) -> float:
    """grams, from the signed volume of the BFC-certified triangles (bounding box fallback) - kept with the shape
    (a mechanism of 375,000 parts weighed each part twice: 750,000 volumes of 356 shapes; round 36)."""
    if flat is None or not len(flat.tris):
        return 0.0
    got = flat.__dict__.get("_mass")
    if got is None:
        got = flat.__dict__["_mass"] = _part_mass(flat)
    return got


def _part_mass(flat) -> float:
    t = flat.tris[flat.tri_ok] if flat.tri_ok.any() else flat.tris
    v = abs(float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()) / 6)
    lo, hi = flat.bbox()
    box = float(np.prod(np.maximum(hi - lo, 1)))
    if not flat.tri_ok.any() or v > box or v < 0.02 * box:
        v = 0.3 * box
    return v * DENSITY


def stability(instances, scope, joints, ground_tol=1.0, anchor=None, ties=()) -> dict:
    parts = [k for k, i in enumerate(instances) if i.role in ("part", "chain")]
    if not parts:
        return dict(error="no parts")
    mass, com, low = {}, {}, {}
    for k in parts:
        ins = instances[k]
        f = scope.flat(ins.part)
        mass[k] = part_mass(f)
        if f is not None and len(f.tris):
            p = f.tris.reshape(-1, 3) @ ins.m[:3, :3].T + ins.m[:3, 3]
            com[k] = p.mean(0)
            low[k] = p
        else:
            com[k] = ins.m[:3, 3]
    M = sum(mass.values())
    C = sum(mass[k] * com[k] for k in parts) / max(M, 1e-9)
    ymax = max(p[:, 1].max() for p in low.values())          # -Y is up: the floor is the largest y
    foot = {}
    for k, p in low.items():
        sel = p[p[:, 1] >= ymax - ground_tol]
        if len(sel):
            foot[k] = sel[:, [0, 2]]
    feet = list(foot.values())
    F = np.vstack(feet)
    inside, margin = _inside_hull(F, C[[0, 2]])
    # each connected piece on its own: does it reach the floor, and does it stand there?
    d = DSU(max(parts) + 1)
    for j in joints:
        if j.kind != "align":
            d.union(j.a, j.b)
    for a_, b_ in ties:                     # (what hangs on a string weighs on what the string runs over)
        d.union(a_, b_)
    pieces = collections.defaultdict(list)
    for k in parts:
        pieces[d.find(k)].append(k)
    floating, tipping = [], []
    for ks in pieces.values():
        fk = [foot[k] for k in ks if k in foot]
        if not fk:
            floating.append(min(ks))
            continue
        if len(pieces) > 1:
            mp = sum(mass[k] for k in ks)
            cp = sum(mass[k] * com[k] for k in ks) / max(mp, 1e-9)
            ok, _ = _inside_hull(np.vstack(fk), cp[[0, 2]])
            if not ok:
                tipping.append(min(ks))
    if len(pieces) > 1:
        inside = not tipping
    # weak joints: stud joints between two parts that, cut, leave a load not held by anything grounded.
    # The load tips about the outer edge of the stud patch; the studs resist by their clutch, each with the
    # lever of its distance from that edge.
    weak = []
    by_pair = collections.defaultdict(list)
    for j in joints:
        if j.exact:
            by_pair[(min(j.a, j.b), max(j.a, j.b))].append(j)
    anchors = set(foot) if anchor is None else set(anchor)
    loads = _load_sides(by_pair, anchors, mass, com)
    for (a, b), js in by_pair.items():
        studs = [j for j in js if j.kind == "stud"]
        if not studs or len(studs) != len(js):
            continue
        load = loads.get((a, b))
        if load is None:
            continue
        m, mc = load
        if m <= 0:
            continue
        cs = mc / m
        P = np.array([j.point for j in studs])[:, [0, 2]]
        c0 = P.mean(0)
        d = cs[[0, 2]] - c0
        if np.linalg.norm(d) < 1e-6:
            continue
        u = d / np.linalg.norm(d)
        edge = float((P @ u).max()) + 6.0                     # stud radius: the patch edge
        lever = float(cs[[0, 2]] @ u) - edge                   # LDU beyond the edge
        if lever <= 0:
            continue
        torque = m * 1e-3 * G * lever * 0.4e-3                 # N*m
        cap = CLUTCH_PER_STUD * float(np.sum(edge - P @ u)) * 0.4e-3
        weak.append(dict(a=a, b=b, studs=len(studs), load_g=round(m, 1), torque_Nmm=round(torque * 1000, 2),
                         capacity_Nmm=round(cap * 1000, 2), holds=torque <= cap))
    weak.sort(key=lambda x: -x["torque_Nmm"] / max(x["capacity_Nmm"], 1e-9))
    return dict(mass_g=round(M, 1), center_of_mass=[round(float(x), 1) for x in C], stands=bool(inside),
                tip_margin_ldu=round(float(margin), 1), ground_parts=len(feet), on_ground=sorted(foot)[:20],
                pieces=len(pieces),
                floating=floating[:20], tipping=tipping[:20], weak_joints=weak[:20],
                _lowest={k: float(p[:, 1].max()) for k, p in low.items()}, _floor=float(ymax),
                _pieces=list(pieces.values()))


def _load_sides(by_pair, anchors, mass, com) -> dict:
    """For every pair whose joints, cut, part the model in two - a bridge of the graph of joined pairs - with
    an anchor on one side only: the other side's (mass, mass * centre of mass), the hanging load. What
    _load_side() works out for one pair, for all of them in one depth-first pass (Tarjan's bridges, each
    side's sums gathered up the search tree): 10179's stability searched the whole model for each of its
    5,896 stud-joined pairs, 29 s (round 31)."""
    adj = collections.defaultdict(list)
    for (x, y) in by_pair:
        adj[x].append(y)
        adj[y].append(x)
    disc, low, parent = {}, {}, {}
    sm, smc, sa = {}, {}, {}                  # over a node's search subtree: mass, mass * com, anchors
    out, clock = {}, 0
    for root in adj:
        if root in disc:
            continue
        bridges = []
        disc[root] = low[root] = clock
        clock += 1
        parent[root] = None
        sm[root], smc[root], sa[root] = mass.get(root, 0.0), mass.get(root, 0.0) * com[root], int(root in anchors)
        stack = [(root, iter(adj[root]))]
        while stack:
            x, it = stack[-1]
            down = False
            for y in it:
                if y == parent[x]:
                    continue                  # (the graph is simple: one edge back to the parent)
                if y in disc:
                    low[x] = min(low[x], disc[y])
                else:
                    disc[y] = low[y] = clock
                    clock += 1
                    parent[y] = x
                    sm[y], smc[y], sa[y] = mass.get(y, 0.0), mass.get(y, 0.0) * com[y], int(y in anchors)
                    stack.append((y, iter(adj[y])))
                    down = True
                    break
            if down:
                continue
            stack.pop()
            px = parent[x]
            if px is not None:
                low[px] = min(low[px], low[x])
                if low[x] > disc[px]:
                    bridges.append((px, x))
                sm[px] += sm[x]
                smc[px] = smc[px] + smc[x]
                sa[px] += sa[x]
        tm, tmc, ta = sm[root], smc[root], sa[root]
        for px, x in bridges:                 # x's subtree is x's side; the rest of the piece is px's
            inner = (sm[x], smc[x], sa[x])
            outer = (tm - sm[x], tmc - smc[x], ta - sa[x])
            a, b = (px, x) if px < x else (x, px)
            sa_, sb_ = (outer, inner) if a == px else (inner, outer)
            ga, gb = sa_[2] > 0, sb_[2] > 0
            if ga and not gb:
                out[(a, b)] = sb_[:2]
            elif gb and not ga:
                out[(a, b)] = sa_[:2]
    return out


def _load_side(parts, by_pair, a, b, anchors):
    """With the a-b joints cut: the side that holds no anchor (the hanging load), or None."""
    adj = collections.defaultdict(set)
    for (x, y) in by_pair:
        if (x, y) != (a, b):
            adj[x].add(y); adj[y].add(x)
    sides = []
    for start in (a, b):
        seen, todo = {start}, [start]
        while todo:
            x = todo.pop()
            for y in adj[x]:
                if y not in seen:
                    seen.add(y); todo.append(y)
        sides.append(seen)
    if b in sides[0]:
        return None                                           # still joined another way: not a bridge
    ga, gb = bool(sides[0] & anchors), bool(sides[1] & anchors)
    if ga and not gb:
        return sides[1]
    if gb and not ga:
        return sides[0]
    return None


def _side(parts, by_pair, a, b):
    """Parts still joined to `b` when the a-b joints are removed, if that cuts the model in two."""
    adj = collections.defaultdict(set)
    for (x, y) in by_pair:
        if (x, y) != (a, b):
            adj[x].add(y); adj[y].add(x)
    seen, todo = {b}, [b]
    while todo:
        x = todo.pop()
        for y in adj[x]:
            if y not in seen:
                seen.add(y); todo.append(y)
                if len(seen) > 4000:
                    return None
    if a in seen:
        return None
    # report the lighter side (the one hanging)
    other = set(parts) - seen
    return seen if len(seen) <= len(other) else other


def settle(instances, scope, ground_tol: float = 1.0, most: int = 24, toward=None) -> dict:
    """Where a model comes to rest when it is set down as it is and let go: while its centre of mass is not
    over what touches the floor it tips, about the edge (or the corner) of its footprint nearest the centre of
    mass, until something else touches down - and so on until it rests. One rigid piece, tipped slowly (no
    rolling on): a posed animal sinking onto its haunches, a crane falling on its jib.
    toward: a level direction the model is leaned first - over the rim of its footprint on that side until
    something touches down - before it is let go (a pose that stands may have another it can be put in).
    Returns the 4x4 that takes the model as built to where it rests (`T`), the tips it made, what it rests on."""
    from scipy.spatial import ConvexHull
    parts = [k for k, i in enumerate(instances) if i.role in ("part", "chain")]
    verts, mass, com = {}, {}, {}
    for k in parts:
        ins = instances[k]
        f = scope.flat(ins.part)
        mass[k] = part_mass(f)
        if f is not None and len(f.tris):
            p = f.tris.reshape(-1, 3) @ ins.m[:3, :3].T + ins.m[:3, 3]
            verts[k] = p
            com[k] = p.mean(0)
        else:
            com[k] = ins.m[:3, 3]
    if not verts:
        return dict(error="no parts")
    M = sum(mass.values())
    C = sum(mass[k] * com[k] for k in parts) / max(M, 1e-9)
    allp = np.vstack(list(verts.values()))
    try:
        hull = allp[ConvexHull(allp).vertices]         # only the outermost points can touch a floor
    except Exception:
        hull = allp
    T = np.eye(4)
    down = np.array([0.0, 1.0, 0.0])                  # (-y is up)
    tips = []
    stands, margin = False, 0.0
    lean = None
    if toward is not None:
        lean = np.array([float(toward[0]), float(toward[-1])])         # ([x, z] or [x, y, z]: the level part)
        lean = lean / max(float(np.linalg.norm(lean)), 1e-9)
    for _ in range(most):
        floor = float(hull[:, 1].max())
        S = hull[hull[:, 1] >= floor - ground_tol]
        q = C[[0, 2]]
        P2 = S[:, [0, 2]]
        # the footprint: a polygon, a line or a point - and the place on its rim nearest the centre of mass
        axis_p = axis_d = None
        pushed = False
        if lean is not None:
            # leaned by hand: over the rim of the footprint furthest that way
            axis_p = P2[int(np.argmax(P2 @ lean))]
            axis_d = np.array([-lean[1], lean[0]])
            q = axis_p + lean                            # (as if the weight lay beyond the rim)
            lean, pushed = None, True
        else:
          try:
              h2 = ConvexHull(P2)
              s_ = h2.equations[:, :2] @ q + h2.equations[:, 2]
              if (s_ <= 1e-6).all():
                  stands, margin = True, float(-s_.max())
                  break
              e = int(np.argmax(s_))                      # the edge the centre of mass is furthest outside of
              a_, b_ = P2[h2.simplices[e][0]], P2[h2.simplices[e][1]]
              t_ = float(np.clip((q - a_) @ (b_ - a_) / max(float((b_ - a_) @ (b_ - a_)), 1e-12), 0.0, 1.0))
              if 0.0 < t_ < 1.0:
                  axis_p, axis_d = a_, (b_ - a_) / np.linalg.norm(b_ - a_)
              else:
                  axis_p = a_ if t_ <= 0.0 else b_         # past the edge's end: over the corner
          except Exception:
              # a line or a point of contact
              c0 = P2.mean(0)
              if len(P2) > 1 and float(np.ptp(P2, axis=0).max()) > 1.0:
                  u_, s2, vt = np.linalg.svd(P2 - c0)
                  d_ = vt[0]
                  tt = (P2 - c0) @ d_
                  a_, b_ = c0 + d_ * tt.min(), c0 + d_ * tt.max()
                  t_ = float((q - a_) @ (b_ - a_) / max(float((b_ - a_) @ (b_ - a_)), 1e-12))
                  off = float(np.linalg.norm((q - a_) - (b_ - a_) * t_))
                  if off < 0.5 and 0.0 <= t_ <= 1.0:
                      stands, margin = True, 0.0             # balanced on a line: it stands, by nothing
                      break
                  if 0.0 < t_ < 1.0:
                      axis_p, axis_d = a_, (b_ - a_) / np.linalg.norm(b_ - a_)
                  else:
                      axis_p = a_ if t_ <= 0.0 else b_
              else:
                  axis_p = c0
                  if float(np.linalg.norm(q - c0)) < 0.5:
                      stands, margin = True, 0.0
                      break
        if axis_d is None:
            # over a corner: about the level line through it, square to the way the centre of mass lies
            n2 = q - axis_p
            n2 = n2 / max(float(np.linalg.norm(n2)), 1e-9)
            axis_d = np.array([-n2[1], n2[0]])
        a3 = np.array([axis_d[0], 0.0, axis_d[1]])
        p3 = np.array([axis_p[0], floor, axis_p[1]])
        n3 = np.cross(a3, down)                          # level, square to the axis
        if float((np.array([q[0], floor, q[1]]) - p3) @ n3) < 0:
            n3 = -n3                                     # ... on the side the centre of mass is (or the push goes)
        rel = hull - p3
        w = rel @ n3
        hgt = floor - hull[:, 1]
        # every point above the floor comes down to it at some angle of the tip (one straight above the edge
        # after a quarter turn, one behind it later still): the first to do so stops it
        sel = hgt > 0.5
        if not sel.any():
            break
        theta = float(np.arctan2(hgt[sel], w[sel]).min())
        if theta < 1e-4:
            theta = 1e-3                                 # (already touching there: a nudge past it)
        sgn = 1.0 if float(np.cross(a3, n3) @ down) > 0 else -1.0
        K = np.array([[0, -a3[2], a3[1]], [a3[2], 0, -a3[0]], [-a3[1], a3[0], 0]])
        R = np.eye(3) + np.sin(sgn * theta) * K + (1 - np.cos(sgn * theta)) * (K @ K)
        step = np.eye(4)
        step[:3, :3] = R
        step[:3, 3] = p3 - R @ p3
        hull = hull @ R.T + step[:3, 3]
        C = R @ C + step[:3, 3]
        T = step @ T
        tips.append(dict(deg=round(float(np.degrees(theta)), 1), about=[round(float(x), 3) for x in a3 * sgn],
                         through=[round(float(x), 1) for x in p3], **({"leaned": "by hand, as asked"} if pushed else {})))
    floor = float(hull[:, 1].max())
    rests = []
    for k, p in verts.items():
        p2 = p @ T[:3, :3].T + T[:3, 3]
        if float(p2[:, 1].max()) >= floor - ground_tol:
            rests.append(k)
    ang = float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1.0, 1.0))))
    return dict(T=T, tips=tips, turned_deg=round(ang, 1), stands=bool(stands), tip_margin_ldu=round(float(margin), 1),
                rests_on=rests, floor_y=round(floor, 2), center_of_mass=[round(float(x), 1) for x in C])


def _inside_hull(P, q):
    from scipy.spatial import ConvexHull
    try:
        h = ConvexHull(P)
    except Exception:
        d = np.linalg.norm(P - q, axis=1).min() if len(P) else 1e9
        return d < 1.0, -d
    eq = h.equations                          # a x + b y + c <= 0 inside
    s = eq[:, :2] @ q + eq[:, 2]
    return bool((s <= 1e-6).all()), float(-s.max())


_TEETH = re.compile(r"(\d+)\s+(?:Tooth|Teeth)", re.I)


def _line_key(p, a):
    a = a / np.linalg.norm(a)
    if a[np.argmax(np.abs(a))] < 0:
        a = -a
    q = p - a * (p @ a)                   # closest point of the line to the origin
    return a, q


def _same_line(l1, l2, tol=0.8):
    a1, q1 = l1
    a2, q2 = l2
    return abs(abs(a1 @ a2) - 1) < 1e-3 and np.linalg.norm(q1 - q2) < tol


def rigid_bodies(parts, joints):
    """Union parts into rigid bodies: locked joints, and two non-collinear turning joints between the same
    bodies (a pin or axle part passes its axis on to the parts it holds)."""
    d = DSU(max(parts, default=0) + 1)
    rev = []
    for j in joints:
        if j.kind in ("tyre", "spring", "track") or (j.kind != "gear" and j.dof() == "fixed"):
            d.union(j.a, j.b)
        elif j.kind != "gear" and j.axis is not None and j.dof() in ("revolute", "slide"):
            rev.append((j.a, j.b, _line_key(j.point, j.axis)))
    for _ in range(12):
        changed = False
        rel = collections.defaultdict(list)        # body pair -> axis lines
        by_body = collections.defaultdict(list)    # body -> (other body, line)
        for a, b, ln in rev:
            ba, bb = d.find(a), d.find(b)
            if ba == bb:
                continue
            rel[(min(ba, bb), max(ba, bb))].append(ln)
            by_body[ba].append((bb, ln)); by_body[bb].append((ba, ln))
        # a pin/axle body joined to several bodies on one line relates them about that line
        for x, lst in by_body.items():
            for i in range(len(lst)):
                for k in range(i + 1, len(lst)):
                    (y, l1), (z, l2) = lst[i], lst[k]
                    if y != z and _same_line(l1, l2):
                        rel[(min(y, z), max(y, z))].append(l1)
        for (ba, bb), lines in rel.items():
            distinct = []
            for ln in lines:
                if not any(_same_line(ln, q) for q in distinct):
                    distinct.append(ln)
            if len(distinct) >= 2 and d.find(ba) != d.find(bb):
                d.union(ba, bb)
                changed = True
        if not changed:
            # triangles: three bodies joined pairwise about three distinct parallel axes are a rigid truss
            adj = collections.defaultdict(dict)
            for (x, y), lines in rel.items():
                x, y = d.find(x), d.find(y)
                if x != y:
                    adj[x][y] = lines[0]; adj[y][x] = lines[0]
            for x in list(adj):
                nbrs = list(adj[x])
                for i in range(len(nbrs)):
                    for k in range(i + 1, len(nbrs)):
                        y, z = nbrs[i], nbrs[k]
                        if z in adj.get(y, {}) and d.find(x) != d.find(y) or z in adj.get(y, {}) and d.find(y) != d.find(z):
                            l1, l2, l3 = adj[x][y], adj[x][z], adj[y][z]
                            if all(abs(abs(p[0] @ q[0]) - 1) < 1e-3 for p, q in ((l1, l2), (l1, l3))) and \
                                    not _same_line(l1, l2) and not _same_line(l1, l3) and not _same_line(l2, l3):
                                d.union(x, y); d.union(x, z)
                                changed = True
            if not changed:
                break
    # fasteners: a part whose turning joints all go to one body (a pin spinning in its holes) belongs to it
    for _ in range(3):
        nb = collections.defaultdict(set)
        for a, b, ln in rev:
            ba, bb = d.find(a), d.find(b)
            if ba != bb:
                nb[a].add(bb); nb[b].add(ba)
        merged = False
        for k, others in nb.items():
            if len(others) == 1:
                sizes = collections.Counter(d.find(x) for x in parts)
                if sizes[d.find(k)] == 1:
                    d.union(k, next(iter(others)))
                    merged = True
        if not merged:
            break
    return d, rev


def mechanism(instances, scope, joints, kinds, drive: int | None = None) -> dict:
    """Bodies, movable joints, gear meshes and (with a driving part) the speed of every body."""
    parts = [k for k, i in enumerate(instances) if i.role in ("part", "chain")]
    d, rev = rigid_bodies(parts, joints)
    gears = [j for j in joints if j.kind == "gear"]
    body = {k: d.find(k) for k in parts}
    bodies = collections.defaultdict(list)
    for k in parts:
        bodies[body[k]].append(k)
    big = {b for b, v in bodies.items() if len(v) >= 3}
    rel = collections.defaultdict(set)
    for a, b, ln in rev:
        ba, bb = body.get(a), body.get(b)
        if ba is not None and bb is not None and ba != bb:
            rel[(min(ba, bb), max(ba, bb))].add("turns" if True else "")
    meshes = []
    for g in gears:
        ta = kinds(instances[g.a]).teeth or _teeth_of(instances[g.a], scope)
        tb = kinds(instances[g.b]).teeth or _teeth_of(instances[g.b], scope)
        meshes.append(dict(a=g.a, b=g.b, teeth=[ta, tb], ratio=round(ta / tb, 4) if ta and tb else None))
    sizes = sorted((len(v) for v in bodies.values()), reverse=True)
    out = dict(bodies=len(bodies), bodies_of_3_or_more=len(big), largest_bodies=sizes[:8],
               moving_links=[dict(between=[f"#{min(bodies[x])}", f"#{min(bodies[y])}"], sizes=[len(bodies[x]), len(bodies[y])])
                             for (x, y) in rel if x in big and y in big][:30],
               gear_meshes=meshes[:60])
    if drive is not None and drive in body:
        speed = {body[drive]: 1.0}
        todo = [body[drive]]
        while todo:
            x = todo.pop()
            for m in meshes:
                ba, bb = body.get(m["a"]), body.get(m["b"])
                if not m["ratio"] or ba is None or bb is None:
                    continue
                for src, dst, r in ((ba, bb, m["ratio"]), (bb, ba, 1 / m["ratio"])):
                    if src == x and dst not in speed:
                        speed[dst] = -speed[src] * r
                        todo.append(dst)
        out["speeds"] = {f"#{min(bodies[b])}": round(v, 4) for b, v in speed.items()}
    return out


def _teeth_of(ins, scope):
    f = scope.file(ins.part)
    m = _TEETH.search(f.title) if f else None
    return int(m.group(1)) if m else 0
