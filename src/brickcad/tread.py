"""A tread or a chain laid round its wheels, link by link.

A loop of links is drawn as LDraw models draw it (42006's excavator, 42095's racer, 8838's chain drive): each
link a part of its own, its bar in the clips of the one before, its outer face away from the wheels. On a wheel
the hinges lie on the circle a wrapped loop makes of them - one link to a tooth of a sprocket, to two teeth of a
gear; between two wheels they lie on the line that touches both circles.

What this file does is the geometry: the way round the wheels (`way_round`), how many links it takes and where
each stands (`lay`). Session.tread() makes the parts.
"""
from __future__ import annotations

import math

import numpy as np

SPROCKET_TEETH = {"57519": 10, "57520": 6, "42529": 14}    # the sprockets of the 5-wide tread links: teeth
WIDE_PITCH, CHAIN_PITCH = 30.0, 16.0        # hinge to hinge: 57518 / 88323, and 3711 / 3873 (two gear teeth)
STRETCH_A_LINK = 0.1                        # LDU a hinge gives: a loop that much short of its way still goes on
TIGHT = 3.0                                 # LDU of slack that is no more than a real tread has anyway


def link_frame(rows) -> tuple:
    """From a link's connectors: where its bar's middle is, its pitch (bar to clips), and its own frame as the
    columns [towards the next link, along the hinge, outward]. LDraw's links agree on it: the clips hold the
    next link's bar, the hinge runs along x, the face that meets the ground looks along -y."""
    bars = [r for r in rows if r["what"] == "bar"]
    clips = [r for r in rows if r["what"] == "clip"]
    if not bars or not clips:
        return None
    hinge = np.asarray(bars[0]["axis"], float)
    hinge = hinge / np.linalg.norm(hinge)
    if hinge[int(np.argmax(np.abs(hinge)))] < 0:
        hinge = -hinge
    c0 = np.mean([np.asarray(r["at"], float) for r in clips], axis=0)
    b0 = np.asarray(bars[0]["at"], float)
    b0 = b0 - hinge * float((b0 - c0) @ hinge)          # the bar's middle, in the plane of the clips' middle
    d = c0 - b0
    d -= hinge * float(d @ hinge)
    pitch = float(np.linalg.norm(d))
    if pitch < 1.0:
        return None
    a1 = d / pitch
    return b0, pitch, np.column_stack([a1, hinge, np.cross(a1, hinge)])


def way_round(C, R) -> list:
    """The way round circles (centres C, radii R, in the plane), counter-clockwise: [(i, n_in, n_out)] - the loop
    comes onto wheel i where the outward normal is n_in and leaves it where it is n_out, for the next in the
    list. Found by going round once with the outward normal and asking which wheel reaches furthest that way;
    it changes hands only where a line touches two wheels. A wheel that lies inside the way is not in it, nor
    is one a straight run merely touches; one that stands out of a larger one twice is in it twice. [] when
    there is no way round (all of them inside one)."""
    n = len(C)
    angs = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = C[j] - C[i]
            D = float(np.linalg.norm(d))
            if D <= abs(R[i] - R[j]) + 1e-6:
                continue
            e = d / D
            c = (R[i] - R[j]) / D
            s_ = math.sqrt(max(0.0, 1.0 - c * c))
            for sg in (1.0, -1.0):
                nrm = e * c + sg * s_ * np.array([-e[1], e[0]])
                if float(np.array([-nrm[1], nrm[0]]) @ d) > 0:
                    angs.append(math.atan2(nrm[1], nrm[0]) % (2 * math.pi))
    angs = sorted(angs)
    angs = [a for k, a in enumerate(angs) if k == 0 or a - angs[k - 1] > 1e-9]
    if len(angs) < 2:
        return []
    reach = lambda a, i: float(C[i][0] * math.cos(a) + C[i][1] * math.sin(a)) + R[i]
    seq = []
    for k, a in enumerate(angs):
        b = angs[k + 1] if k + 1 < len(angs) else angs[0] + 2 * math.pi
        mid = (a + b) / 2
        w = max(range(n), key=lambda i: reach(mid, i))
        if seq and seq[-1][0] == w:
            seq[-1][2] = b
        else:
            seq.append([w, a, b])
    if len(seq) > 1 and seq[0][0] == seq[-1][0]:
        seq[0][1] = seq[-1][1] - 2 * math.pi
        seq.pop()
    if len(seq) < 2:
        return []
    unit = lambda a: np.array([math.cos(a), math.sin(a)])
    return [(w, unit(a), unit(b)) for w, a, b in seq]


def beside(C, R, pieces) -> dict:
    """For the wheels the loop is not wrapped round: how far each one's rim is from the nearest straight run
    that passes it (0: the run lies on it - a roller under a track), or None when no run passes it."""
    on = {pc[1] for pc in pieces if pc[0] == "arc"}
    out = {}
    for k in range(len(C)):
        if k in on:
            continue
        best = None
        for pc in pieces:
            if pc[0] != "run" or pc[3] < 1e-9:
                continue
            t = (pc[2] - pc[1]) / pc[3]
            along = float((C[k] - pc[1]) @ t)
            if not -1e-6 <= along <= pc[3] + 1e-6:
                continue
            nrm = np.array([t[1], -t[0]])                       # outward: to the right of the way
            gap = float((pc[1] - C[k]) @ nrm) - R[k]
            best = gap if best is None else min(best, gap)
        out[k] = best
    return out


def pieces_of(C, R, teeth, pitch) -> tuple:
    """The way round as its pieces, each with its length in links: ("arc", wheel, angle it begins at, angle it
    turns through, links) and ("run", from, to, length, links). And the sum of the links."""
    way = way_round(C, R)
    out, total = [], 0.0
    for k, (i, n_in, n_out) in enumerate(way):
        a_in, a_out = math.atan2(n_in[1], n_in[0]), math.atan2(n_out[1], n_out[0])
        turn = (a_out - a_in) % (2 * math.pi)
        cnt = turn / (2 * math.pi / teeth[i])
        out.append(("arc", i, a_in, turn, cnt))
        j = way[(k + 1) % len(way)][0]
        P0, P1 = C[i] + R[i] * n_out, C[j] + R[j] * n_out
        run = float(np.linalg.norm(P1 - P0))
        out.append(("run", P0, P1, run, run / pitch))
        total += cnt + run / pitch
    return out, total


def least_links(total: float, pitch: float) -> int:
    """The fewest links that go round a way of `total` links: a loop a hinge's play short of it still goes on."""
    return int(math.ceil(total / (1.0 + STRETCH_A_LINK / pitch) - 1e-9))


def lay(C, R, teeth, pitch, n: int | None = None) -> dict:
    """Hinge points of a loop of n links round the wheels (n=None: the fewest that go round), evenly along the
    way: what the loop is longer than its way is shared by all its hinges, as play is. -> dict(points, n, total
    (the way in links), pieces, on (wheel -> links on it)) or None when there is no way round."""
    pieces, total = pieces_of(C, R, teeth, pitch)
    if not pieces:
        return None
    least = least_links(total, pitch)
    n = least if n is None else int(n)

    def at(lam):
        lam %= total
        for pc in pieces:
            if lam <= pc[4] + 1e-12:
                f = lam / pc[4] if pc[4] > 1e-12 else 0.0
                if pc[0] == "arc":
                    a = pc[2] + pc[3] * f
                    return C[pc[1]] + R[pc[1]] * np.array([math.cos(a), math.sin(a)])
                return pc[1] + (pc[2] - pc[1]) * f
            lam -= pc[4]
        return at(0.0)
    # begin where the longest straight run begins: its links lie flat from the wheel it leaves
    lam0, best, acc = 0.0, -1.0, 0.0
    for pc in pieces:
        if pc[0] == "run" and pc[3] > best + 1e-9:
            lam0, best = acc, pc[3]
        acc += pc[4]
    on = {}
    for pc in pieces:
        if pc[0] == "arc":
            on[pc[1]] = on.get(pc[1], 0.0) + pc[4]
    return dict(points=[at(lam0 + k * total / n) for k in range(n)], n=n, total=total, least=least, pieces=pieces,
                on=on, beside=beside(C, R, pieces))


def tight_fit(C, R, teeth, pitch, n: int) -> dict | None:
    """For two wheels: how far apart their axles stand when a loop of n links, and one of n - 1, goes round
    tight. None for more wheels (there is no one distance to name) or when no such distance exists."""
    if len(C) != 2:
        return None
    e = C[1] - C[0]
    D0 = float(np.linalg.norm(e))
    e = e / D0

    def links_at(D):
        return pieces_of([C[0], C[0] + e * D], R, teeth, pitch)[1]

    def solve(want):
        lo, hi = abs(R[0] - R[1]) + 0.5, D0 + pitch * 2
        if not (links_at(lo) <= want <= links_at(hi)):
            return None
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if links_at(mid) < want else (lo, mid)
        return (lo + hi) / 2
    out = {}
    for key, cnt in (("with", n), ("or_with", n - 1)):
        D = solve(float(cnt))
        if D is not None and D > R[0] + R[1] + 4.0:             # (nearer than that the two rims meet)
            out[key] = dict(links=cnt, axles_apart_ldu=round(D, 1), that_is=round(D - D0, 1))
    return out or None


# ---------------------------------------------------------------------------------------------------------
# A loop as it is drawn, and its links moved along it: what a picture of the wheels turning needs. The loop is
# followed as drawn - the hinge points of the links in order, sag and all - not the way a taut one would take.

def find_loops(M: dict, frames: dict, wheels: list) -> list:
    """Loops of links among the placed links M (instance -> 4x4), each with its link_frame() in `frames`;
    `wheels`: (instance, centre, axis, radius, teeth) of the toothed wheels of the model. A loop is followed
    from link to link, out by one end and in by the nearest end of the next - eight links at least, back to
    the first. As models are drawn: the bar of the next in the clips of this one, a hair off or not; a link
    put in the other way round; a link missing at the seam of a generated tread (one empty slot to a link's
    length of gap); a link drawn twice in one place (the second rides with the first).
    -> [dict(links, slot (the slot each link stands in), B (the hinge point at the head of each slot), frames,
    ideal (the frame a link has in its slot by the hinge points alone), rel (what each link as drawn differs
    from it), u (the loop's axis), on (slot -> the wheel its hinge lies on), wheels: [(instance, centre, axis,
    slots a turn, which way the slots run for a turn about the axis)])]."""
    ks = list(M)
    if len(ks) < 8:
        return []
    from scipy.spatial import cKDTree
    E, pit = {}, {}
    for k in ks:
        b0, p, A = frames[k]
        bar = M[k][:3, :3] @ b0 + M[k][:3, 3]
        E[k] = (bar, bar + M[k][:3, :3] @ A[:, 0] * p)
        pit[k] = float(p)
    cen = np.array([(E[k][0] + E[k][1]) / 2 for k in ks])
    twin = {}
    for i, j in sorted(cKDTree(cen).query_pairs(0.3 * max(pit.values()))):
        if ks[i] not in twin and ks[j] not in twin:
            twin[ks[j]] = ks[i]
    own = [k for k in ks if k not in twin]
    pts = np.array([E[k][e] for k in own for e in (0, 1)])
    ends = cKDTree(pts)
    seen, out = set(), []
    for k0 in own:
        if k0 in seen:
            continue
        chain, cur, e_in = [(k0, 0)], k0, 0
        seen.add(k0)
        while True:
            x = E[cur][1 - e_in]
            way = x - E[cur][e_in]
            way = way / max(float(np.linalg.norm(way)), 1e-9)
            best = None
            for idx in ends.query_ball_point(x, 1.3 * pit[cur]):
                k2, e2 = own[idx // 2], idx % 2
                if k2 in seen:
                    continue
                d = float(np.linalg.norm(pts[idx] - x))
                if d > float(np.linalg.norm(E[k2][1 - e2] - x)):
                    continue                            # (its other end is the nearer one)
                if d > 0.5 * pit[cur] and float((pts[idx] - x) @ way) < 0.5 * d:
                    continue                            # (across a gap only straight on)
                if best is None or d < best[0]:
                    best = (d, k2, e2)
            if best is None:
                break
            _, cur, e_in = best
            chain.append((cur, e_in))
            seen.add(cur)
        if len(chain) < 8 or float(np.linalg.norm(E[cur][1 - e_in] - E[k0][0])) > 1.3 * pit[k0]:
            continue
        # the slots: one to a link, and one to every link's length of gap between two of them
        B, slot_of = [], {}
        for j, (k, e) in enumerate(chain):
            kp, ep = chain[j - 1]
            x, y = E[kp][1 - ep], E[k][e]
            d = float(np.linalg.norm(y - x))
            if d > 0.6 * pit[k]:
                g = max(1, round(d / pit[k]))
                B += [x + (y - x) * (i / g) for i in range(g)]
            slot_of[k] = len(B)
            B.append(y)
        B = np.array(B)
        n = len(B)
        links = [k for k, _ in chain] + [k for k in ks if twin.get(k) in slot_of]
        slot = [slot_of[twin.get(k, k)] for k in links]
        axes = [M[k][:3, :3] @ frames[k][2][:, 1] for k in links]
        u = np.sum([a_ if float(a_ @ axes[0]) >= 0 else -a_ for a_ in axes], axis=0)
        u = u / np.linalg.norm(u)
        on, used = {}, []
        for (kw, o, uw, r, nt) in wheels:
            uw = np.asarray(uw, float) / np.linalg.norm(uw)
            if abs(float(uw @ u)) < 0.99:
                continue
            v = B - np.asarray(o, float)
            ax = v @ uw
            rad = np.linalg.norm(v - np.outer(ax, uw), axis=1)
            # the hinges near its rim; of those, the ones wrapped round it stand at one radius - the file's own
            # (models are drawn with 48 to 51.7 LDU round the 10-tooth sprocket) - the rest lie on the runs
            near = [j for j in range(n) if abs(ax[j]) <= 20.0 and abs(rad[j] - r) <= 8.0]
            if len(near) < 2:
                continue
            low = sorted(rad[j] for j in near)
            r_own = float(np.median(low[:max(2, (len(low) + 1) // 2)]))
            js = [j for j in near if abs(rad[j] - r_own) <= 1.5 and (j not in on or abs(rad[j] - r_own) < on[j][1])]
            if len(js) < 2:
                continue
            # slots a turn: by the angle from one hinge on it to the next
            steps, dirn = [], 0.0
            for j in js:
                j1 = (j + 1) % n
                if j1 not in js:
                    continue
                a0, a1 = v[j] - ax[j] * uw, v[j1] - ax[j1] * uw
                ang = math.atan2(float(np.cross(a0, a1) @ uw), float(a0 @ a1))
                steps.append(abs(ang))
                dirn += ang
            if not steps:
                continue
            for j in js:
                on[j] = (len(used), abs(rad[j] - r_own))
            # (a sprocket takes a link to a tooth, a gear one to two teeth: of the two, the count the hinges
            # on it are spaced by; where the teeth are not known, that spacing alone)
            by_step = 2 * math.pi / float(np.mean(steps))
            cands = [c for c in (nt, nt / 2.0) if c >= 3 and abs(c - round(c)) < 1e-9] if nt else []
            per_turn = int(min(cands, key=lambda c: abs(c - by_step))) if cands else max(3, round(by_step))
            used.append((kw, np.asarray(o, float), uw, per_turn, 1.0 if dirn > 0 else -1.0))
        lp = dict(links=links, slot=slot, B=B, u=u, frames=[frames[k] for k in links], wheels=used,
                  on={j: w for j, (w, _) in on.items()})
        lp["ideal"] = [_slot_frame(lp, float(j), f) for j, f in zip(slot, lp["frames"])]
        lp["rel"] = [np.linalg.inv(lp["ideal"][i]) @ M[k] for i, k in enumerate(links)]
        out.append(lp)
    return out


def _slot_point(lp, sig: float) -> np.ndarray:
    """Where a hinge stands `sig` slots along the loop: between two hinges that lie on one wheel it goes round
    the wheel, elsewhere straight from one to the next."""
    n = len(lp["B"])
    j = int(math.floor(sig)) % n
    f = sig - math.floor(sig)
    j1 = (j + 1) % n
    P0, P1 = lp["B"][j], lp["B"][j1]
    if f < 1e-12:
        return P0
    w0, w1 = lp["on"].get(j), lp["on"].get(j1)
    if w0 is not None and w0 == w1:
        _, o, uw, _, _ = lp["wheels"][w0]
        a0, a1 = P0 - o, P1 - o
        h0, h1 = float(a0 @ uw), float(a1 @ uw)
        a0, a1 = a0 - h0 * uw, a1 - h1 * uw
        ang = math.atan2(float(np.cross(a0, a1) @ uw), float(a0 @ a1))
        r0, r1 = float(np.linalg.norm(a0)), float(np.linalg.norm(a1))
        c, s_ = math.cos(ang * f), math.sin(ang * f)
        e0 = a0 / max(r0, 1e-9)
        d = e0 * c + np.cross(uw, e0) * s_
        return o + d * (r0 + (r1 - r0) * f) + uw * (h0 + (h1 - h0) * f)
    return P0 + (P1 - P0) * f


def _slot_frame(lp, sig: float, frame) -> np.ndarray:
    """The 4x4 of a link whose bar stands `sig` slots along the loop and whose clips hold the next hinge."""
    b0, _, A = frame
    P0, P1 = _slot_point(lp, sig), _slot_point(lp, sig + 1.0)
    u = lp["u"]
    t = P1 - P0
    t = t - u * float(t @ u)
    t = t / max(float(np.linalg.norm(t)), 1e-9)
    R = np.column_stack([t, u, np.cross(t, u)]) @ A.T
    m = np.eye(4)
    m[:3, :3] = R
    m[:3, 3] = P0 - R @ b0
    return m


def advanced(lp, slots: float) -> dict:
    """Every link of the loop `slots` further along it (a whole number puts each where the slot so many on
    stands): instance -> 4x4."""
    return {k: _slot_frame(lp, lp["slot"][i] + slots, lp["frames"][i]) @ lp["rel"][i]
            for i, k in enumerate(lp["links"])}


def turned_about(R, u) -> float:
    """The angle (radians, -pi..pi) a rotation R turns about the axis u, taken as a turn about that axis."""
    R = np.asarray(R, float)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2.0
    c = (float(np.trace(R)) - 1.0) / 2.0
    ang = math.atan2(float(np.linalg.norm(v)), c)
    if float(np.linalg.norm(v)) < 1e-12:
        return ang if c > 0 else math.pi
    return ang if float(v @ np.asarray(u, float)) >= 0 else -ang
