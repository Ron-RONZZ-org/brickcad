"""A linkage in its plane, before a single part is placed: bars pinned to each other, pivots on the frame,
sliders on rails, one thing driven. Where everything goes over the drive, how far each point travels, what
stays level, and where it binds.

Bars are rigid pieces (an arm with three holes is one bar of three points); a point named in two bars is a pin
through both. Each bar has a place and a turn in the plane; the pins, the pivots, the rails and the drive are
equations on those, followed from the pose as drawn by Newton steps. Lengths are what the points as given
make them: 20 LDU from hole to hole on a beam."""
from __future__ import annotations

import math

import numpy as np

TOL = 1e-7


class _Sketch:
    def __init__(self, points, bars, ground, slides, drive):
        self.names = list(points)
        self.p0 = {k: np.asarray(v, float)[:2] for k, v in points.items()}
        bars = [list(b) for b in bars]
        for b in bars:
            for n in b:
                if n not in self.p0:
                    raise KeyError(f"bar {b} names the point {n!r}, which is not among the points")
        inbar = {n for b in bars for n in b}
        bars += [[n] for n in self.names if n not in inbar]         # a point of its own: a slider's block
        self.bars = bars
        self.c0 = [np.mean([self.p0[n] for n in b], axis=0) for b in bars]
        self.of = {}                                                # point -> the bars it is on
        for i, b in enumerate(bars):
            for n in b:
                self.of.setdefault(n, []).append(i)
        self.ground = [n for n in ground]
        self.slides = {}
        for n, spec in (slides or {}).items():
            if n not in self.p0:
                raise KeyError(f"slides names the point {n!r}, which is not among the points")
            if isinstance(spec, dict):
                a, b = spec["on"]
                if a not in self.p0 or b not in self.p0:
                    raise KeyError(f"the rail of {n} runs through {a} and {b}: both must be points")
                common = set(self.of[a]) & set(self.of[b])
                if not common:
                    raise ValueError(f"the rail of {n} runs through {a} and {b}: they must be on one bar (the piece "
                                     f"that carries the rail)")
                self.slides[n] = ("on", a, b, min(common))
            else:
                d = np.asarray(spec, float)[:2]
                if float(np.linalg.norm(d)) < 1e-9:
                    raise ValueError(f"the rail of {n} needs a direction [dx, dy]")
                self.slides[n] = ("fixed", d / float(np.linalg.norm(d)))
        self.drive = drive
        self.n = 3 * len(bars)

    def pos(self, x, name, bar=None):
        i = self.of[name][0] if bar is None else bar
        tx, ty, th = x[3 * i:3 * i + 3]
        c, s = math.cos(th), math.sin(th)
        v = self.p0[name] - self.c0[i]
        return self.c0[i] + np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]]) + np.array([tx, ty])

    def joints(self, x):
        r = []
        for n, bs in self.of.items():
            for j in bs[1:]:
                r += list(self.pos(x, n, bs[0]) - self.pos(x, n, j))
        for n in self.ground:
            r += list(self.pos(x, n) - self.p0[n])
        for n, spec in self.slides.items():
            if spec[0] == "fixed":
                d = spec[1]
                v = self.pos(x, n) - self.p0[n]
                r.append(float(d[0] * v[1] - d[1] * v[0]))
            else:
                _, a, b, bar = spec
                pa, pb = self.pos(x, a, bar), self.pos(x, b, bar)
                L = float(np.linalg.norm(self.p0[b] - self.p0[a])) or 1.0
                v, w = pb - pa, self.pos(x, n) - pa
                r.append(float(v[0] * w[1] - v[1] * w[0]) / L)
        return np.array(r, float)

    def driven(self, x, q):
        kind, what = next(iter(self.drive.items()))
        if kind == "turn":
            pivot, tip = what
            common = set(self.of[pivot]) & set(self.of[tip])
            if not common:
                raise ValueError(f"drive turn: {pivot} and {tip} must be on one bar (the crank)")
            return float(x[3 * min(common) + 2] - math.radians(q))
        if kind == "slide":
            spec = self.slides.get(what)
            if spec is None:
                raise ValueError(f"drive slide: {what} is not on a rail (name it in slides)")
            if spec[0] == "fixed":
                return float((self.pos(x, what) - self.p0[what]) @ spec[1] - q)
            _, a, b, bar = spec
            pa, pb = self.pos(x, a, bar), self.pos(x, b, bar)
            u = (pb - pa) / (float(np.linalg.norm(pb - pa)) or 1.0)
            u0 = (self.p0[b] - self.p0[a]) / (float(np.linalg.norm(self.p0[b] - self.p0[a])) or 1.0)
            return float((self.pos(x, what) - pa) @ u - (self.p0[what] - self.p0[a]) @ u0 - q)
        if kind == "length":
            a, b = what
            return float(np.linalg.norm(self.pos(x, a) - self.pos(x, b)) - np.linalg.norm(self.p0[a] - self.p0[b]) - q)
        raise ValueError('drive is {"turn": [pivot, tip]} (degrees), {"slide": point} or {"length": [p, q]} (LDU)')

    def res(self, x, q):
        return np.concatenate([self.joints(x), [self.driven(x, q)]])

    def jac(self, f, x):
        r0 = f(x)
        J = np.zeros((len(r0), len(x)))
        for k in range(len(x)):
            e = np.zeros(len(x)); e[k] = 1e-6
            J[:, k] = (f(x + e) - f(x - e)) / 2e-6
        return J, r0

    def solve(self, x, q):
        """The pose at drive q, from a pose near it: (pose, closed?)."""
        f = lambda y: self.res(y, q)
        for _ in range(40):
            J, r = self.jac(f, x)
            if float(np.abs(r).max()) < TOL:
                return x, True
            dx = np.linalg.lstsq(J, -r, rcond=1e-9)[0]
            big = float(np.abs(dx).max())
            if not np.isfinite(big):
                return x, False
            if big > 15.0:
                dx *= 15.0 / big
            x = x + dx
        return x, float(np.abs(self.res(x, q)).max()) < 1e-5


def sketch(points, bars, ground=(), slides=None, drive=None, by=None, steps=72, watch=None, picture=None,
           at=None) -> dict:
    """See mcp_server.linkage()."""
    if not drive or len(drive) != 1:
        return dict(error='drive is one of {"turn": [pivot, tip]} (by: degrees, counter-clockwise), {"slide": point} '
                          '(by: LDU along its rail) or {"length": [p, q]} (by: LDU longer)')
    try:
        sk = _Sketch(points, bars, ground, slides, drive)
        x0 = np.zeros(sk.n)
        sk.driven(x0, 0.0)
    except (KeyError, ValueError) as e:
        return dict(error=str(e).strip("'\""))
    kind = next(iter(drive))
    unit = "degrees" if kind == "turn" else "ldu"
    if by is None:
        by = [-360.0, 360.0] if kind == "turn" else [-200.0, 200.0]
    lo, hi = (min(0.0, float(by)), max(0.0, float(by))) if not isinstance(by, (list, tuple)) else \
        (min(float(by[0]), float(by[1])), max(float(by[0]), float(by[1])))
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    # what can move with the drive let go: one freedom is a mechanism, none a truss, more are loose ends
    Jj, _ = sk.jac(sk.joints, x0)
    sv = np.linalg.svd(Jj, compute_uv=False) if Jj.size else np.zeros(0)
    rank = int((sv > 1e-6 * max(1.0, float(sv.max()) if len(sv) else 1.0)).sum())
    lone = sum(1 for b in sk.bars if len(b) == 1)                 # (a single point has no turn of its own to count)
    free = sk.n - rank - lone
    out = dict(unit=unit, freedoms=free)
    if free <= 0:
        out["rigid"] = ("nothing can move: pins, pivots and rails hold every bar (a truss). Take one out, or let "
                        "a pivot slide")
        return out
    if free > 1:
        out["loose"] = (f"{free} freedoms where a mechanism has one: with the drive held something can still move "
                        f"(a bar on one pin swings, a block slides): what is shown is the least motion that follows "
                        f"the drive")
    step = max((hi - lo) / max(int(steps), 4), 1e-6)
    frames = {0.0: x0}
    ends = {}
    for sgn, lim in ((1.0, hi), (-1.0, lo)):
        x, q = x0.copy(), 0.0
        why = "reached"
        while abs(q - lim) > 1e-9:
            qn = q + sgn * min(step, abs(lim - q))
            xn, ok = sk.solve(x, qn)
            jump = float(np.abs(xn - x).max())
            if not ok or jump > 60.0 + 8.0 * step:
                a, b = q, qn                                 # the last place it closes: by halving
                for _ in range(12):
                    mid = (a + b) / 2
                    xm, okm = sk.solve(x, mid)
                    if okm and float(np.abs(xm - x).max()) <= 60.0 + 8.0 * step:
                        a, x = mid, xm
                    else:
                        b = mid
                q = a
                frames[round(q, 6)] = x
                why = ("it binds here: a dead point - bars in one line - or a bar that would have to stretch. "
                       "Nothing gets it further this way")
                break
            x, q = xn, qn
            frames[round(q, 6)] = x
        ends[sgn] = (q, why)
    qs = sorted(frames)
    out["asked"] = [round(lo, 3), round(hi, 3)]
    out["range"] = [round(ends[-1.0][0], 2), round(ends[1.0][0], 2)]
    out["ends"] = [dict(at=round(ends[-1.0][0], 2), why=ends[-1.0][1]), dict(at=round(ends[1.0][0], 2), why=ends[1.0][1])]
    P = {n: np.array([sk.pos(frames[q], n) for q in qs]) for n in sk.names}
    r2 = lambda v: [round(float(v[0]), 2) + 0.0, round(float(v[1]), 2) + 0.0]
    pts = {}
    for n in sk.names:
        path = P[n]
        if float(np.abs(path - path[0]).max()) < 1e-6:
            continue
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
        pts[n] = dict(start=r2(sk.p0[n]), at_range_low=r2(path[0]), at_range_high=r2(path[-1]),
                      x=[round(float(path[:, 0].min()), 2), round(float(path[:, 0].max()), 2)],
                      y=[round(float(path[:, 1].min()), 2), round(float(path[:, 1].max()), 2)],
                      path_ldu=round(float(seg.sum()), 1))
        i0 = qs.index(0.0)
        j = i0 + 1 if i0 + 1 < len(qs) else i0 - 1
        if j >= 0 and qs[j] != qs[i0]:
            pts[n]["per_unit_of_drive_at_start"] = round(float(np.linalg.norm(path[j] - path[i0])) / abs(qs[j] - qs[i0]), 4)
    out["points"] = pts
    out["still"] = [n for n in sk.names if n not in pts]
    rows = []
    for i, b in enumerate(sk.bars):
        th = np.degrees(np.array([frames[q][3 * i + 2] for q in qs]))
        if len(b) >= 2 and float(th.max() - th.min()) > 1e-4:
            rows.append(dict(bar=b, turns_deg=[round(float(th.min()), 2), round(float(th.max()), 2)],
                             swing_deg=round(float(th.max() - th.min()), 2)))
    out["bars"] = rows
    if watch:
        ws = []
        for a, b in watch:
            if a not in P or b not in P:
                ws.append(dict(pair=[a, b], error="not points of the sketch"))
                continue
            v = P[b] - P[a]
            ang = np.degrees(np.unwrap(np.arctan2(v[:, 1], v[:, 0])))
            d = np.linalg.norm(v, axis=1)
            ws.append(dict(pair=[a, b], angle_deg=[round(float(ang.min()), 2), round(float(ang.max()), 2)],
                           stays_level=bool(float(ang.max() - ang.min()) < 0.05),
                           apart_ldu=[round(float(d.min()), 2), round(float(d.max()), 2)]))
        out["watch"] = ws
    # where it goes hard: the fastest any point runs for a unit of the drive (near a dead point of the
    # driver a little drive throws the rest a long way - or, read the other way, the load holds the driver)
    if len(qs) > 2:
        rate = np.zeros(len(qs) - 1)
        for n in sk.names:
            rate = np.maximum(rate, np.linalg.norm(np.diff(P[n], axis=0), axis=1) / np.maximum(np.abs(np.diff(qs)), 1e-12))
        k = int(np.argmax(rate))
        out["fastest"] = dict(ldu_per_unit=round(float(rate[k]), 3), at=round((qs[k] + qs[k + 1]) / 2, 2),
                              slowest_ldu_per_unit=round(float(rate.min()), 3),
                              what="the most and the least any point moves for one unit of the drive: where it is "
                                   "most, the drive works hardest; where it is next to nothing the linkage stands "
                                   "near a dead point")
    if at is not None:
        # every point's place at the drive values asked for: the pose to build it in, hole by hole
        poses = []
        for q in (at if isinstance(at, (list, tuple)) else [at]):
            q = float(q)
            if q < qs[0] - 1e-9 or q > qs[-1] + 1e-9:
                poses.append(dict(at=q, error=f"outside the range it goes ({out['range'][0]} to {out['range'][1]})"))
                continue
            near = min(qs, key=lambda v: abs(v - q))
            x, ok = sk.solve(frames[near], q)
            poses.append(dict(at=q, points={n: r2(sk.pos(x, n)) for n in sk.names}) if ok else dict(at=q, error="it does not close there"))
        out["poses"] = poses
    if picture:
        try:
            out["picture"] = _draw(sk, frames, qs, P, picture)
        except Exception as e:
            out["picture_error"] = str(e)[:120]
    return out


def _draw(sk, frames, qs, P, path, size=(720, 520)):
    from PIL import Image, ImageDraw
    allp = np.vstack(list(P.values()))
    lo, hi = allp.min(0) - 20.0, allp.max(0) + 20.0
    sc = min((size[0] - 40) / max(hi[0] - lo[0], 1.0), (size[1] - 40) / max(hi[1] - lo[1], 1.0))
    px = lambda p: (20 + (p[0] - lo[0]) * sc, size[1] - 20 - (p[1] - lo[1]) * sc)
    img = Image.new("RGB", size, (255, 255, 255))
    d = ImageDraw.Draw(img)
    for n, path_ in P.items():
        if float(np.abs(path_ - path_[0]).max()) > 1e-6:
            d.line([px(p) for p in path_], fill=(170, 170, 170), width=1)
    for q, col, w in ((qs[0], (40, 90, 200), 2), (qs[-1], (200, 60, 40), 2), (0.0, (20, 20, 20), 3)):
        x = frames[q]
        for i, b in enumerate(sk.bars):
            if len(b) >= 2:
                pts = [px(sk.pos(x, n, i)) for n in b]
                d.line(pts + ([pts[0]] if len(b) > 2 else []), fill=col, width=w)
    for n in sk.names:
        p = px(sk.p0[n])
        if n in sk.ground:
            d.polygon([(p[0], p[1]), (p[0] - 7, p[1] + 11), (p[0] + 7, p[1] + 11)], outline=(20, 20, 20), fill=(210, 210, 210))
        d.ellipse([p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3], fill=(20, 20, 20))
        d.text((p[0] + 5, p[1] - 14), str(n), fill=(20, 20, 20))
    d.text((10, 6), f"black: as drawn   blue: drive at {qs[0]:g}   red: at {qs[-1]:g}   grey: the points' paths", fill=(60, 60, 60))
    img.save(path)
    return str(path)


def plan_fourbar(swing_deg=(60.0, 100.0), crank=(20.0, 40.0), rocker=(40.0, 60.0, 80.0), rod=None,
                 across_step=20.0, up_step=20.0, reach=(200.0, 120.0), min_transmission_deg=35.0, limit=12) -> dict:
    """Four-bars in which a crank goes all the way round and a rocker swings to and fro by an angle in the
    range asked: crank, rod and rocker lengths and where the rocker's pivot stands from the crank's, on the
    grid given. By the triangle at the two dead points (crank and rod in one line), not by trying."""
    lo_s, hi_s = float(min(swing_deg)), float(max(swing_deg))
    rods = [float(v) for v in (rod if rod else range(40, 261, 20))]
    acos = lambda v: math.degrees(math.acos(max(-1.0, min(1.0, v))))
    rows = []
    nx, ny = int(float(reach[0]) // across_step), int(float(reach[1]) // up_step)
    for a in (float(v) for v in crank):
        for c in (float(v) for v in rocker):
            for b in rods:
                for ix in range(0, nx + 1):
                    for iy in range(-ny, ny + 1):
                        gx, gy = ix * across_step, iy * up_step
                        g = math.hypot(gx, gy)
                        if g < 19.9 or (ix == 0 and iy < 0):
                            continue                           # (straight below is straight above, mirrored)
                        # the crank goes round, the rocker does not: the crank the shortest, and with any
                        # other bar no longer than the remaining two together
                        if a >= min(b, c, g) or a + g > b + c or a + b > g + c or a + c > g + b:
                            continue
                        p1 = acos((g * g + c * c - (b + a) ** 2) / (2 * g * c))
                        p2 = acos((g * g + c * c - (b - a) ** 2) / (2 * g * c))
                        swing = p1 - p2
                        if not (lo_s - 1e-9 <= swing <= hi_s + 1e-9):
                            continue
                        mu_lo = acos((b * b + c * c - (g - a) ** 2) / (2 * b * c))
                        mu_hi = acos((b * b + c * c - (g + a) ** 2) / (2 * b * c))
                        grip = min(mu_lo, 180.0 - mu_hi)
                        if grip < min_transmission_deg:
                            continue
                        b1 = acos((g * g + (b + a) ** 2 - c * c) / (2 * g * (b + a)))
                        b2 = acos((g * g + (b - a) ** 2 - c * c) / (2 * g * (b - a)))
                        d = abs(b1 - b2)
                        alpha = math.degrees(math.atan2(-gy, -gx))               # from the rocker's pivot to the crank's
                        for s in (1.0, -1.0):
                            frm, to = alpha + s * p2, alpha + s * p1
                            norm = lambda v: round(((v + 180.0) % 360.0) - 180.0, 1)
                            # the pose with the crank along +x, for linkage()
                            B = np.array([a, 0.0]); D = np.array([gx, gy], float)
                            e = float(np.linalg.norm(D - B))
                            k = (b * b - c * c + e * e) / (2 * e)
                            h = math.sqrt(max(b * b - k * k, 0.0))
                            ex = (D - B) / e
                            C = B + k * ex + s * h * np.array([ex[1], -ex[0]])
                            rows.append(dict(
                                crank_ldu=a, rod_ldu=b, rocker_ldu=c, rocker_pivot_from_crank_pivot=[gx, gy],
                                swing_deg=round(swing, 1), rocker_between_deg=[norm(frm), norm(to)],
                                transmission_deg=round(grip, 1), crank_deg_out_and_back=[round(180.0 + d, 1), round(180.0 - d, 1)],
                                size_ldu=round(g + b, 1),
                                sketch=dict(points=dict(A=[0.0, 0.0], B=[a, 0.0], C=[round(float(C[0]), 3), round(float(C[1]), 3)],
                                                        D=[gx, gy]),
                                            bars=[["A", "B"], ["B", "C"], ["C", "D"]], ground=["A", "D"],
                                            drive={"turn": ["A", "B"]}, by=[0, 360])))
    # (the grip in bands of five degrees, the more compact first within a band: a rod of eleven studs that
    # grips one degree better than one of four is no better plan)
    rows.sort(key=lambda r: (-int(r["transmission_deg"] // 5), r["size_ldu"], -r["transmission_deg"]))
    seen, out = set(), []
    for r in rows:
        key = (r["crank_ldu"], r["rod_ldu"], r["rocker_ldu"], tuple(r["rocker_pivot_from_crank_pivot"]))
        if key in seen:
            # (the same four lengths closed the other way round: kept beside the first, once)
            if any(o.get("_key") == key and "also_between_deg" not in o for o in out):
                next(o for o in out if o.get("_key") == key)["also_between_deg"] = r["rocker_between_deg"]
            continue
        seen.add(key)
        r["_key"] = key
        out.append(r)
        if len(out) >= limit:
            break
    for r in out:
        r.pop("_key", None)
    return dict(found=len(seen) if len(out) < limit else f"{limit} of {len({(r['crank_ldu'], r['rod_ldu'], r['rocker_ldu'], tuple(r['rocker_pivot_from_crank_pivot'])) for r in rows})}",
                plans=out,
                what="crank A-B turns about A, the rod B-C pulls the rocker C-D about D. `rocker_between_deg`: the way "
                     "the rocker points from its pivot at its two ends (counter-clockwise from +x, y up; "
                     "`also_between_deg`: closed the other way round); `transmission_deg`: the least angle between rod "
                     "and rocker on the way (under 40 it goes stiff, at 0 it locks); `crank_deg_out_and_back`: how much "
                     "of the crank's turn each way of the swing takes. linkage(**plan['sketch']) shows it move; an arm "
                     "fixed to the rocker's axle swings as the rocker does, turned by whatever angle it is fixed at "
                     "(quarter turns, on a cross axle)") if out else \
        dict(found=0, plans=[], why="no crank and rocker on this grid swings that much with that good a grip: widen "
                                    "swing_deg, allow longer rods or rockers, a finer grid (up_step=8 for pivots in "
                                    "bricks on plates), or a lower min_transmission_deg")
