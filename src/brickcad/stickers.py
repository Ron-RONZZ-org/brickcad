"""Stickers: a film printed with a picture and stuck on a face of a part - LEGO's way of putting a shop's name over
its door, a house number, a dial on a dashboard, a number plate.

In the file a sticker is what LDraw makes of one: a part of its own, 0.25 LDU thick, its back on the face (y = 0)
and its printed front at y = -0.25, the picture laid on by a TEXMAP PLANAR line - its top toward +z, its left
toward -x. LDraw's library has 2,767 stickers of official sets (`library_stickers`, found by size and words);
brickcad draws new ones (text, shapes, a picture) and carries each in the model's own file: the sticker as an
embedded part (`sticker-<words>-<hash>.dat`, how it was drawn in a `0 !BRICKCAD STICKER` line) and its picture as
a `0 !DATA` block - so other LDraw programs that read TEXMAP show it, and the rest draw the plain film.

A sticker is no solid (ldraw.role 'sticker'): it holds nothing and is in nothing's way. It goes with the part it is
stuck on (the session keeps which: `0 !BRICKCAD STUCK <sticker> <part>`).

Units: LDU (1 stud = 20 LDU = 8 mm; 1 LDU = 0.4 mm). A face's own frame: `right` and `up` as a person reads a
sticker on it - up is up the face (the model's top) on a wall or a slope, toward the back on a face that looks up;
`n` out of the part."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import subprocess
from pathlib import Path

import numpy as np

THICK = 0.25                    # LDraw's stickers: 0.25 LDU thick
MARGIN = 1.0                    # how far a sticker stands in from the edge of its face (LEGO's: 0.1 stud short)
LDU_MM = 0.4
PREFIX = "sticker-"             # the stickers brickcad draws: sticker-<words>-<hash>.dat and .png
RECIPE_TAG = "0 !BRICKCAD STICKER "
MAX_PX = 2048                   # the longer side of a sticker's picture, at most
MIN_SIDE = 6.0                  # a face narrower than this (LDU, 2.4 mm) takes no sticker: a strip beside a stud, a rim


# ---------------------------------------------------------------- colours

def rgba(lib, spec, default=(0, 0, 0, 255)) -> tuple:
    """A colour for drawing: an LDraw colour (name or code: "White", "Dark_Red", 15), "#RRGGBB" or "#RRGGBBAA",
    "clear"/"none"/"transparent" or Trans_Clear (nothing: the film or the part shows)."""
    if spec is None or spec == "":
        return default
    if isinstance(spec, (list, tuple)) and len(spec) in (3, 4):
        v = [int(x) for x in spec]
        return tuple(v + [255] * (4 - len(v)))
    s = str(spec).strip()
    if s.lower() in ("clear", "none", "transparent"):
        return (0, 0, 0, 0)
    if s.startswith("#") and len(s) in (7, 9):
        try:
            v = [int(s[i:i + 2], 16) for i in range(1, len(s), 2)]
            return tuple(v + [255] * (4 - len(v)))
        except ValueError:
            pass
    code = lib.colours.find(s)
    c = lib.colours.get(code)
    if c.name.lower() == "trans_clear":
        return (0, 0, 0, 0)                 # (a clear film: printed on it, nothing; the part shows through)
    return (*c.rgb, 255)


def colour_code(lib, spec) -> int:
    """The LDraw colour a sticker's film is placed in (its edge and back): a colour name or code; "#RRGGBB" is
    LDraw's direct colour; clear is Trans_Clear."""
    if isinstance(spec, (list, tuple)) and len(spec) in (3, 4):
        r_, g_, b_ = (int(x) & 255 for x in spec[:3])
        return 0x2000000 | (r_ << 16) | (g_ << 8) | b_
    s = str(spec).strip()
    if s.lower() in ("clear", "none", "transparent"):
        return lib.colours.find("Trans_Clear")
    if s.startswith("#") and len(s) >= 7:
        return 0x2000000 | int(s[1:7], 16)
    return lib.colours.find(s)


# ---------------------------------------------------------------- faces

def frame_of(n) -> tuple[np.ndarray, np.ndarray]:
    """(up, right) on a face with outward normal n, as a person reads a sticker on it (see the module's notes)."""
    n = np.asarray(n, float)
    if abs(n[1]) < 0.985:
        up = np.array([0.0, -1.0, 0.0]) - n * (-n[1])
    else:
        up = np.array([0.0, 0.0, 1.0])
        up = up - n * (up @ n)
    up /= max(np.linalg.norm(up), 1e-12)
    right = np.cross(up, n)
    right /= max(np.linalg.norm(right), 1e-12)
    return up, right


def _raster(tri2, lo, res, out):
    """Mark in `out` (rows along y, columns along x) the cells whose middles lie in the 2D triangles."""
    H, W = out.shape
    for t in tri2:
        mn, mx = t.min(0), t.max(0)
        j0, j1 = max(int(np.floor((mn[0] - lo[0]) / res)), 0), min(int(np.ceil((mx[0] - lo[0]) / res)), W)
        i0, i1 = max(int(np.floor((mn[1] - lo[1]) / res)), 0), min(int(np.ceil((mx[1] - lo[1]) / res)), H)
        if j1 <= j0 or i1 <= i0:
            continue
        (x0, y0), (x1, y1), (x2, y2) = t
        d = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(d) < 1e-9:
            continue
        X, Y = np.meshgrid(lo[0] + (np.arange(j0, j1) + 0.5) * res, lo[1] + (np.arange(i0, i1) + 0.5) * res)
        a = ((y1 - y2) * (X - x2) + (x2 - x1) * (Y - y2)) / d
        b = ((y2 - y0) * (X - x2) + (x0 - x2) * (Y - y2)) / d
        out[i0:i1, j0:j1] |= (a >= -1e-6) & (b >= -1e-6) & (1 - a - b >= -1e-6)


def _grow(m, k=1):
    g = m.copy()
    for _ in range(k):
        h = g.copy()
        h[1:] |= g[:-1]; h[:-1] |= g[1:]; h[:, 1:] |= g[:, :-1]; h[:, :-1] |= g[:, 1:]
        g = h
    return g


def largest_rect(free: np.ndarray):
    """(rows i0:i1, cols j0:j1) of the largest rectangle of True cells, or None. Of rectangles as large, the one
    nearest the middle."""
    H, W = free.shape
    heights = np.zeros(W, int)
    best_a, best, best_d = 0, None, 0.0
    ci, cj = H / 2, W / 2
    for i in range(H):
        heights = np.where(free[i], heights + 1, 0)
        stack = []
        for j in range(W + 1):
            h = int(heights[j]) if j < W else 0
            start = j
            while stack and stack[-1][1] >= h:
                s, sh = stack.pop()
                a = sh * (j - s)
                if a >= best_a and a > 0:
                    d = abs((i + 1 - sh / 2) - ci) + abs((s + j) / 2 - cj)
                    if a > best_a or d < best_d:
                        best_a, best, best_d = a, (i + 1 - sh, i + 1, s, j), d
                start = s
            stack.append((start, h))
    return best


def faces_of(flat, R=None, top_n: int = 12) -> list[dict]:
    """The flat faces of a part a sticker can go on, its geometry turned by R (3x3: the part's turn in the model;
    positions from the part's origin): for each face its outward normal `n`, reading frame `up`/`right`, plane
    offset `d` (a point p is on it where p.n = d), its bounds and area, and `rect` - the largest rectangle on it
    that nothing of the part stands in front of (studs, a wall rising from it) - in (right, up) coordinates
    [x0, y0, x1, y1]. Inner faces (a brick's walls inside, a hole's sides) have the part in front of them and are
    left out. Largest free rectangle first."""
    R = np.eye(3) if R is None else np.asarray(R, float)[:3, :3]
    T = np.asarray(flat.tris, float)
    if not len(T):
        return []
    T = (T.reshape(-1, 3) @ R.T).reshape(-1, 3, 3)
    if np.linalg.det(R) < 0:
        T = T[:, [0, 2, 1]]
    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    a2 = np.linalg.norm(nrm, axis=1)
    good = a2 > 1e-6
    n = np.zeros_like(nrm)
    n[good] = nrm[good] / a2[good, None]
    ok = np.asarray(flat.tri_ok, bool)
    c0 = T.reshape(-1, 3).mean(0)
    flip = ~ok & (((T.mean(1) - c0) * n).sum(1) < 0)       # (wound either way: the side away from the middle)
    n[flip] *= -1
    d = (T[:, 0] * n).sum(1)
    key = np.concatenate([np.round(n, 2), np.round(d, 1)[:, None]], 1)
    key[good == False] = np.nan                            # noqa: E712
    out = []
    uniq, inv = np.unique(np.nan_to_num(key, nan=1e9), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    areas = np.bincount(inv, weights=a2 / 2, minlength=len(uniq))
    order = np.argsort(-areas)
    lo_all, hi_all = T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0)
    for g in order[:60]:
        if areas[g] < MIN_SIDE * MIN_SIDE or uniq[g][0] > 1e8:
            continue
        sel = inv == g
        nn = (n[sel] * (a2[sel, None])).sum(0)
        nn /= max(np.linalg.norm(nn), 1e-12)
        dd = float((d[sel] * a2[sel]).sum() / a2[sel].sum())
        up, right = frame_of(nn)
        B = np.stack([right, up], 1)                         # 3x2
        P2 = (T[sel].reshape(-1, 3) @ B).reshape(-1, 3, 2)
        lo, hi = P2.reshape(-1, 2).min(0), P2.reshape(-1, 2).max(0)
        ext = hi - lo
        if ext.min() < MIN_SIDE:
            continue
        res = max(0.25, float(ext.max()) / 160.0)
        pad = 6.0                                            # (a look past the face's edges: what rises round it)
        lg = lo - pad
        W, H = max(1, int(math.ceil((ext[0] + 2 * pad) / res))), max(1, int(math.ceil((ext[1] + 2 * pad) / res)))
        surf = np.zeros((H, W), bool)
        _raster(P2, lg, res, surf)
        # the part in front of the face: what stands on it (studs, walls), or what it looks into (an inner face)
        s = T @ nn - dd                                      # (N, 3) heights over the plane
        front = (s.max(1) > 0.05) & good
        blocked = np.zeros((H, W), bool)
        tall = np.zeros((H, W), bool)
        if front.any():
            F2 = (T[front].reshape(-1, 3) @ B).reshape(-1, 3, 2)
            inb = (F2.max(1) >= lg).all(1) & (F2.min(1) <= hi + pad).all(1)
            if inb.any():
                _raster(F2[inb], lg, res, blocked)
                hig = (s[front].max(1) > 2.5) & inb
                if hig.any():
                    _raster(F2[hig], lg, res, tall)
        blocked0 = blocked
        blocked = _grow(blocked, 1)
        free = surf & ~_grow(~surf, 1) & ~blocked
        r = largest_rect(free)
        if r is None:
            continue
        i0, i1, j0, j1 = r
        pc = int(pad / res) + 1
        if (R.T @ nn)[1] > 0.9 and tall[i0:i1, max(0, j0 - pc):j0].any() and tall[i0:i1, j1:j1 + pc].any() and \
                tall[max(0, i0 - pc):i0, j0:j1].any() and tall[i1:i1 + pc, j0:j1].any():
            continue                    # looking down into the part, walled in all round: its hollow underside
        rect = [float(lg[0] + j0 * res), float(lg[1] + i0 * res), float(lg[0] + j1 * res), float(lg[1] + i1 * res)]
        if rect[2] - rect[0] < MIN_SIDE or rect[3] - rect[1] < MIN_SIDE or max(rect[2] - rect[0], rect[3] - rect[1]) < 10:
            continue                                         # (a stud's top: no place for a sticker)
        # studs (or the like) standing on the face round its free area: a sticker goes between them (what stands
        # along an edge of the face, or on another patch of the same plane, breaks nothing)
        gg = int(4.0 / res) + 1
        near_ = (surf & ~_grow(~surf, 2))[max(0, i0 - gg):i1 + gg, max(0, j0 - gg):j1 + gg]
        studs_in_front = bool(blocked0[max(0, i0 - gg):i1 + gg, max(0, j0 - gg):j1 + gg][near_].mean() > 0.05) \
            if near_.any() else False
        out.append(dict(n=nn, up=up, right=right, d=dd, rect=rect, bounds=[float(lo[0]), float(lo[1]), float(hi[0]),
                                                                           float(hi[1])],
                        area=float(areas[g]), free_area=float((rect[2] - rect[0]) * (rect[3] - rect[1])),
                        broken=studs_in_front))
    out.sort(key=lambda f: (f["broken"], -f["free_area"]))
    return _name_faces(out[:top_n])


MIN_RADIUS = 9.0                # a round face narrower than this (LDU) takes no sticker: a stud, a bar, a pin, the
                                # tubes under a brick (8.15)
MAX_WRAP = 150.0                # degrees: the most of a round face a sticker made to fit it wraps (no more is seen at once)


def _rot(v, a, th: float):
    """v (square to the unit axis a) turned by th radians about a, right-handed."""
    return v * math.cos(th) + np.cross(a, v) * math.sin(th)


def _bands(T, n, good, a) -> list[dict]:
    """The bands of a cylinder about axis a (unit) the triangles T (outward normals n) make: triangles square to a
    that share an edge and turn by less than 35 degrees, fitted by a circle (its middle and radius from their
    planes: n.c + r = n.p, as a 16-sided LDraw cylinder's flat sides lie). Outward ones only (a hole's or a tube's
    inside looks toward its axis)."""
    side = good & (np.abs(n @ a) < 0.03)
    idx = np.nonzero(side)[0]
    if len(idx) < 4:
        return []
    e1 = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    nn = n[idx]
    keyv = np.round(T[idx] * 20).astype(np.int64)
    parent = list(range(len(idx)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    edges: dict = {}
    for j in range(len(idx)):
        vs = [tuple(keyv[j, q]) for q in range(3)]
        for q in range(3):
            e = (vs[q], vs[(q + 1) % 3])
            edges.setdefault(e if e[0] <= e[1] else (e[1], e[0]), []).append(j)
    for js in edges.values():
        for p_ in range(len(js)):
            for q_ in range(p_ + 1, len(js)):
                if float(nn[js[p_]] @ nn[js[q_]]) > 0.82:
                    ra, rb = find(js[p_]), find(js[q_])
                    if ra != rb:
                        parent[ra] = rb
    groups: dict = {}
    for j in range(len(idx)):
        groups.setdefault(find(j), []).append(j)
    n2 = np.stack([nn @ e1, nn @ e2], 1)
    n2 /= np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-12)
    d = (T[idx, 0] * nn).sum(1)
    area = np.linalg.norm(np.cross(T[idx, 1] - T[idx, 0], T[idx, 2] - T[idx, 0]), axis=1) / 2
    bands: list = []
    for js in groups.values():
        if len(js) < 4:
            continue
        js = np.asarray(js)
        th = np.sort(np.arctan2(n2[js, 1], n2[js, 0]))
        gaps = np.diff(np.concatenate([th, [th[0] + 2 * math.pi]]))
        if 2 * math.pi - gaps.max() < math.radians(25):
            continue                                        # (a flat strip, or one only a little bent)
        keep = js
        sol = None
        for _ in range(2):
            A = np.concatenate([n2[keep], np.ones((len(keep), 1))], 1)
            wt = np.sqrt(area[keep])[:, None]
            sol, *_ = np.linalg.lstsq(A * wt, d[keep] * wt[:, 0], rcond=None)
            res = np.abs(np.concatenate([n2[js], np.ones((len(js), 1))], 1) @ sol - d[js])
            keep2 = js[res < max(0.3, 0.02 * abs(sol[2]))]
            if len(keep2) < 0.6 * len(js) or len(keep2) < 4:
                sol = None
                break
            keep = keep2
        if sol is None or sol[2] < MIN_RADIUS * 0.9:
            continue
        cx, cy = float(sol[0]), float(sol[1])
        P = T[idx[keep]].reshape(-1, 3)
        rv = float(np.median(np.hypot(P @ e1 - cx, P @ e2 - cy)))
        if rv < MIN_RADIUS:
            continue
        for b in bands:
            if abs(b["cx"] - cx) < 0.3 and abs(b["cy"] - cy) < 0.3 and abs(b["r"] - rv) < 0.3:
                b["tris"] = np.concatenate([b["tris"], idx[keep]])
                break
        else:
            bands.append(dict(cx=cx, cy=cy, r=rv, tris=idx[keep], e1=e1, e2=e2))
    return bands


def round_faces_of(flat, R=None, top_n: int = 4) -> list[dict]:
    """The round faces of a part a sticker can wrap (the side of a round brick, a tank, a curved slope): bands of
    a cylinder about one of the part's own axes, its geometry turned by R as faces_of has it. For each: `kind`
    'round', `axis` (unit), `c` (a point on the axis, from the part's origin), `r` (the radius), `along` - 'up' on
    an upright one (a sticker's up is up its axis), 'right' on one that lies (a sticker's right is along the axis,
    its up round it) - `n` (out of it at the middle of its free area), `up`/`right` there, and `rect`: the largest
    area on it nothing of the part stands out of, unrolled - [x0, y0, x1, y1] along right and up, the length round
    it measured from `n` - at most MAX_WRAP degrees of it (`rect_all`: all of it)."""
    R = np.eye(3) if R is None else np.asarray(R, float)[:3, :3]
    T = np.asarray(flat.tris, float)
    if not len(T):
        return []
    T = (T.reshape(-1, 3) @ R.T).reshape(-1, 3, 3)
    if np.linalg.det(R) < 0:
        T = T[:, [0, 2, 1]]
    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    a2 = np.linalg.norm(nrm, axis=1)
    good = a2 > 1e-6
    n = np.zeros_like(nrm)
    n[good] = nrm[good] / a2[good, None]
    ok = np.asarray(flat.tri_ok, bool)
    c0 = T.reshape(-1, 3).mean(0)
    flip = ~ok & (((T.mean(1) - c0) * n).sum(1) < 0)
    n[flip] *= -1
    out = []
    for k in range(3):
        a = R[:, k] / max(np.linalg.norm(R[:, k]), 1e-12)
        for b in _bands(T, n, good, a):
            f = _round_face(T, a, b)
            if f is not None:
                out.append(f)
    out.sort(key=lambda f: -f["free_area"])
    return out[:top_n]


def _round_face(T, a, b) -> dict | None:
    """A band of a cylinder (_bands) as a face a sticker wraps, or None where nothing of it is free enough."""
    rv = b["r"]
    c3 = b["cx"] * b["e1"] + b["cy"] * b["e2"]
    n0 = None
    for v in ((0.0, 0.0, -1.0), (0.0, -1.0, 0.0), tuple(b["e1"])):
        v = np.asarray(v, float)
        p = v - a * (v @ a)
        if np.linalg.norm(p) > 0.3:
            n0 = p / np.linalg.norm(p)
            break
    t0 = np.cross(a, n0)

    def unroll(P):                                       # (..., 3) -> (..., 2): length round it from n0, along a
        q = P - c3
        h = q @ a
        th = np.arctan2(q @ t0, q @ n0)
        return th, h
    band = T[b["tris"]]
    th_b, h_b = unroll(band)
    hlo, hhi = float(h_b.min()), float(h_b.max())
    if hhi - hlo < MIN_SIDE:
        return None
    span = 2 * math.pi * rv
    pad = 6.0
    res = max(0.25, max(span, hhi - hlo) / 200.0)
    lg = np.array([-math.pi * rv, hlo - pad])
    W, H = max(1, int(math.ceil(span / res))), max(1, int(math.ceil((hhi - hlo + 2 * pad) / res)))

    def tri2(th, h):
        # (m, 3) angles and heights -> 2D triangles in (length round, along), each unwrapped from its first point;
        # one that runs over the back (past +-pi) drawn on both sides
        d_ = (th - th[:, :1] + math.pi) % (2 * math.pi) - math.pi
        th_ = th[:, :1] + d_
        t2 = np.stack([th_ * rv, h], -1)
        over = (th_.max(1) > math.pi) | (th_.min(1) < -math.pi)
        extra = t2[over].copy()
        extra[..., 0] -= np.sign(extra[..., 0].mean(1, keepdims=True)) * span
        return np.concatenate([t2, extra]) if len(extra) else t2
    surf = np.zeros((H, W), bool)
    _raster(tri2(th_b, h_b), lg, res, surf)
    # what of the part stands out of the cylinder (studs on its side, a rim, a frame round it): a sticker goes
    # between
    q = T - c3
    hq = q @ a
    radial = np.linalg.norm(q - hq[..., None] * a, axis=-1)
    outside = (radial.max(1) > rv + 0.1) & (radial.min(1) < rv + 12.0) & (hq.max(1) >= hlo - pad) & \
        (hq.min(1) <= hhi + pad)
    blocked = np.zeros((H, W), bool)
    if outside.any():
        th_o, h_o = unroll(T[outside])
        _raster(tri2(th_o, h_o), lg, res, blocked)
    free = surf & ~_grow(~surf, 1) & ~_grow(blocked, 1)
    r = largest_rect(free)
    if r is None:
        return None
    i0, i1, j0, j1 = r
    s0, s1 = float(lg[0] + j0 * res), float(lg[0] + j1 * res)
    h0, h1 = float(lg[1] + i0 * res), float(lg[1] + i1 * res)
    if s1 - s0 < 10 or h1 - h0 < MIN_SIDE:
        return None
    wmax = rv * math.radians(MAX_WRAP)
    if s1 - s0 > wmax:
        sc = min(max(0.0, s0 + wmax / 2), s1 - wmax / 2)     # (the front's or the top's side of it, as far as it goes)
        t0_, t1_ = sc - wmax / 2, sc + wmax / 2
    else:
        sc = (s0 + s1) / 2
        t0_, t1_ = s0, s1
    n_mid = _rot(n0, a, sc / rv)
    pm = c3 + a * ((h0 + h1) / 2) + rv * n_mid
    if _ray_hits(T, pm + 0.3 * n_mid, n_mid):
        return None                     # (the part itself is in front of it: a tube inside it, a wall round it)
    if abs(a[1]) > 0.7:
        along = "up"
        a_s = a if a[1] < 0 else -a
        up = a_s
        right = np.cross(up, n_mid)
    else:
        along = "right"
        tdir = np.cross(a, n_mid)
        for ref in ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)):
            dd = float(tdir @ np.asarray(ref))
            if abs(dd) > 1e-6:
                if dd < 0:
                    tdir = -tdir
                break
        up = tdir / np.linalg.norm(tdir)
        right = np.cross(up, n_mid)
        a_s = a if float(right @ a) > 0 else -a
    sg = float(a @ a_s)

    def rect_of(u0, u1):
        arc = sorted([sg * (u0 - sc), sg * (u1 - sc)]) if along == "up" else sorted([-sg * (u0 - sc), -sg * (u1 - sc)])
        ax_ = sorted([sg * h0, sg * h1])
        x_, y_ = (arc, ax_) if along == "up" else (ax_, arc)
        return [float(x_[0]), float(y_[0]), float(x_[1]), float(y_[1])]
    rect = rect_of(t0_, t1_)
    return dict(kind="round", n=n_mid, up=up, right=right, axis=a_s, c=c3, r=rv, along=along, rect=rect,
                rect_all=rect_of(s0, s1), area=float(span * (hhi - hlo)),
                free_area=float((rect[2] - rect[0]) * (rect[3] - rect[1])), broken=False,
                arc_deg=round(math.degrees((s1 - s0) / rv), 1))


def _ray_hits(T, o, d, far: float = 400.0) -> bool:
    """Does the ray from o along d (unit) meet any of the triangles T (N, 3, 3) within `far`?"""
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    p = np.cross(d, e2)
    det = (e1 * p).sum(1)
    okd = np.abs(det) > 1e-9
    inv = np.where(okd, 1.0 / np.where(okd, det, 1.0), 0.0)
    s_ = o - T[:, 0]
    u = (s_ * p).sum(1) * inv
    q = np.cross(s_, e1)
    v = (q @ d) * inv
    t = (e2 * q).sum(1) * inv
    return bool((okd & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6) & (t < far)).any())


def round_at(face: dict, x: float, y: float):
    """On a round face at (x, y) of its rect: the point on it (from the part's origin), and n, right and up there."""
    a_s, rv = face["axis"], face["r"]
    if face["along"] == "up":
        n_at = _rot(face["n"], a_s, x / rv)
        right, up, t = np.cross(a_s, n_at), a_s, y
    else:
        n_at = _rot(face["n"], a_s, -y / rv)
        right, up, t = a_s, np.cross(n_at, a_s), x
    return face["c"] + t * a_s + rv * n_at, n_at, right, up


def face_coords(face: dict, origin, point) -> tuple[float, float, float, np.ndarray]:
    """Where a point of the model lies on a face of a part at `origin`: (x, y) in the face's rect coordinates
    (unrolled on a round face), how far out of the face it is, and the face's outward normal there."""
    q = np.asarray(point, float) - np.asarray(origin, float)
    if face.get("kind") != "round":
        return float(q @ face["right"]), float(q @ face["up"]), float(q @ face["n"] - face["d"]), face["n"]
    a_s, n, rv = face["axis"], face["n"], face["r"]
    q = q - face["c"]
    t = float(q @ a_s)
    rad = q - t * a_s
    dist = float(np.linalg.norm(rad))
    if dist < 1e-9:
        return 0.0, t, -rv, n
    phi = math.atan2(float(rad @ np.cross(a_s, n)), float(rad @ n))
    x, y = (phi * rv, t) if face["along"] == "up" else (t, -phi * rv)
    return x, y, dist - rv, rad / dist


def wrap_of(face: dict, turn: int = 0) -> str:
    """Which way a sticker put on a round face at `turn` goes round it: 'width' (its width round, its up along the
    axis) or 'height'."""
    w = face.get("along") == "up"
    return "width" if w == (int(turn) % 2 == 0) else "height"


_DIRS =[("top", (0, -1, 0)), ("bottom", (0, 1, 0)), ("front", (0, 0, -1)), ("back", (0, 0, 1)),
         ("left", (-1, 0, 0)), ("right", (1, 0, 0))]


def direction_word(n) -> str:
    """'front', 'top', 'slope front' (a face that looks up and to the front), 'front-left' ... (the model's
    front is -z, its top -y, its right +x)."""
    n = np.asarray(n, float)
    best = max(_DIRS, key=lambda d: n @ np.array(d[1], float))
    if n @ np.array(best[1], float) > 0.94:
        return best[0]
    hz = np.array([n[0], 0.0, n[2]])
    side = ""
    if np.linalg.norm(hz) > 0.2:
        hz /= np.linalg.norm(hz)
        hd = max(_DIRS[2:], key=lambda d: hz @ np.array(d[1], float))
        side = hd[0]
        if hz @ np.array(hd[1], float) < 0.94:
            other = sorted(_DIRS[2:], key=lambda d: -(hz @ np.array(d[1], float)))[1][0]
            side = f"{hd[0]}-{other}" if hd[0] in ("front", "back") else f"{other}-{hd[0]}"
    if n[1] < -0.2:
        return f"slope {side}".strip()
    if n[1] > 0.2:
        return f"underside {side}".strip()
    return side or best[0]


def own_word(R, n) -> str:
    """Which of a minifig's part's own faces a world direction n is - "front" its chest's way (its -z), "back",
    "top"; its sides "side" (the model's left is a figure's right as it faces us: neither said)."""
    w = direction_word(np.asarray(R, float).T @ np.asarray(n, float))
    return "side" if w in ("left", "right") else w


def _name_faces(faces: list[dict], start: int = 0) -> list[dict]:
    seen: dict = {}
    for k, f in enumerate(faces):
        w = ("round " if f.get("kind") == "round" else "") + direction_word(f["n"])
        seen[w] = seen.get(w, 0) + 1
        f["id"] = f"f{start + k + 1}"
        f["name"] = w if seen[w] == 1 else f"{w} {seen[w]}"
    return faces


def all_faces_of(flat, R=None) -> list[dict]:
    """faces_of and round_faces_of together, numbered f1, f2 ... (the flat ones first) - less the flat sides of
    the many a round face is drawn with (LDraw's cylinders have 16 or 48: a round brick read as 16 narrow fronts and
    backs, the front taken was 7 LDU wide)."""
    rnd = round_faces_of(flat, R)
    flat_ = faces_of(flat, R, top_n=40 if rnd else 12)
    if rnd:
        def facet(f):
            for g in rnd:
                if abs(float(f["n"] @ g["axis"])) < 0.03 and abs(f["d"] - float(g["c"] @ f["n"]) - g["r"]) < 0.06 * g["r"]:
                    return True
            return False
        flat_ = _name_faces([f for f in flat_ if not facet(f)][:12])
    return flat_ + _name_faces(rnd, start=len(flat_))


def face_middle(f: dict, origin=None, at=None) -> np.ndarray:
    """The middle of a face's free area (or the point `at` [x, y] of its rect) in the model: `origin` the part's
    position."""
    x0, y0, x1, y1 = f["rect"]
    x, y = ((x0 + x1) / 2, (y0 + y1) / 2) if at is None else (float(at[0]), float(at[1]))
    o = np.zeros(3) if origin is None else np.asarray(origin, float)
    if f.get("kind") == "round":
        return o + round_at(f, x, y)[0]
    return o + f["right"] * x + f["up"] * y + f["n"] * f["d"]


def face_row(f: dict, origin=None) -> dict:
    """A face as an agent reads it: its id and name, how big it is and how big a sticker on it can be (studs and
    LDU), which way it looks, its middle in the model - and, on a round face, its radius and axis (a sticker
    wraps it: its size is as it is printed, flat)."""
    x0, y0, x1, y1 = f["rect"]
    w, h = x1 - x0, y1 - y0
    m = MARGIN if min(w, h) > 6 else 0.5
    row = dict(face=f["id"], name=f["name"], free=[round(w, 1), round(h, 1)],
               sticker=[round(max(w - 2 * m, 1), 1), round(max(h - 2 * m, 1), 1)],
               studs=[round(w / 20, 2), round(h / 20, 2)], looks=[round(float(x), 3) for x in f["n"]],
               up=[round(float(x), 3) for x in f["up"]])
    if origin is not None:
        row["middle"] = [round(float(x), 2) for x in face_middle(f, origin)]
    ax = facing(f["n"])
    if ax:
        row["facing"] = ax
    if f.get("broken"):
        row["between_studs"] = True
    if f.get("kind") == "round":
        rnd = dict(radius=round(float(f["r"]), 2), axis=facing(f["axis"]) or [round(float(v), 3) for v in f["axis"]],
                   free_round_it_deg=f.get("arc_deg"))
        rnd["wraps"] = ("round it the sticker's width (its up along the axis)" if f["along"] == "up" else
                        "round it the sticker's height (its right along the axis)")
        if f.get("rect_all") and f["rect_all"] != f["rect"]:
            xa0, ya0, xa1, ya1 = f["rect_all"]
            rnd["free_all_round"] = [round(xa1 - xa0, 1), round(ya1 - ya0, 1)]
        row["round"] = rnd
    return row


def facing(n) -> str:
    """"-z", "+x" ... : the axis a face looks along, as placement replies name directions - '' for one that is
    square to none (a slope)."""
    n = np.asarray(n, float)
    k = int(np.argmax(np.abs(n)))
    if abs(n[k]) < 0.999:
        return ""
    return ("+" if n[k] > 0 else "-") + "xyz"[k]


def placement(face: dict, origin, size, at=None, turn: int = 0) -> np.ndarray:
    """The 4x4 that puts a sticker of `size` [w, h] (its own width and height) on `face` of a part at `origin`
    (the part's position in the model): its middle at `at` [x, y] in the face's (right, up) coordinates (default:
    the middle of the face's free rectangle), turned by `turn` quarter turns anticlockwise as one looks at it."""
    x0, y0, x1, y1 = face["rect"]
    cx, cy = ((x0 + x1) / 2, (y0 + y1) / 2) if at is None else (float(at[0]), float(at[1]))
    if face.get("kind") == "round":
        # (on a round face: at the point (cx, cy) of it unrolled, square to it there - the film is bent round the
        # face's axis, which lies `r` behind its back's middle)
        p, n, r, u = round_at(face, cx, cy)
        pos = np.asarray(origin, float) + p
    else:
        r, u, n = face["right"], face["up"], face["n"]
        pos = np.asarray(origin, float) + cx * r + cy * u + face["d"] * n
    th = math.radians(90 * (int(turn) % 4))
    r2 = math.cos(th) * r + math.sin(th) * u
    u2 = -math.sin(th) * r + math.cos(th) * u
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2] = r2, -n, u2
    M[:3, 3] = pos
    return M


def overhang(face: dict, size, at=None, turn: int = 0) -> dict:
    """How far a sticker of `size` put on `face` reaches past the face's free rectangle, by side (LDU) - on a round
    face past all of it that is free (a sticker may wrap more of it than one made to fit does)."""
    x0, y0, x1, y1 = face.get("rect_all") or face["rect"]
    if at is None:
        rx0, ry0, rx1, ry1 = face["rect"]
        at = ((rx0 + rx1) / 2, (ry0 + ry1) / 2)
    cx, cy = float(at[0]), float(at[1])
    w, h = (size[1], size[0]) if int(turn) % 2 else (size[0], size[1])
    out = {}
    for k, v in (("left", x0 - (cx - w / 2)), ("right", (cx + w / 2) - x1), ("bottom", y0 - (cy - h / 2)),
                 ("top", (cy + h / 2) - y1)):
        if v > 0.05:
            out[k] = round(v, 2)
    return out


# ---------------------------------------------------------------- fonts

_FONT_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "fonts")

_FONTS = {
    # kind -> [(path, index for bold, index for regular)], tried in order; the CJK lists hold Chinese and Japanese
    "artistic": [(os.path.join(_FONT_DATA, "GreatVibes-Regular.ttf"), 0, 0)],
    "formal": [(os.path.join(_FONT_DATA, "OldStandard-Bold.ttf"), 0, None),
               (os.path.join(_FONT_DATA, "OldStandard-Regular.ttf"), None, 0),
               (os.path.join(_FONT_DATA, "OldStandard-Italic.ttf"), 0, 0)],
    "playful": [(os.path.join(_FONT_DATA, "Lobster-Regular.ttf"), 0, 0)],
    "sans": [("/System/Library/Fonts/Helvetica.ttc", 1, 0), ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0, None),
             ("/System/Library/Fonts/Supplemental/Arial.ttf", None, 0),
             ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0, None),
             ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", None, 0),
             ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 0, None),
             ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", None, 0),
             ("/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf", 0, None),
             ("C:/Windows/Fonts/arialbd.ttf", 0, None), ("C:/Windows/Fonts/arial.ttf", None, 0)],
    "serif": [("/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf", 0, None),
              ("/System/Library/Fonts/Supplemental/Times New Roman.ttf", None, 0),
              ("/System/Library/Fonts/Supplemental/Georgia Bold.ttf", 0, None),
              ("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 0, None),
              ("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", None, 0),
              ("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf", 0, None),
              ("C:/Windows/Fonts/timesbd.ttf", 0, None)],
    "mono": [("/System/Library/Fonts/Menlo.ttc", 1, 0), ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 0, None),
             ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", None, 0),
             ("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf", 0, None),
             ("C:/Windows/Fonts/consolab.ttf", 0, None)],
    "cjk": [("/System/Library/Fonts/Hiragino Sans GB.ttc", 2, 0), ("/System/Library/Fonts/STHeiti Medium.ttc", 1, None),
            ("/System/Library/Fonts/STHeiti Light.ttc", None, 1), ("/System/Library/Fonts/PingFang.ttc", 6, 0),
            ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 0, None),
            ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", None, 0),
            ("/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc", 0, None),
            ("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", None, 0),
            ("/usr/share/fonts/google-noto-cjk/NotoSansCJK-Bold.ttc", 0, None),
            ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 0, 0), ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 0, 0),
            ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 0, 0), ("/Library/Fonts/Arial Unicode.ttf", 0, 0),
            ("C:/Windows/Fonts/msyhbd.ttc", 0, None), ("C:/Windows/Fonts/msyh.ttc", None, 0), ("C:/Windows/Fonts/simhei.ttf", 0, 0)],
    # signs and symbols (a star, an arrow, a heart): fonts that have them, for text the others have no glyphs for
    "symbols": [("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 0, 0), ("/Library/Fonts/Arial Unicode.ttf", 0, 0),
                ("/System/Library/Fonts/Apple Symbols.ttf", 0, 0),
                ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0, None),
                ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", None, 0),
                ("/usr/share/fonts/truetype/noto/NotoSansSymbols2-Regular.ttf", 0, 0),
                ("/usr/share/fonts/truetype/noto/NotoSansSymbols-Regular.ttf", 0, 0),
                ("/usr/share/fonts/truetype/ancient-scripts/Symbola_hint.ttf", 0, 0),
                ("C:/Windows/Fonts/seguisym.ttf", 0, 0), ("C:/Windows/Fonts/arialuni.ttf", 0, 0)],
    "cjk-serif": [("/System/Library/Fonts/Supplemental/Songti.ttc", 1, 6),
                  ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc", 0, None),
                  ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", None, 0),
                  ("C:/Windows/Fonts/simsun.ttc", 0, 0)],
}
_fc_cache: dict = {}


def _fc_list(lang: str) -> list[str]:
    """Font files fontconfig knows for a language (a Linux machine's own CJK fonts, wherever they are)."""
    if lang in _fc_cache:
        return _fc_cache[lang]
    out = []
    try:
        r = subprocess.run(["fc-list", f":lang={lang}", "file"], capture_output=True, text=True, timeout=5)
        out = sorted({ln.split(":")[0].strip() for ln in r.stdout.splitlines() if ln.strip()})
    except Exception:
        pass
    _fc_cache[lang] = out
    return out


def _fc_chars(chars) -> list[str]:
    """Font files fontconfig knows that have all of `chars` (wherever a machine keeps its fonts)."""
    key = "chars:" + "".join(sorted(set(chars)))
    if key in _fc_cache:
        return _fc_cache[key]
    out = []
    try:
        cs = " ".join(f"{ord(c):x}" for c in sorted(set(chars)))
        r = subprocess.run(["fc-list", f":charset={cs}", "file"], capture_output=True, text=True, timeout=5)
        out = sorted({ln.split(":")[0].strip() for ln in r.stdout.splitlines()
                      if ln.strip().lower().endswith((".ttf", ".otf", ".ttc:"))
                      or ln.split(":")[0].strip().lower().endswith((".ttf", ".otf", ".ttc"))})[:8]
    except Exception:
        pass
    _fc_cache[key] = out
    return out


def _needs_cjk(text: str) -> bool:
    return any(ord(ch) >= 0x2E80 for ch in text)


def _missing(font, text: str) -> list[str]:
    """The characters of `text` the font has no glyph for (drawn as its empty box)."""
    try:
        ref = font.getmask("\uffff").getbbox(), bytes(font.getmask("\uffff"))
    except Exception:
        return []
    out = []
    for ch in dict.fromkeys(text):
        if ch.isspace():
            continue
        try:
            m = font.getmask(ch)
            if m.getbbox() is None or (m.getbbox(), bytes(m)) == ref:
                out.append(ch)
        except Exception:
            out.append(ch)
    return out


_font_cache: dict = {}


MIN_PX = 8                      # the smallest letters drawn, in pixels (a sticker is drawn at 8 pixels a LDU at least)


def _font_at(text: str, kind: str, bold: bool, px: int):
    """font_for at px, or the next size up at which the font lays out (a few pixels can fail: see _fit_text)."""
    for q in range(int(px), int(px) + 12):
        try:
            got = font_for(text, kind, bold, q)
            got[0].getbbox(text[:1] or " ")
            return got
        except (OSError, ZeroDivisionError):
            continue
    raise ValueError(f"no font lays out {text[:20]!r} at {px} px or a little more")


def font_for(text: str, kind: str = "sans", bold: bool = True, size: int = 64):
    """(an ImageFont at `size` px that has every character of `text`, its file, the characters no font found has).
    kind: sans, serif, mono, artistic (Great Vibes script), formal (Old Standard serif), playful (Lobster
    display), or the path of a .ttf/.otf/.ttc file. Chinese, Japanese and Korean text takes a font that has it
    (Hiragino Sans GB, Heiti or Songti on a Mac; Noto CJK or WenQuanYi on Linux - `fonts-noto-cjk`)."""
    from PIL import ImageFont
    kind = (kind or "sans").strip()
    cands: list = []
    if kind and (os.path.sep in kind or kind.lower().endswith((".ttf", ".otf", ".ttc"))):
        cands.append((kind, 0, 0))
        kind = "sans"
    if _needs_cjk(text):
        cands += _FONTS["cjk-serif" if kind == "serif" else "cjk"]
        cands += [(p, 0, 0) for p in _fc_list("zh")]
    cands += _FONTS.get(kind, _FONTS["sans"]) + _FONTS["sans"]
    # (tried only when those lack a character: a star in "★ STARLIGHT ★" came out as an empty box)
    cands += _FONTS["symbols"] + (_FONTS["cjk"] if not _needs_cjk(text) else [])
    tried = set()
    best = None
    asked_fc = False
    i_ = 0
    while True:
        if i_ >= len(cands):
            # last: the machine's own fonts that have the characters still missing (fontconfig)
            if asked_fc or best is None or not best[2]:
                break
            asked_fc = True
            cands += [(q, 0, 0) for q in _fc_chars(best[2]) if (q, 0) not in tried]
            continue
        path, ib, ir = cands[i_]
        i_ += 1
        idx = ib if bold else ir
        if idx is None:
            idx = ir if ib is None else ib
        k = (path, idx)
        if k in tried or not os.path.exists(path):
            continue
        tried.add(k)
        ck = (path, idx, size)
        f = _font_cache.get(ck)
        if f is None:
            try:
                f = ImageFont.truetype(path, size, index=idx)
            except Exception:
                continue
            _font_cache[ck] = f
        miss = _missing(f, text)
        if not miss:
            return f, path, []
        if best is None or len(miss) < len(best[2]):
            best = (f, path, miss)
    if best is not None:
        return best
    f = ImageFont.load_default(size=size)
    return f, "(Pillow's own)", _missing(f, text)


# ---------------------------------------------------------------- drawing

def _px(v, k):
    return float(v) * k


def _letter(text: str) -> str:
    """The letter a text's height is told by: a capital H - or, for Chinese, Japanese or Korean, a character
    of them (as tall as the line's whole height, half again a capital's)."""
    for ch in text:
        if ord(ch) >= 0x2E80 and not ch.isspace():
            return ch
    return "H"


def _letter_px(text: str, kind, bold, px: int) -> float:
    """How tall the text's letter (_letter) is drawn at a font size of px."""
    font = _font_at(text, kind, bold, px)[0]
    b = font.getbbox(_letter(text))
    return float(max(b[3] - b[1], 1))


def _size_for(text: str, kind, bold, letter: float) -> int:
    """The font size (px) at which the text's letter is `letter` px tall."""
    px0 = max(int(round(letter * 1.4)), MIN_PX)
    g = _letter_px(text, kind, bold, px0)
    return max(int(round(px0 * letter / g)), MIN_PX)


def _fit_text(draw, lines, box, kind, bold, align, colour, vertical, k, size=None, spacing=0.18, stroke=0,
              stroke_colour=None, report=None):
    """Lines of text in a box [x, y, w, h] (px): the largest size at which they fit (or `size`: the letters' height,
    px - as large as fits, if they do not), centred up and down, aligned left / center / right. vertical: one
    character under another, columns right to left. report (a dict): `letter_px`, the letters' height drawn, and
    `shrunk` when `size` did not fit."""
    x, y, w, h = box
    text = "".join(lines)
    report = report if report is not None else {}
    if size:
        size = _size_for(text, kind, bold, size)       # (the letters' height -> the font's size)
    if vertical:
        cols = [list(ln) for ln in lines]
        n_rows = max((len(c) for c in cols), default=1)
        n_cols = max(len(cols), 1)
        fit_ = int(min(h / (n_rows * (1 + spacing * 0.5)), w / (n_cols * (1 + spacing))))
        px = size or fit_
        if size and size > fit_ + 1:
            report["shrunk"] = True
            px = fit_
        px = max(int(px), MIN_PX)
        font, path, miss = _font_at(text, kind, bold, px)
        report["letter_px"] = _letter_px(text, kind, bold, px)
        col_w = w / n_cols
        for ci, col in enumerate(cols):
            cx = x + w - (ci + 0.5) * col_w
            total = len(col) * px * (1 + spacing * 0.5)
            cy = y + (h - total) / 2
            for ch in col:
                draw.text((cx, cy + px * 0.5), ch, font=font, fill=colour, anchor="mm", stroke_width=stroke,
                          stroke_fill=stroke_colour)
                cy += px * (1 + spacing * 0.5)
        return path, miss, px
    lo, hi = MIN_PX, int(max(h, MIN_PX))

    def measure(px):
        # (a font can fail to lay out at a few pixels - macOS's regular Helvetica divides by zero at 6 px and
        # under: the next size up that works)
        for q in range(int(px), int(px) + 12):
            try:
                font, path, miss = font_for(text, kind, bold, q)
                boxes = [draw.textbbox((0, 0), ln or " ", font=font, stroke_width=stroke) for ln in lines]
                lw = max(b[2] - b[0] for b in boxes)
                asc, desc = font.getmetrics() if hasattr(font, "getmetrics") else (q, q // 4)
            except (OSError, ZeroDivisionError):
                continue
            lh = asc + desc
            th = lh * len(lines) + int(lh * spacing) * (len(lines) - 1)
            return font, path, miss, lw, lh, th
        raise ValueError(f"no font lays out {text[:20]!r} at {px} px or a little more")
    def ink(m_):
        # (the top and foot of the lines' ink, from the first line's top as drawn: a size asked for fits when
        # its letters do - a capital 10 LDU high in a box 12 high, which the font's room for accents refused)
        tops, feet = [], []
        for i_, ln_ in enumerate(lines):
            b_ = draw.textbbox((0, 0), ln_ or " ", font=m_[0], stroke_width=stroke)
            if b_[3] > b_[1]:
                tops.append(i_ * m_[4] * (1 + spacing) + b_[1])
                feet.append(i_ * m_[4] * (1 + spacing) + b_[3])
        return (min(tops), max(feet)) if tops else (0.0, float(m_[5]))

    def fits(m_):
        if not size:
            return m_[3] <= w and m_[5] <= h
        t0_, t1_ = ink(m_)
        return m_[3] <= w + 1 and t1_ - t0_ <= h + 1
    best = None
    if size:
        m = measure(max(int(size), MIN_PX))
        if fits(m):
            best, lo = m, max(int(size), MIN_PX)
        else:
            report["shrunk"] = True                 # (drawn as large as fits: cut off at the box's edges, it was not seen)
            hi = min(hi, max(int(size), MIN_PX))
    if best is None:
        best = measure(lo)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            m = measure(mid)
            if fits(m):
                lo, best = mid, m
            else:
                hi = mid - 1
    font, path, miss, lw, lh, th = best
    report["letter_px"] = _letter_px(text, kind, bold, lo)
    if size:
        t0, t1 = ink(best)
        ty = y + (h - (t1 - t0)) / 2 - t0         # (the letters in the middle of the box)
    else:
        ty = y + (h - th) / 2
    for ln in lines:
        b = draw.textbbox((0, 0), ln or " ", font=font, stroke_width=stroke)
        tw = b[2] - b[0]
        tx = x + (w - tw) / 2 if align == "center" else (x + w - tw if align == "right" else x)
        draw.text((tx - b[0], ty), ln, font=font, fill=colour, stroke_width=stroke, stroke_fill=stroke_colour)
        ty += lh * (1 + spacing)
    return path, miss, lo


def draw_picture(lib, w: float, h: float, text: str = "", draw: list | None = None, image: str = "",
                 background="White", color="Black", font: str = "sans", bold: bool = True, align: str = "center",
                 vertical: bool = False, fit: str = "contain", border=None, padding: float | None = None):
    """The picture of a sticker w x h LDU: (PIL RGBA image, notes). Drawn in this order: the background (a colour,
    or "clear" for none), `image` (a picture file, fit contain/cover/stretch), the `draw` items, `text` (lines split
    by \\n, as large as fits inside `padding` LDU, in `color`), `border` (a colour, or [colour, width LDU]).

    draw items, in LDU from the sticker's top left (x right, y down), colours as everywhere (names, "#RRGGBB"):
      {"rect": [x, y, w, h], "fill": c, "outline": c, "width": lw, "radius": r}
      {"circle": [cx, cy, r], ...}         {"ellipse": [x, y, w, h], ...}
      {"line": [x1, y1, x2, y2, ...], "color": c, "width": lw}
      {"polygon": [x1, y1, x2, y2, ...], "fill": c, "outline": c}
      {"arc": [cx, cy, r, start_deg, end_deg], "color": c, "width": lw}   (0 degrees at 3 o'clock, clockwise)
      {"text": "...", "box": [x, y, w, h], "color": c, "size": the letters' height LDU (a capital's; a Chinese
       character's whole height) - smaller if they do not fit the box (notes' `text_shrunk_to_fit`), "align": a,
       "font": f, "bold": b, "vertical": v}
      {"image": path, "box": [x, y, w, h], "fit": "contain"}"""
    from PIL import Image, ImageDraw
    notes: dict = {}
    # pixels a LDU: 8 at least, for small text - and the longer side 4096 at most (a baseplate's banner)
    k = min(24.0, max(8.0, MAX_PX / max(w, h)), 4096.0 / max(w, h, 1e-3))
    W, H = max(2, int(round(w * k))), max(2, int(round(h * k)))
    bg = rgba(lib, background, (255, 255, 255, 255))
    im = Image.new("RGBA", (W, H), bg)
    if image:
        _paste(im, image, (0, 0, W, H), fit, bg)
    dr = ImageDraw.Draw(im)
    fonts_used, missing = set(), set()
    for it in draw or []:
        if not isinstance(it, dict):
            raise ValueError(f"a draw item is a dict, as {{'rect': [x, y, w, h], 'fill': 'Red'}}: {it!r}")
        fill = rgba(lib, it.get("fill"), None) if it.get("fill") not in (None, "") else None
        outline = rgba(lib, it.get("outline"), None) if it.get("outline") not in (None, "") else None
        lw = max(1, int(round(_px(it.get("width", 0.6), k))))
        col = rgba(lib, it.get("color", it.get("colour", color)))
        if "rect" in it:
            x, y, ww, hh = it["rect"]
            box = [_px(x, k), _px(y, k), _px(x + ww, k), _px(y + hh, k)]
            rad = _px(it.get("radius", 0), k)
            if rad > 0:
                dr.rounded_rectangle(box, rad, fill=fill, outline=outline, width=lw if outline else 0)
            else:
                dr.rectangle(box, fill=fill, outline=outline, width=lw if outline else 0)
        elif "circle" in it:
            cx, cy, r = it["circle"]
            dr.ellipse([_px(cx - r, k), _px(cy - r, k), _px(cx + r, k), _px(cy + r, k)], fill=fill, outline=outline,
                       width=lw if outline else 0)
        elif "ellipse" in it:
            x, y, ww, hh = it["ellipse"]
            dr.ellipse([_px(x, k), _px(y, k), _px(x + ww, k), _px(y + hh, k)], fill=fill, outline=outline,
                       width=lw if outline else 0)
        elif "line" in it:
            pts = [_px(v, k) for v in it["line"]]
            dr.line(pts, fill=col, width=lw, joint="curve")
        elif "polygon" in it:
            pts = [_px(v, k) for v in it["polygon"]]
            dr.polygon(pts, fill=fill, outline=outline, width=lw if outline else 0)
        elif "arc" in it:
            cx, cy, r, a0, a1 = it["arc"]
            dr.arc([_px(cx - r, k), _px(cy - r, k), _px(cx + r, k), _px(cy + r, k)], a0, a1, fill=col, width=lw)
        elif "text" in it:
            x, y, ww, hh = it.get("box", [0, 0, w, h])
            sz = it.get("size")
            rep_ = {}
            path, miss, _ = _fit_text(dr, str(it["text"]).split("\n"), (_px(x, k), _px(y, k), _px(ww, k), _px(hh, k)),
                                      it.get("font", font), it.get("bold", bold), it.get("align", "center"), col,
                                      it.get("vertical", False), k, size=_px(sz, k) if sz else None, report=rep_)
            fonts_used.add(path); missing |= set(miss)
            if rep_.get("shrunk"):
                notes.setdefault("text_shrunk_to_fit", []).append(
                    dict(text=str(it["text"])[:40], size=sz, drawn=round(rep_["letter_px"] / k, 2), box=[ww, hh]))
        elif "image" in it:
            x, y, ww, hh = it.get("box", [0, 0, w, h])
            _paste(im, it["image"], (int(_px(x, k)), int(_px(y, k)), int(_px(x + ww, k)), int(_px(y + hh, k))),
                   it.get("fit", "contain"), None)
        else:
            raise ValueError(f"unknown draw item {sorted(it)}: rect, circle, ellipse, line, polygon, arc, text, image")
    if text:
        pad = (min(w, h) * 0.12 if padding is None else float(padding))
        rep_ = {}
        path, miss, px = _fit_text(dr, str(text).split("\n"), (_px(pad, k), _px(pad, k), W - 2 * _px(pad, k),
                                                               H - 2 * _px(pad, k)),
                                   font, bold, align, rgba(lib, color), vertical, k, report=rep_)
        fonts_used.add(path); missing |= set(miss)
        notes["text_height"] = round(rep_.get("letter_px", px / 1.4) / k, 2)
    if border:
        bc, bw = (border, 0.6) if not isinstance(border, (list, tuple)) or len(border) != 2 or \
            isinstance(border[1], str) else (border[0], float(border[1]))
        lw = max(1, int(round(bw * k)))
        dr.rectangle([lw / 2, lw / 2, W - 1 - lw / 2, H - 1 - lw / 2], outline=rgba(lib, bc), width=lw)
    if fonts_used:
        notes["fonts"] = sorted(fonts_used)
    small = [x for x in ([notes["text_height"]] if "text_height" in notes else []) if x < 2.0]
    if small:
        # (a sign put on a plate's 8 LDU edge: letters 0.4 LDU high, a sixth of a millimetre, and nothing said)
        notes["text_too_small"] = (f"the letters are {small[0]:g} LDU high ({small[0] * 0.4:.1f} mm): too small "
                                   f"to read - a larger face (sticker_faces), fewer words, or a larger size")
    if missing:
        notes["characters_no_font_has"] = "".join(sorted(missing))
        notes["fonts_hint"] = ("no font on this machine has these characters: they are drawn as boxes. On Linux "
                               "install fonts-noto-cjk (Chinese, Japanese, Korean), or give font= a font file that has them")
    return im, notes


def _paste(im, path, box, fit, bg):
    from PIL import Image
    p = Path(str(path)).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"no picture {p}")
    src = Image.open(p).convert("RGBA")
    x0, y0, x1, y1 = box
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    if fit == "stretch":
        src = src.resize((bw, bh), Image.LANCZOS)
        im.alpha_composite(src, (x0, y0))
        return
    s = (min if fit != "cover" else max)(bw / src.width, bh / src.height)
    nw, nh = max(1, round(src.width * s)), max(1, round(src.height * s))
    src = src.resize((nw, nh), Image.LANCZOS)
    if fit == "cover":
        cx, cy = (nw - bw) // 2, (nh - bh) // 2
        src = src.crop((cx, cy, cx + bw, cy + bh))
        im.alpha_composite(src, (x0, y0))
    else:
        im.alpha_composite(src, (x0 + (bw - nw) // 2, y0 + (bh - nh) // 2))


# ---------------------------------------------------------------- the sticker's own file

def slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return s[:18].strip("-")


def png_bytes(im) -> bytes:
    b = io.BytesIO()
    im.save(b, "PNG", optimize=True)
    return b.getvalue()


def _fmt(v: float) -> str:
    s = f"{v:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def file_lines(name: str, png: str, w: float, h: float, title: str, recipe: dict | None,
               bend: dict | None = None) -> list[str]:
    """The lines of a sticker's part file (as an MPD block, without its 0 FILE line): a box 0.25 LDU thick with its
    back on y = 0, the picture on its front by TEXMAP PLANAR (top toward +z, left toward -x), the plain front as
    FALLBACK - LDraw's way (official models carry their stickers so). bend (r, wrap): a film bent round an axis r
    behind its back's middle (its back on the cylinder of radius r) - along z, its width going round it (wrap
    'width'), or along x, its height round it ('height') - the picture laid on by TEXMAP CYLINDRICAL."""
    f = _fmt
    out = [f"0 {title}", f"0 Name: {name}", "0 Author: brickcad", "0 !LDRAW_ORG Unofficial_Part",
           "0 !CATEGORY Sticker", "", "0 BFC CERTIFY CCW", ""]
    if recipe:
        out.append(RECIPE_TAG + json.dumps(recipe, ensure_ascii=False, separators=(",", ":")))
    if bend:
        return out + _bent_lines(png, w, h, float(bend["r"]), str(bend.get("wrap", "width")))
    hw, hh = f(w / 2), f(h / 2)
    nw, nh = f(-w / 2), f(-h / 2)
    quad = f"4 16 {nw} -0.25 {hh} {nw} -0.25 {nh} {hw} -0.25 {nh} {hw} -0.25 {hh}"
    out += [f"1 16 0 -0.25 0 {hw} 0 0 0 0.25 0 0 0 {hh} box5-12.dat",
            f"0 !TEXMAP START PLANAR {nw} -0.25 {hh} {hw} -0.25 {hh} {nw} -0.25 {nh} {png}",
            "0 !: " + quad, "0 !TEXMAP FALLBACK", quad, "0 !TEXMAP END", ""]
    return out


def _bent_lines(png: str, w: float, h: float, r: float, wrap: str) -> list[str]:
    """A film w x h bent round a cylinder of radius r (file_lines' bend): its front (the picture, by TEXMAP
    CYLINDRICAL: unmirrored from outside, its top at +z), its back, its edges round and its two ends; each face
    wound counter-clockwise seen from outside."""
    f = _fmt
    width = wrap != "height"
    alpha = (w if width else h) / r                       # the angle it wraps (its back's length round over r)
    L = h if width else w                                 # its length along the axis
    nseg = max(2, int(math.ceil(math.degrees(alpha) / 5.0)))
    phis = [-alpha / 2 + alpha * k / nseg for k in range(nseg + 1)]

    def P(phi, rho, t):
        # (phi from its middle - toward +x on one round z, toward +z on one round x - at rho from the axis, t along it)
        if width:
            return np.array([rho * math.sin(phi), r - rho * math.cos(phi), t])
        return np.array([t, r - rho * math.cos(phi), rho * math.sin(phi)])
    axis = np.array([0.0, 0.0, 1.0]) if width else np.array([1.0, 0.0, 0.0])

    def quad(ps, out_dir, col=16):
        a, b, c, d = ps
        if float(np.cross(b - a, c - a) @ out_dir) < 0:
            a, b, c, d = d, c, b, a
        return f"4 {col} " + " ".join(f(v) for p in (a, b, c, d) for v in p)

    def outward(phi):
        return P(phi, 1.0, 0.0) - P(phi, 0.0, 0.0)

    rf, rb = r + THICK, r
    front, rest = [], []
    for k in range(nseg):
        p0, p1 = phis[k], phis[k + 1]
        pm = (p0 + p1) / 2
        front.append(quad([P(p0, rf, -L / 2), P(p1, rf, -L / 2), P(p1, rf, L / 2), P(p0, rf, L / 2)], outward(pm)))
        rest.append(quad([P(p0, rb, -L / 2), P(p1, rb, -L / 2), P(p1, rb, L / 2), P(p0, rb, L / 2)], -outward(pm)))
        rest.append(quad([P(p0, rb, L / 2), P(p1, rb, L / 2), P(p1, rf, L / 2), P(p0, rf, L / 2)], axis))
        rest.append(quad([P(p0, rb, -L / 2), P(p1, rb, -L / 2), P(p1, rf, -L / 2), P(p0, rf, -L / 2)], -axis))
    for phi, sgn in ((phis[0], -1.0), (phis[-1], 1.0)):
        tang = P(phi + 1e-3, 1.0, 0.0) - P(phi, 1.0, 0.0)
        rest.append(quad([P(phi, rb, -L / 2), P(phi, rf, -L / 2), P(phi, rf, L / 2), P(phi, rb, L / 2)], sgn * tang))
    edges = []
    for rho in (rf, rb):
        for t in (-L / 2, L / 2):
            for k in range(nseg):
                a_, b_ = P(phis[k], rho, t), P(phis[k + 1], rho, t)
                edges.append("2 24 " + " ".join(f(v) for p in (a_, b_) for v in p))
        for phi in (phis[0], phis[-1]):
            a_, b_ = P(phi, rho, -L / 2), P(phi, rho, L / 2)
            edges.append("2 24 " + " ".join(f(v) for p in (a_, b_) for v in p))
    p1_, p2_, p3_ = P(0.0, 0.0, -L / 2), P(0.0, 0.0, L / 2), P(0.0, rb, -L / 2)
    tex = (f"0 !TEXMAP START CYLINDRICAL " + " ".join(f(v) for p in (p1_, p2_, p3_) for v in p) +
           f" {f(math.degrees(alpha))} {png}")
    return rest + edges + [tex] + ["0 !: " + q for q in front] + ["0 !TEXMAP FALLBACK"] + front + \
        ["0 !TEXMAP END", ""]


def data_lines(data: bytes) -> list[str]:
    s = base64.b64encode(data).decode("ascii")
    return ["0 !: " + s[i:i + 76] for i in range(0, len(s), 76)]


def title_of(w: float, h: float, words: str) -> str:
    t = f"Sticker {w / 20:4.1f} x {h / 20:4.1f}"
    words = " ".join(str(words or "").split())
    if words:
        t += f' with "{words[:48]}"' if not words.startswith("with ") else " " + words[:52]
    return t


def make(lib, w: float, h: float, words: str = "", recipe: dict | None = None, bend: dict | None = None,
         **design) -> dict:
    """Draw a sticker w x h LDU (draw_picture's arguments) and give its file: dict(name - the part file,
    png - its picture's name, lines - the part file's lines, data - the picture block's lines, image - the
    picture, title, notes). bend (r, wrap): a film bent round a round face (file_lines); its picture is kept
    turned a quarter where its height goes round (TEXMAP CYLINDRICAL lays a picture's width round its axis) -
    recorded in the recipe ("round"), which bend_of() reads back."""
    from PIL import Image
    im, notes = draw_picture(lib, w, h, **design)
    if bend:
        bend = dict(r=round(float(bend["r"]), 3), wrap=str(bend.get("wrap", "width")))
        recipe = dict(recipe or {}, round=bend)
    stored = im.transpose(Image.ROTATE_90) if bend and bend["wrap"] == "height" else im
    data = png_bytes(stored)
    tag = f"{w:.3f}x{h:.3f}" + (f"r{bend['r']:.3f}{bend['wrap']}" if bend else "")
    hsh = hashlib.blake2b(data + tag.encode(), digest_size=4).hexdigest()
    sl = slug(words)
    base = f"{PREFIX}{sl}-{hsh}" if sl else f"{PREFIX}{hsh}"
    name, png = base + ".dat", base + ".png"
    title = title_of(w, h, words)
    return dict(name=name, png=png, lines=file_lines(name, png, w, h, title, recipe, bend=bend),
                data=data_lines(data), image=im, png_bytes=data, title=title, notes=notes)


def recipe_of(f) -> dict | None:
    """How a sticker brickcad drew was drawn (its `0 !BRICKCAD STICKER` line), from its parsed file."""
    for h in getattr(f, "header", []) or []:
        if h.startswith(RECIPE_TAG[2:]):
            try:
                return json.loads(h[len(RECIPE_TAG) - 2:])
            except ValueError:
                return None
    return None


def bend_of(f) -> dict | None:
    """How a sticker brickcad drew is bent round a round face - dict(r, wrap, w, h: its size as printed) - from
    its parsed file; None for a flat one (and for LDraw's)."""
    rec = recipe_of(f) if f is not None else None
    b = (rec or {}).get("round")
    if not isinstance(b, dict):
        return None
    try:
        w, h = (float(v) for v in rec.get("size", [0, 0]))
        return dict(r=float(b["r"]), wrap=str(b.get("wrap", "width")), w=w, h=h)
    except (KeyError, TypeError, ValueError):
        return None


def size_of(flat, f=None) -> tuple[float, float]:
    """A sticker's own width (x) and height (z), LDU - as printed (flat) for one bent round a face (f: its parsed
    file, which says)."""
    b = bend_of(f) if f is not None else None
    if b and b["w"] > 0 and b["h"] > 0:
        return b["w"], b["h"]
    lo, hi = flat.bbox()
    return float(hi[0] - lo[0]), float(hi[2] - lo[2])


# ---------------------------------------------------------------- LDraw's stickers

_lib_cache: dict = {}
_TITLE_SIZE = re.compile(r"sticker\s+(\d+(?:\.\d+)?)\s*x\s*(\d+(?:\.\d+)?)", re.I)


def library_stickers(lib) -> list[dict]:
    """LDraw's sticker parts: part, title, keywords, and size (studs, from the title where it says, as LDraw's
    titles do: "Sticker  1.9 x  3.9 with ...")."""
    key = id(lib)
    if key in _lib_cache:
        return _lib_cache[key]
    out = []
    for name, path in lib.index.items():
        if "/" in name or not name.endswith(".dat"):
            continue
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                head = [fh.readline() for _ in range(12)]
        except OSError:
            continue
        title = head[0][1:].strip() if head and head[0].startswith("0") else ""
        if not title.lower().lstrip("~_=").startswith("sticker"):
            continue
        if title.startswith("~Moved"):
            continue
        m = _TITLE_SIZE.search(title)
        kw = " ".join(h.strip()[11:] for h in head if h.startswith("0 !KEYWORDS"))
        out.append(dict(part=name[:-4], title=title, keywords=kw,
                        studs=[float(m.group(1)), float(m.group(2))] if m else None))
    out.sort(key=lambda r: r["part"])
    _lib_cache[key] = out
    return out


def search_library(lib, query: str = "", size=None, limit: int = 12) -> list[dict]:
    """LDraw's stickers whose title or keywords hold every word of `query`, nearest `size` [w, h] (LDU, either way
    round) first."""
    words = [w.lower() for w in re.findall(r"\w+", query or "")]
    rows = []
    for r in library_stickers(lib):
        hay = (r["title"] + " " + r["keywords"]).lower()
        if any(w not in hay for w in words):
            continue
        rows.append(dict(r))
    if size is not None:
        sw, sh = sorted([float(size[0]), float(size[1])])

        def off(r):
            flat = lib.flat(r["part"] + ".dat")
            if flat is None or not len(flat.tris):
                return 1e9
            w0, h0 = size_of(flat)
            r["size"] = [round(w0, 1), round(h0, 1)]          # (as it is drawn: its width along x, height along z)
            w, h = sorted((w0, h0))
            return abs(w - sw) + abs(h - sh) + (50 if w > sw + 1 or h > sh + 1 else 0)
        rows = [r for r in rows if r.get("studs") is None or
                (min(r["studs"]) * 20 <= sw + 6 and max(r["studs"]) * 20 <= sh + 6)] or rows
        rows.sort(key=off)
    return rows[:limit]


# ---------------------------------------------------------------- in a model: what a sticker is on, what is on it

def _box_obj(w, t, h, M):
    import coal
    from .collide import _xform
    return coal.CollisionObject(coal.Box(float(w), float(t), float(h)), _xform(M))


class _Boxes(tuple):
    """boxes()' (lo, hi) - with a grid of them, made when first looked in: the parts near a sticker found among a
    scene's 375,000 without going through all of them for each of its 1,842 stickers (round 36)."""
    CELL = np.array([80.0, 96.0, 80.0])
    WIDE = 4                                  # (a box over more cells than this along any axis: looked at always)

    def grid(self):
        g = self.__dict__.get("_grid")
        if g is None:
            g = self.__dict__["_grid"] = self._make()
        return g

    def _make(self):
        lo, hi = self
        fin = np.isfinite(lo).all(1) & np.isfinite(hi).all(1)
        c0 = np.zeros(lo.shape, np.int64)
        c1 = np.zeros(lo.shape, np.int64)
        c0[fin] = np.floor(lo[fin] / self.CELL).astype(np.int64)
        c1[fin] = np.floor(hi[fin] / self.CELL).astype(np.int64)
        span = c1 - c0 + 1
        wide = fin & ((span > self.WIDE).any(1) | (span < 1).any(1))
        idx = np.nonzero(fin & ~wide)[0]
        if not len(idx):
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64), np.nonzero(wide)[0]
        sp = span[idx]
        cnt = sp.prod(1)
        rep = np.repeat(idx, cnt)
        first = np.cumsum(cnt) - cnt
        loc = np.arange(int(cnt.sum())) - np.repeat(first, cnt)
        nyz = np.repeat(sp[:, 1] * sp[:, 2], cnt)
        nz = np.repeat(sp[:, 2], cnt)
        cell = c0[rep] + np.stack([loc // nyz, (loc % nyz) // nz, loc % nz], 1)
        code = self._code(cell)
        o = np.argsort(code, kind="stable")
        code, rep = code[o], rep[o]
        keys, start = np.unique(code, return_index=True)
        end = np.append(start[1:], len(code))
        return keys, np.stack([start, end], 1), rep, np.nonzero(wide)[0]

    @staticmethod
    def _code(cell):
        c = cell + (1 << 20)                  # (cells from -2^20 to 2^20 on each axis: 84 km of LDraw units)
        return (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]

    def near(self, lo, hi):
        """The instances whose boxes meet [lo, hi], in order - as the scan of every box finds them - or None when
        the box asked about is too big for the grid to help."""
        q0 = np.floor(np.asarray(lo, float) / self.CELL).astype(np.int64)
        q1 = np.floor(np.asarray(hi, float) / self.CELL).astype(np.int64)
        n_ = q1 - q0 + 1
        if (n_ < 1).any() or int(n_.prod()) > 512:
            return None
        keys, rng, rep, wide = self.grid()
        cells = np.stack(np.meshgrid(*[np.arange(q0[d], q1[d] + 1) for d in range(3)], indexing="ij"), -1).reshape(-1, 3)
        code = self._code(cells)
        pos = np.searchsorted(keys, code)
        got = [wide]
        for c_, p_ in zip(code.tolist(), pos.tolist()):
            if p_ < len(keys) and keys[p_] == c_:
                s_, e_ = rng[p_]
                got.append(rep[s_:e_])
        cand = np.unique(np.concatenate(got)) if len(got) > 1 or len(wide) else np.zeros(0, np.int64)
        a, b = self
        m = (a[cand] <= hi).all(1) & (b[cand] >= lo).all(1)
        return cand[m]


def boxes(insts, flat_of, solid=None) -> tuple[np.ndarray, np.ndarray]:
    """(lo, hi): each instance's box in the model, +-inf for what is no solid (or has no shape) - worked out once
    for a model and handed to carrier() and covering() (each looked at every part of the model again).
    Each its shape's extent() where it stands - a shape's instances at once (the same numbers: 375,000 parts
    one at a time were 10 s; round 36)."""
    solid = solid or globals()["solid"]
    lo = np.full((len(insts), 3), np.inf)
    hi = np.full((len(insts), 3), -np.inf)
    groups: dict = {}
    for k, ins in enumerate(insts):
        if not solid(ins):
            continue
        f = flat_of(ins)
        if f is None or not len(f.tris):
            continue
        g = groups.get(id(f))
        if g is None:
            g = groups[id(f)] = (f, [])
        g[1].append(k)
    for f, ks in groups.values():
        ks = np.asarray(ks)
        M = np.stack([np.asarray(insts[k].m, float) for k in ks])
        RT = np.transpose(M[:, :3, :3], (0, 2, 1))
        t = M[:, None, :3, 3]
        a = np.abs(M[:, :3, :3])
        r_ = np.round(a)
        quarter = np.all(np.abs(a - r_) <= 1e-6 + 1e-5 * np.abs(r_), axis=(1, 2))       # (np.allclose, each)
        if quarter.any():
            blo, bhi = f.bbox()
            c = np.array([[x, y, z] for x in (blo[0], bhi[0]) for y in (blo[1], bhi[1]) for z in (blo[2], bhi[2])])
            w = np.matmul(c[None], RT[quarter]) + t[quarter]
            lo[ks[quarter]], hi[ks[quarter]] = w.min(1), w.max(1)
        if not quarter.all():
            c = f.__dict__.get("_verts")
            if c is None:
                p_ = f.tris.reshape(-1, 3) if len(f.tris) else f.lines.reshape(-1, 3)
                c = np.unique(np.round(p_, 3), axis=0) if len(p_) else np.zeros((1, 3))
                f.__dict__["_verts"] = c
            rest = np.nonzero(~quarter)[0]
            step = max(1, 400000 // max(len(c), 1))
            for s_ in range(0, len(rest), step):
                r2 = rest[s_:s_ + step]
                w = np.matmul(c[None], RT[r2]) + t[r2]
                lo[ks[r2]], hi[ks[r2]] = w.min(1), w.max(1)
    return _Boxes((lo, hi))


def _near(insts, flat_of, lo, hi, solid, bx=None):
    if bx is None:
        bx = tuple(boxes(insts, flat_of, solid))          # (looked in once: no grid made for it)
    if isinstance(bx, _Boxes):
        got = bx.near(lo, hi)
        if got is not None:
            return [int(k) for k in got if solid(insts[k])]
    a, b = bx
    return [int(k) for k in np.nonzero((a <= hi).all(1) & (b >= lo).all(1))[0] if solid(insts[k])]


def _slab_hits(insts, flat_of, collider, M, w, h, y0, y1, solid, skip=(), keyf=None, bx=None, mid=(0.0, 0.0, 0.0)):
    """The parts a box over the sticker's area (w x h, from y0 to y1 in the sticker's own frame: -y out of its
    front, +y into what it is on) runs into. keyf(instance): the collider's cache key of its part (the scope's
    key: an embedded part is told apart by its content). bx: boxes() of the instances, if worked out. mid: the
    middle of the sticker's back in its own frame, which the box is over (LDraw draws some away from their
    origin)."""
    mx, my, mz = (float(v) for v in mid)
    C = M.copy()
    C[:3, 3] = M[:3, :3] @ np.array([mx, my + (y0 + y1) / 2, mz]) + M[:3, 3]
    corners = np.array([[mx + x, my + y, mz + z] for x in (-w / 2, w / 2) for y in (y0, y1) for z in (-h / 2, h / 2)])
    wc = corners @ M[:3, :3].T + M[:3, 3]
    lo, hi = wc.min(0) - 0.5, wc.max(0) + 0.5
    box = _box_obj(max(w, 0.05), max(abs(y1 - y0), 0.05), max(h, 0.05), C)
    hits = []
    for k in _near(insts, flat_of, lo, hi, solid, bx):
        if k in skip:
            continue
        o, _ = collider.obj(insts[k], keyf(insts[k]) if keyf else insts[k].part, 0.1)
        if o is None:
            continue
        if collider.collide_objs(box, o) is not None:
            hits.append(k)
    return hits


def _shell_hits(insts, flat_of, collider, M, w, h, y0, y1, solid, skip=(), keyf=None, bx=None, mid=(0.0, 0.0, 0.0),
                bend=None):
    """_slab_hits over a sticker's area - bent round its face's axis where `bend` (r, wrap) says: a flat box
    for each part of it no more than 30 degrees round, square to the face there (its back's middle at M's
    origin)."""
    if not bend:
        return _slab_hits(insts, flat_of, collider, M, w, h, y0, y1, solid, skip, keyf=keyf, bx=bx, mid=mid)
    r = float(bend["r"])
    width = bend.get("wrap", "width") != "height"
    alpha = (w if width else h) / r
    nseg = max(1, int(math.ceil(math.degrees(alpha) / 30.0)))
    da = alpha / nseg
    chord = 2 * r * math.sin(da / 2)
    hits: list = []
    for j in range(nseg):
        phi = -alpha / 2 + (j + 0.5) * da
        c, s = math.cos(phi), math.sin(phi)
        S = np.eye(4)
        if width:
            S[:3, 0], S[:3, 1], S[:3, 2] = (c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0)
            S[:3, 3] = (r * s, r - r * c, 0.0)
            ww, hh = chord, h
        else:
            S[:3, 0], S[:3, 1], S[:3, 2] = (1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)
            S[:3, 3] = (0.0, r - r * c, r * s)
            ww, hh = w, chord
        for k in _slab_hits(insts, flat_of, collider, np.asarray(M, float) @ S, ww, hh, y0, y1, solid, skip,
                            keyf=keyf, bx=bx):
            if k not in hits:
                hits.append(k)
    return hits


def solid(ins) -> bool:
    return ins.role in ("part", "chain")


def carrier(insts, flat_of, collider, k, keyf=None, bx=None, bend=None) -> int | None:
    """The part sticker k is stuck on: what lies right behind its middle, else behind any of it, within 6 LDU (some
    official files draw their stickers a few LDU off their tiles). bend: bend_of() of a film bent round a face
    (its back's middle at its origin)."""
    ins = insts[k]
    f = flat_of(ins)
    if f is None or not len(f.tris):
        return None
    M = np.asarray(ins.m, float)
    if bend:
        w, h = bend["w"], bend["h"]
        mid = (0.0, 0.0, 0.0)
    else:
        w, h = size_of(f)
        lo, hi = f.bbox()
        mid = ((lo[0] + hi[0]) / 2, hi[1], (lo[2] + hi[2]) / 2)    # (its back's middle, wherever its origin is)
    for (ww, hh, y1) in ((min(w, 2.0), min(h, 2.0), 1.0), (w, h, 1.0), (w, h, 6.0)):
        hits = _shell_hits(insts, flat_of, collider, M, ww, hh, 0.02, y1, solid, skip={k}, keyf=keyf, bx=bx, mid=mid,
                           bend=bend)
        if hits:
            if len(hits) == 1:
                return hits[0]
            # the nearest of them: the one hit by the thinnest box behind
            for t in (0.3, 0.6, 1.0, 2.0, 4.0):
                near = [j for j in hits if j in _shell_hits(insts, flat_of, collider, M, ww, hh, 0.02, t, solid,
                                                            skip={k}, keyf=keyf, bx=bx, mid=mid, bend=bend)]
                if near:
                    return near[0]
            return hits[0]
    return None


def covering(insts, flat_of, collider, M, w, h, skip=(), keyf=None, bx=None, carrier=None, bend=None) -> list[int]:
    """The parts that stand on a sticker of w x h at M or press into it: anything in the 1 LDU in front of its
    face (a brick on a stickered tile, a stud next to a sticker made too big) - and a part other than the one it
    is on (`carrier`, or one in `skip`) with a face flush against that part where the sticker is: a brick put
    right in front of a sign has no face in the 1 LDU in front of it, its wall is thicker. bend: a film bent round
    a face (bend_of)."""
    ww, hh = max(w - 0.6, 0.1), max(h - 0.6, 0.1)
    hits = set(_shell_hits(insts, flat_of, collider, M, ww, hh, -1.3, -0.3, solid, skip, keyf=keyf, bx=bx, bend=bend))
    other = set(skip) | ({carrier} if carrier is not None else set())
    hits |= set(_shell_hits(insts, flat_of, collider, M, ww, hh, -0.3, -0.05, solid, other, keyf=keyf, bx=bx,
                            bend=bend))
    return sorted(hits)


EDGE_ONLY = 2.5    # LDU in from a sticker's edge: a part in front of no more than that hides its margin, nothing printed


def covered_share(insts, flat_of, collider, M, w, h, hits, carrier=None, keyf=None):
    """How much of a flat sticker of w x h at M the parts `hits` (covering()'s) hide - a patch is hidden when one
    of them stands in the 12 LDU in front of it -, in patches about 1.5 LDU across: (the share hidden, how far in from the sticker's nearest edge the hidden patches reach - LDU -, the
    world direction from its middle to the middle of what is hidden). A tile laid along a blade sign's edge
    hides a sliver of its margin, a ledge at a wall's foot the lower third of a sign on it - both were "stickers
    that cannot be seen" (round 33's cinema)."""
    ww, hh = max(w - 0.6, 0.1), max(h - 0.6, 0.1)
    nw, nh = max(1, min(24, int(math.ceil(ww / 1.5)))), max(1, min(24, int(math.ceil(hh / 1.5))))
    objs = []
    for k in hits:
        o, _ = collider.obj(insts[k], keyf(insts[k]) if keyf else insts[k].part, 0.1)
        if o is not None:
            objs.append((k, o))
    if not objs:
        return 0.0, 0.0, None
    M = np.asarray(M, float)
    pw, ph = ww / nw, hh / nh
    hidden = []
    for a in range(nw):
        for b in range(nh):
            cx, cz = -ww / 2 + (a + 0.5) * pw, -hh / 2 + (b + 0.5) * ph
            # (the part anywhere in the 12 LDU in front of the patch hides it: a tile laid on a stickered tile
            # touches it by its rim and its middle tube only - its underside is hollow)
            for y0, y1, flush in ((-12.0, -0.3, False), (-0.3, -0.05, True)):
                C = M.copy()
                C[:3, 3] = M[:3, :3] @ np.array([cx, (y0 + y1) / 2, cz]) + M[:3, 3]
                box = _box_obj(pw, abs(y1 - y0), ph, C)
                if any(not (flush and k == carrier) and collider.collide_objs(box, o) is not None for k, o in objs):
                    hidden.append((cx, cz))
                    break
    if not hidden:
        return 0.0, 0.0, None
    H = np.array(hidden)
    # how far in from the nearest edge of the sticker each hidden patch reaches (its far side)
    reach = float(max(min(w / 2 - abs(x_) + pw / 2, h / 2 - abs(z_) + ph / 2) for x_, z_ in hidden))
    c = H.mean(0)
    d = M[:3, :3] @ np.array([c[0], 0.0, c[1]])
    return len(hidden) / float(nw * nh), reach, d


def where_word(d) -> str:
    """Which part of a sticker a world direction from its middle points to, in words."""
    if d is None:
        return ""
    d = np.asarray(d, float)
    if float(np.linalg.norm(d)) < 1.0:
        return "its middle"
    k = int(np.argmax(np.abs(d)))
    if k == 1:
        return "its lower part" if d[1] > 0 else "its upper part"
    return f"its {'+' if d[k] > 0 else '-'}{'xyz'[k]} side"


# ---------------------------------------------------------------- the sheet

def flat_picture(renderer, scope, part: str, color: int, w_px: int, h_px: int):
    """An LDraw sticker drawn straight on (its front up, its top up the picture), at w_px x h_px."""
    from .document import Instance
    from .render import View
    ins = Instance(part, color, np.eye(4), (), 0, 0, False, "sticker")
    f = scope.flat(part)
    lo, hi = f.bbox()
    bb = np.array([[lo[0], -0.25, lo[2]], [hi[0], 0, hi[2]]])
    return renderer.render([ins], scope, None, size=(w_px, h_px), view=View(90, 0), bbox=bb, edges=False,
                           ambient=1.0)


def picture_of(session, part: str, color: int, w_px: int, h_px: int):
    """A sticker's picture as it is printed, w_px x h_px (RGB): one brickcad drew, its own picture over its film's
    colour; one of LDraw's, drawn straight on."""
    from PIL import Image
    scope = session.doc().scope
    f = scope.file(part)
    film = session.lib.colours.get(color)
    base = (255, 255, 255) if film.alpha < 255 else tuple(film.rgb)
    # (brickcad's own: its picture is the whole sticker, laid on straight. Anyone else's - LDraw's stickers of
    # official sets - may lay a picture on askew, mirrored or over part of it, and draw the rest as coloured
    # faces: drawn as it is, straight on)
    own = os.path.basename(str(part)).lower().startswith(PREFIX)
    tex = (getattr(f, "textures", None) or []) if own else []
    data = scope.texture(tex[0].png) if tex else None
    if data:
        im = Image.open(io.BytesIO(data)).convert("RGBA")
        b_ = bend_of(f)
        if b_ and b_["wrap"] == "height":
            im = im.transpose(Image.ROTATE_270)          # (kept turned for TEXMAP CYLINDRICAL: as printed)
        bg = Image.new("RGBA", im.size, base + (255,))
        bg.alpha_composite(im)
        return bg.convert("RGB").resize((max(1, w_px), max(1, h_px)), Image.LANCZOS)
    from .session import _renderer
    k = 2 if max(w_px, h_px) < 1200 else 1
    im = flat_picture(_renderer(session), scope, part, color, max(2, w_px * k), max(2, h_px * k))
    return im.convert("RGB").resize((max(1, w_px), max(1, h_px)), Image.LANCZOS)


def numbered(session, model=None) -> list[dict]:
    """The model's stickers by kind (part and film colour), numbered in the order the building comes to them:
    number, part, title, text, size (LDU and mm), count, ids, the parts they go on, print (brickcad drew it)."""
    rows = session.sticker_list(model)
    kinds: dict = {}
    order = {r["id"]: k for k, r in enumerate(rows)}         # (the model's own order within a step)
    for r in sorted(rows, key=lambda r: (r.get("step", 0), order[r["id"]])):
        k = (r["part"], r["color"])
        if k not in kinds:
            kinds[k] = dict(number=len(kinds) + 1, part=r["part"], color=r["color"], title=r["title"],
                            size=r["size"], size_mm=[round(r["size"][0] * LDU_MM, 1), round(r["size"][1] * LDU_MM, 1)],
                            count=0, ids=[], on=[])
            if r.get("text"):
                kinds[k]["text"] = r["text"]
            if r.get("print"):
                kinds[k]["print"] = True
        kinds[k]["count"] += 1
        kinds[k]["ids"].append(r["id"])
        if r.get("on"):
            kinds[k]["on"].append(r["on"])
    return list(kinds.values())


def sheet(session, out, model=None, dpi: int = 300) -> dict:
    """The model's stickers on A4 pages at their true size (out: a path without its suffix; out_1.png ... and
    out.pdf), numbered as numbered() numbers them, each copy with a thin grey line round it to cut along, and a
    50 mm bar to check the print's scale by."""
    from PIL import Image, ImageDraw
    kinds = numbered(session, model)
    if not kinds:
        return dict(stickers=0, note="no stickers in the model: sticker(on, text=...) puts one on")
    dpi = max(72, min(int(dpi), 600))
    mm = dpi / 25.4
    W, H = int(round(210 * mm)), int(round(297 * mm))
    margin, gap, lab = int(10 * mm), int(4 * mm), int(4.5 * mm)
    font, _, _ = font_for("0123456789 x mm", "sans", True, max(10, int(3 * mm)))
    small, _, _ = font_for("print at 100%", "sans", False, max(9, int(2.6 * mm)))
    lib = session.lib
    pages, notes = [], []

    def new_page():
        pg = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(pg)
        title = f"Stickers of {Path(str(getattr(session, 'path', None) or session.main)).stem} - print at 100% " \
                f"(no scaling): the bar is 50 mm"
        d.text((margin, margin - int(6 * mm)), title, fill=(0, 0, 0), font=small)
        y_bar = margin - int(1.5 * mm)
        d.line([(W - margin - int(50 * mm), y_bar), (W - margin, y_bar)], fill=(0, 0, 0), width=max(2, int(0.4 * mm)))
        for xx in (W - margin - int(50 * mm), W - margin):
            d.line([(xx, y_bar - int(1.2 * mm)), (xx, y_bar + int(1.2 * mm))], fill=(0, 0, 0), width=max(2, int(0.3 * mm)))
        pages.append(pg)
        return pg, d
    pg, d = new_page()
    x, y, row_h = margin, margin + int(2 * mm), 0
    for kd in kinds:
        w_px = max(2, int(round(kd["size"][0] * LDU_MM * mm)))
        h_px = max(2, int(round(kd["size"][1] * LDU_MM * mm)))
        if w_px > W - 2 * margin or h_px > H - 2 * margin - lab:
            notes.append(f"sticker {kd['number']} ({kd['size_mm'][0]} x {kd['size_mm'][1]} mm) is larger than the "
                         f"page: printed cut off - print it on A3, or in parts")
        try:
            code = colour_code(lib, kd["color"])
        except (KeyError, ValueError):
            code = 15
        im = picture_of(session, kd["part"] + ".dat", code, w_px, h_px)
        for c in range(kd["count"]):
            if x + w_px > W - margin and x > margin:
                x, y, row_h = margin, y + row_h + lab + gap, 0
            if y + h_px + lab > H - margin and y > margin + int(2 * mm):
                pg, d = new_page()
                x, y, row_h = margin, margin + int(2 * mm), 0
            pg.paste(im, (x, y))
            d.rectangle([x - 1, y - 1, x + w_px, y + h_px], outline=(150, 150, 150), width=1)
            d.text((x, y + h_px + int(0.8 * mm)), str(kd["number"]), fill=(0, 0, 0), font=font)
            x += w_px + gap
            row_h = max(row_h, h_px)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, pg in enumerate(pages):
        q = out.with_name(f"{out.name}_{k + 1}.png")
        pg.save(q, dpi=(dpi, dpi))
        paths.append(str(q))
    pdf = out.with_name(out.name + ".pdf")
    pages[0].save(pdf, "PDF", resolution=float(dpi), save_all=True, append_images=pages[1:])
    res = dict(pages=paths, pdf=str(pdf), stickers=[{k: v for k, v in kd.items() if k != "ids"} for kd in kinds],
               copies=sum(kd["count"] for kd in kinds),
               how=f"print at 100% (no 'fit to page') on sticker paper, {dpi} dpi; the bar on each page is 50 mm - "
                   f"measure it; cut along the grey lines")
    if notes:
        res["notes"] = notes
    return res

