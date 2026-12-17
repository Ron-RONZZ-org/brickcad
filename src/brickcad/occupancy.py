"""Which stud cells a placed part really fills, layer by layer, from its shape - not from its box.

A cell is 20 x 20 LDU (place_on_grid's cell [i, k] spans x 20i..20i+20, z 20k..20k+20) and a layer is one plate,
8 LDU (level L spans y = -8L down to -8(L+1)... up is -y). A part fills a cell of a layer where its surface passes
through the inside of that box: an arch's legs fill their cells all the way up and its middle only where the
curve is, a slope's low end fills the bottom layer only, a plant's leaves fill the cells they spread over at the
height they are. The surface is sampled every 2.5 LDU or closer; points within 0.3 LDU of a cell's or a layer's
boundary are not counted (a brick's outer face lies on the boundary between its cell and the next, its top face
on the boundary between its layer and the one above). A part's studs reach 4 LDU into the layer above without
filling it: points in that band over a part whose studs point up are not counted either. A cell entirely inside
a solid with no surface through it (rare: LDraw parts are hollow underneath) counts as empty.
"""
from __future__ import annotations

import numpy as np

_SAMPLES: dict[str, np.ndarray] = {}
_EDGE = 2.5
_MARGIN = 0.3


def surface_points(fl, name: str | None = None) -> np.ndarray:
    """Points on a part's surface, no two neighbours further apart than about 2.5 LDU (in its own axes)."""
    if name is not None and name in _SAMPLES:
        return _SAMPLES[name]
    T = np.asarray(fl.tris, float).reshape(-1, 3, 3)
    if not len(T):
        out = np.zeros((0, 3))
    else:
        e = np.stack([np.linalg.norm(T[:, 1] - T[:, 0], axis=1), np.linalg.norm(T[:, 2] - T[:, 1], axis=1),
                      np.linalg.norm(T[:, 0] - T[:, 2], axis=1)], axis=1).max(1)
        n = np.maximum(1, np.ceil(e / _EDGE).astype(int))
        pts = [T.reshape(-1, 3)]
        for k in np.unique(n):
            if k <= 1:
                continue
            sel = T[n == k]
            # barycentric grid with k divisions: (a, b, c) = (i, j, k - i - j) / k
            ij = np.array([(i, j) for i in range(k + 1) for j in range(k + 1 - i)], float) / k
            w = np.column_stack([ij[:, 0], ij[:, 1], 1.0 - ij[:, 0] - ij[:, 1]])         # (m, 3)
            pts.append(np.einsum("mw,twc->tmc", w, sel).reshape(-1, 3))
        out = np.unique(np.round(np.concatenate(pts), 2), axis=0)
    if name is not None:
        _SAMPLES[name] = out
    return out


_PLACED: dict = {}
_STUDLESS: dict = {}


def _studless(fl, name, studs, skey):
    """A part's surface points less its studs' (studs: [(origin, axis)] in its own axes) - once a part, not each
    time it is placed."""
    k_ = (name, skey) if name is not None else None
    if k_ is not None and k_ in _STUDLESS:
        return _STUDLESS[k_]
    P = surface_points(fl, name)
    if len(P):
        # (each stud against the points within 7.8 LDU of it along x - its cylinder's reach - not all of them: a
        # straight of track has 48 studs and some 100,000 points)
        keep = np.ones(len(P), bool)
        order = np.argsort(P[:, 0], kind="stable")
        px = P[order, 0]
        for o, a in studs:
            o, a = np.asarray(o, float), np.asarray(a, float)
            i0, i1 = np.searchsorted(px, [o[0] - 7.8, o[0] + 7.8])
            if i1 <= i0:
                continue
            cand = order[i0:i1]
            d = P[cand] - o
            near = (np.abs(d[:, 1]) < 7.8) & (np.abs(d[:, 2]) < 7.8)
            cand, d = cand[near], d[near]
            h = d @ a
            r = np.linalg.norm(d - np.outer(h, a), axis=1)
            keep[cand[(h > 0.05) & (h < 4.5) & (r < 6.3)]] = False
        P = P[keep]
    if k_ is not None:
        if len(_STUDLESS) > 5000:
            _STUDLESS.clear()
        _STUDLESS[k_] = P
    return P


def filled_cells(fl, m, name: str | None = None, studs_up: bool | None = None, levels=None,
                 margin: float | None = None, studs=None) -> dict:
    """{level: set of (i, k)} that a part with geometry `fl` placed at 4x4 `m` fills, by its shape. levels:
    only these (a range or a set), to spare the rest. studs_up: whether its studs point up (worked out from the
    shape's top when None is given - a part's top face 4 LDU under the top of its box). margin: how far into a
    cell (LDU) the shape must reach to fill it - by default a hair (0.3), so that nothing collides; a measure of
    what a part leaves open takes more (an arch's inner face can stand 1 LDU inside the cell beside its leg).
    studs: [(origin, axis)] of studs in the part's own axes, each to fill nothing - they reach into the level over
    them without filling it, wherever they stand (an arch stepped on top has studs at three heights; studs_up
    leaves out the band of the highest only)."""
    mg = _MARGIN if margin is None else float(margin)
    # (a tuple of ((x, y, z), (ax, ay, az)) - low_studs' - is its own key; a list is rounded into one: a yard of 9V
    # track, 48 studs a piece, made a key of 48 rounded arrays on every call and plan() took twice as long)
    skey = studs if isinstance(studs, tuple) else \
        tuple(tuple(round(float(v), 2) for v in np.asarray(o, float)) for o, _ in (studs or ()))
    key = None
    if name is not None:
        key = (name, bool(studs_up), np.round(np.asarray(m, float), 4).tobytes(), mg, skey)
        if key in _PLACED:
            got = _PLACED[key]
            return got if levels is None else {L: c for L, c in got.items() if L in set(int(v) for v in levels)}
    P = _studless(fl, name, studs, skey) if studs else surface_points(fl, name)
    if not len(P):
        return {}
    R, t = np.asarray(m, float)[:3, :3], np.asarray(m, float)[:3, 3]
    W = P @ R.T + t
    keep = np.ones(len(W), bool)
    if studs_up:
        # the band its studs stand in, over its top face: they reach into the layer above without filling it
        top = float(W[:, 1].min())
        keep &= ~(W[:, 1] < top + 4.0 + 1e-6)
    W = W[keep]
    x, y, z = W[:, 0], W[:, 1], W[:, 2]
    fx, fz, fy = x / 20.0, z / 20.0, -y / 8.0
    ok = (np.abs(fx - np.round(fx)) * 20.0 > mg) & (np.abs(fz - np.round(fz)) * 20.0 > mg) & \
         (np.abs(fy - np.round(fy)) * 8.0 > mg)
    ci, ck, lv = np.floor(fx[ok]).astype(int), np.floor(fz[ok]).astype(int), np.floor(fy[ok]).astype(int)
    out: dict[int, set] = {}
    for L in np.unique(lv):
        q = lv == L
        out[int(L)] = set(zip(ci[q].tolist(), ck[q].tolist()))
    if key is not None:
        if len(_PLACED) > 20000:
            _PLACED.clear()
        _PLACED[key] = out
    return out if levels is None else {L: c for L, c in out.items() if L in set(int(v) for v in levels)}
