"""Flexible parts (hoses, cables) laid along a smooth path between two ends.

A flexible element in LDraw is a chain of segment parts: an end segment at each end and middle segments
spaced along the path (the official straight versions, e.g. 71944 or 30527, show the spacing). The path is
a cubic Bezier leaving the start along its direction and arriving at the end against its direction;
segments follow a twist-free (parallel transported) frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FlexKind:
    title: str
    end: str            # end segment part
    mid: str            # middle segment part
    pitch: float        # LDU between middle segments
    start_gap: float    # from the start end segment to the first middle one
    end_gap: float      # from the last middle segment to the end segment
    end_inward: bool    # end segments' local +Y points into the hose (else out of it)
    stud_length: float = 20.0   # LDU per "L" in the part's length name


KINDS = {
    "ribbed_hose": FlexKind("Technic Ribbed Hose (71944)", "71944k01.dat", "71944k02.dat", 6.25, 6.25, 6.25, False),
    "hose_12l": FlexKind("Hose Flexible 12L (30527)", "30527k01.dat", "30527k02.dat", 5.1613, 17.703, 25.135, True),
    "hose_11_5l": FlexKind("Hose Flexible 11.5L (14301)", "14301k01.dat", "14301k02.dat", 5.24, 17.7, 25.2, True),
    "hose_10l": FlexKind("Hose Flexible 10L (27328)", "27328k01.dat", "27328k02.dat", 8.6, 20.0, 20.0, True),
}


def bezier_path(p0, t0, p3, t3, n=400):
    """Points and cumulative length of a cubic Bezier leaving p0 along t0 and arriving at p3 along -t3."""
    p0, p3 = np.asarray(p0, float), np.asarray(p3, float)
    t0 = np.asarray(t0, float) / np.linalg.norm(t0)
    t3 = np.asarray(t3, float) / np.linalg.norm(t3)
    L = max(np.linalg.norm(p3 - p0), 1e-6)
    p1 = p0 + t0 * L / 3
    p2 = p3 + t3 * L / 3            # t3 points out of the end connector, i.e. back along the path
    u = np.linspace(0, 1, n)[:, None]
    pts = (1 - u) ** 3 * p0 + 3 * (1 - u) ** 2 * u * p1 + 3 * (1 - u) * u ** 2 * p2 + u ** 3 * p3
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return pts, np.concatenate([[0], np.cumsum(seg)])


def _frames(pts):
    """Tangents and a twist-free normal along a polyline."""
    t = np.gradient(pts, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    a = np.array([0, -1.0, 0]) if abs(t[0][1]) < 0.9 else np.array([1.0, 0, 0])
    n = [a - t[0] * (a @ t[0])]
    n[0] /= np.linalg.norm(n[0])
    for i in range(1, len(t)):
        v = n[-1] - t[i] * (n[-1] @ t[i])
        nv = np.linalg.norm(v)
        n.append(v / nv if nv > 1e-9 else n[-1])
    return t, np.array(n)


def _pose(p, y_dir, x_dir):
    """4x4 with local +Y along y_dir and local +X along x_dir."""
    y = y_dir / np.linalg.norm(y_dir)
    x = x_dir - y * (x_dir @ y)
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = x, y, z
    m[:3, 3] = p
    return m


def lay(kind: FlexKind, p0, t0, p3, t3):
    """Segment parts (name, 4x4) for a hose from (p0, t0) to (p3, t3); returns them and the path length."""
    pts, s = bezier_path(p0, t0, p3, t3)
    L = float(s[-1])
    T, N = _frames(pts)

    def at(d):
        i = int(np.clip(np.searchsorted(s, d), 1, len(s) - 1))
        f = (d - s[i - 1]) / max(s[i] - s[i - 1], 1e-9)
        return pts[i - 1] + (pts[i] - pts[i - 1]) * f, T[i], N[i]

    out = []
    p, t, nn = at(0.0)
    out.append((kind.end, _pose(p, t if kind.end_inward else -t, nn)))
    usable = L - kind.start_gap - kind.end_gap
    count = max(0, int(np.floor(usable / kind.pitch + 1e-6)) + 1)
    if count > 1:
        step = usable / (count - 1)
    else:
        step = 0.0
    for k in range(count):
        p, t, nn = at(kind.start_gap + k * step)
        out.append((kind.mid, _pose(p, t, nn)))
    p, t, nn = at(L)
    out.append((kind.end, _pose(p, -t if kind.end_inward else t, nn)))
    return out, L


# parts made to be bent: a chain of short subfile references along local X (LDraw's flexible axles)
BENDABLE = {
    "flex_axle_7": "32580.dat", "flex_axle_11": "32199.dat", "flex_axle_12": "32200.dat",
    "flex_axle_14": "32201.dat", "flex_axle_16": "32202.dat", "flex_axle_19": "32235.dat",
}


# Rigid 3 mm hose ("Technic Flex-System Hose NL"; parts lists call it 75cNN): LDraw has each length as a straight
# part - an end cap, one tube segment scaled to the length, an end cap - along its local +Y.
RIGID_HOSE = {3: "76263", 4: "76250", 5: "76307", 6: "76279", 7: "76289", 8: "76260", 9: "76324", 10: "76348",
              11: "71505", 12: "71175", 13: "71551", 14: "71177", 15: "71194", 16: "71192", 17: "76270",
              18: "71582", 19: "22463", 20: "76276", 21: "70978", 22: "76252", 23: "76254", 24: "76277",
              26: "53475", 27: "70688", 28: "76280", 29: "76389", 30: "76282", 31: "76283", 32: "57274",
              33: "42688", 34: "22461", 38: "60778", 40: "46305", 45: "76281", 47: "80623", 53: "22296"}


def bend_tube(length, p0, t0, p3, t3, cap="u9053.dat", seg="77.dat", pitch=10.0):
    """A rigid hose `length` LDU long laid from (p0, leaving along t0) to (p3, arriving along -t3): an end cap,
    short pieces of the tube along the path, an end cap - the straight part's own build, bent.
    Returns [(name, 16, 4x4)] and the path's length. Raises if the ends are farther apart than the hose."""
    pts, s = path_of_length(p0, t0, p3, t3, length)
    T, N = _frames(pts)

    def at(d):
        d = float(np.clip(d, 0.0, s[-1]))
        i = int(np.clip(np.searchsorted(s, d), 1, len(s) - 1))
        f = (d - s[i - 1]) / max(s[i] - s[i - 1], 1e-9)
        return pts[i - 1] + (pts[i] - pts[i - 1]) * f, T[i], N[i]

    def frame(p, y, n, scale=1.0):
        y = y / np.linalg.norm(y)
        x = n - y * (n @ y)
        x = x / max(np.linalg.norm(x), 1e-9)
        F = np.eye(4)
        F[:3, 0], F[:3, 1], F[:3, 2] = x, y * scale, np.cross(x, y)
        F[:3, 3] = p
        return F

    out = []
    p, t, n = at(0.0)
    out.append((cap, 16, frame(p, t, n)))
    k = max(1, int(round((length - 2.0) / pitch)))
    edges = np.linspace(1.0, length - 1.0, k + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        pa, _, na = at(a)
        pb, _, _ = at(b)
        out.append((seg, 16, frame(pa, pb - pa, na, scale=float(np.linalg.norm(pb - pa)))))
    p, t, n = at(length)
    out.append((cap, 16, frame(p, -t, -n)))
    return out, float(s[-1])


def path_of_length(p0, t0, p3, t3, length, n=400):
    """A cubic Bezier from p0 (leaving along t0) to p3 (arriving along -t3) that is `length` long: the handles
    are lengthened or shortened to fit. Raises if the ends are farther apart than the length allows."""
    p0, p3 = np.asarray(p0, float), np.asarray(p3, float)
    t0 = np.asarray(t0, float) / np.linalg.norm(t0)
    t3 = np.asarray(t3, float) / np.linalg.norm(t3)
    D = float(np.linalg.norm(p3 - p0))
    if D > length + 0.5:
        raise ValueError(f"the ends are {D:.1f} LDU apart; the part is only {length:.1f} long")
    u = np.linspace(0, 1, n)[:, None]

    def path(h):
        p1, p2 = p0 + t0 * h, p3 + t3 * h
        pts = (1 - u) ** 3 * p0 + 3 * (1 - u) ** 2 * u * p1 + 3 * (1 - u) * u ** 2 * p2 + u ** 3 * p3
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        return pts, s

    lo, hi = 0.0, max(length, 1.0)
    while path(hi)[1][-1] < length and hi < 50 * length:
        hi *= 2
    for _ in range(50):
        mid = (lo + hi) / 2
        if path(mid)[1][-1] < length:
            lo = mid
        else:
            hi = mid
    pts, s = path((lo + hi) / 2)
    return pts, s


def bend(refs, x0, x1, p0, t0, p3, t3):
    """Re-pose a bendable part's references (color, 4x4, name) along a path from (p0, t0) to (p3, t3): a
    reference at local x goes to arc length x - x0, the part's local X along the path, Y and Z carried round
    without twist. Returns [(name, color, 4x4)] and the path's length."""
    length = x1 - x0
    pts, s = path_of_length(p0, t0, p3, t3, length)
    T, N = _frames(pts)
    out = []
    for color, m, name in refs:
        d = float(np.clip(m[0, 3] - x0, 0.0, length))
        i = int(np.clip(np.searchsorted(s, d), 1, len(s) - 1))
        f = (d - s[i - 1]) / max(s[i] - s[i - 1], 1e-9)
        p = pts[i - 1] + (pts[i] - pts[i - 1]) * f
        t, n = T[i], N[i]
        F = np.eye(4)
        F[:3, 0], F[:3, 1], F[:3, 2] = t, n, np.cross(t, n)
        F[:3, 3] = p
        local = m.copy()
        local[0, 3] = 0.0
        out.append((name, color, F @ local))
    return out, float(s[-1])
