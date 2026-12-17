"""Designed interference that connectors do not describe: meshing gears, tyres on rims, springs on
shock absorbers, chains and treads on sprockets. Each is excused only where it physically happens
(e.g. gear contacts must lie in both gears' tooth bands), and becomes a joint of its own kind.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

_TEETH = re.compile(r"(\d+)\s+(?:Tooth|Teeth)", re.I)


@dataclass
class PartKind:
    kind: str               # gear, worm, rack, tyre, rim, spring, shock, chain, sprocket, other
    teeth: int = 0
    axis: np.ndarray | None = None      # part space
    center: np.ndarray | None = None    # part space
    r_out: float = 0.0                  # outer radius about the axis
    half: float = 0.0                   # half its length along the axis


def classify(title: str) -> str:
    t = title.lstrip("=~_").lower()
    if "worm" in t and ("gear" in t or "screw" in t):
        return "worm"
    if "gear rack" in t or "rack" in t and "gear" in t:
        return "rack"
    if "technic gear" in t or "gearwheel" in t or "differential" in t or ("turntable" in t and "tooth" in t) \
            or "gear ring" in t or "technic turntable" in t or "gear stepper" in t:
        return "gear"
    if t.startswith("tyre") or "traction band" in t or t.startswith("tire"):
        return "tyre"
    if t.startswith("glass for"):
        return "glass"
    if t.startswith("wheel") or "wheel rim" in t or "train wheel" in t or "hub" in t:
        return "rim"
    if "spring" in t:
        return "spring"
    if "shock absorber" in t:
        return "shock"
    if "chain" in t or "tread" in t:
        return "chain"
    if "sprocket" in t:
        return "sprocket"
    return "other"


class Kinds:
    def __init__(self, cdb):
        self.cdb = cdb
        self._cache: dict = {}

    def of(self, part: str, scope, flat, title: str) -> PartKind:
        key = scope.key(part) if scope is not None else part
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        kind = classify(title)
        pk = PartKind(kind)
        if kind != "other" and flat is not None and len(flat.tris):
            m = _TEETH.search(title)
            pk.teeth = int(m.group(1)) if m else 0
            ax, c = None, None
            if kind in ("gear", "worm", "rim", "sprocket", "spring", "shock"):
                cs = [cc for cc in self.cdb.of(part, scope) if cc.kind == "cyl"]
                if cs:
                    cc = min(cs, key=lambda q: np.linalg.norm(q.origin))
                    ax, c = cc.axis, cc.origin - cc.axis * (cc.origin @ cc.axis)
            if ax is None:
                ax, c = _sym_axis(flat)
            pk.axis, pk.center = ax, c
            if kind == "gear" and pk.teeth >= 6:
                # The axis the teeth go round, as the gear tables have it: a differential's nearest cylinder
                # connector is the pin its bevel gears sit on, across its own axle. The band its teeth are
                # looked for in lay about that pin - a pinion on one side of the ring had every contact in it
                # and was a mesh, the same pinion on the other side had one 0.8 LDU out and was a clash.
                try:
                    from .gears import _gear_axis
                    P = np.unique(np.round(flat.tris.reshape(-1, 3), 3), axis=0)
                    ax, c = _gear_axis(P, pk, pk.teeth)
                    pk.axis, pk.center = ax, c
                except Exception:
                    ax, c = pk.axis, pk.center
            p = flat.tris.reshape(-1, 3) - c
            pk.r_out = float(np.linalg.norm(p - np.outer(p @ ax, ax), axis=1).max())
            s = p @ ax
            pk.half = float((s.max() - s.min()) / 2)
        self._cache[key] = pk
        return pk


def _sym_axis(flat):
    p = flat.tris.reshape(-1, 3)
    lo, hi = p.min(0), p.max(0)
    e = hi - lo
    c = (lo + hi) / 2
    best, k = 1e9, 1
    for i in range(3):
        o = [j for j in range(3) if j != i]
        d = abs(e[o[0]] - e[o[1]]) / max(e[o[0]], e[o[1]], 1e-9)
        if d < best:
            best, k = d, i
    ax = np.zeros(3); ax[k] = 1.0
    return ax, c


def _radial(pts, m, pk):
    R, t = m[:3, :3], m[:3, 3]
    a = R @ pk.axis
    a /= np.linalg.norm(a)
    c = R @ pk.center + t
    v = pts - c
    s = v @ a
    return np.linalg.norm(v - np.outer(s, a), axis=1), s, a, c


def seated(ia, ib, ka: PartKind, kb: PartKind, box_a, box_b) -> str | None:
    """A designed fit between two parts that do not touch: a tyre around a rim (coaxial, the rim's centre
    within the tyre's width) or a window glass inside its frame (box inside the frame's box)."""
    kinds = {ka.kind, kb.kind}
    if "tyre" in kinds and kinds & {"rim", "tyre"} and len(kinds) == 2:
        ty, rim, it, ir = (ka, kb, ia, ib) if ka.kind == "tyre" else (kb, ka, ib, ia)
        if ty.axis is None or rim.axis is None:
            return None
        a_t = it.m[:3, :3] @ ty.axis
        a_r = ir.m[:3, :3] @ rim.axis
        a_t, a_r = a_t / np.linalg.norm(a_t), a_r / np.linalg.norm(a_r)
        if abs(a_t @ a_r) < 0.99:
            return None
        d = (ir.m[:3, :3] @ rim.center + ir.m[:3, 3]) - (it.m[:3, :3] @ ty.center + it.m[:3, 3])
        if np.linalg.norm(d - a_t * (d @ a_t)) > 2.0 or abs(d @ a_t) > ty.half + 2.0:
            return None
        return "tyre"
    if "glass" in kinds and len(kinds) == 2:
        (glo, ghi), (flo, fhi) = (box_a, box_b) if ka.kind == "glass" else (box_b, box_a)
        if (glo >= flo - 2.0).all() and (ghi <= fhi + 2.0).all():
            return "glass"
    return None


def explain(ia, ib, ka: PartKind, kb: PartKind, pts: np.ndarray) -> str | None:
    """Kind of designed fit that explains all contact points `pts` between instances ia, ib, or None."""
    kinds = {ka.kind, kb.kind}
    if "other" in kinds:
        return None
    if ka.kind == kb.kind == "gear" or kinds <= {"gear", "worm", "rack", "chain", "sprocket"} and "gear" in kinds \
            or kinds == {"worm", "gear"}:
        ok = np.ones(len(pts), bool)
        for ins, pk in ((ia, ka), (ib, kb)):
            if pk.kind in ("gear", "worm", "sprocket"):
                rad, _, _, _ = _radial(pts, ins.m, pk)
                band = 8.0 if pk.kind == "gear" else 6.0
                ok &= (rad >= pk.r_out - band) & (rad <= pk.r_out + 1.0)
        return "gear" if ok.all() else None
    if kinds == {"chain", "sprocket"} or kinds == {"chain", "rim"} or kinds == {"chain", "chain"}:
        return "track"
    if "tyre" in kinds:
        ty, other, it, io = (ka, kb, ia, ib) if ka.kind == "tyre" else (kb, ka, ib, ia)
        if other.kind not in ("rim", "tyre", "gear", "sprocket"):
            return None
        a_t = it.m[:3, :3] @ ty.axis
        a_o = io.m[:3, :3] @ other.axis
        if abs(a_t @ a_o) / (np.linalg.norm(a_t) * np.linalg.norm(a_o)) < 0.99:
            return None
        c_t = it.m[:3, :3] @ ty.center + it.m[:3, 3]
        c_o = io.m[:3, :3] @ other.center + io.m[:3, 3]
        d = c_o - c_t
        a = a_t / np.linalg.norm(a_t)
        if np.linalg.norm(d - a * (d @ a)) > 2.0:
            return None
        return "tyre"
    if kinds == {"spring", "shock"} or kinds == {"spring"}:
        return "spring"
    return None
