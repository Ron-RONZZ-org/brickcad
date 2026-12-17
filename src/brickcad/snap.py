"""Connectors of parts.

Source data: the LDCad shadow library's SNAP_* meta commands (CC BY-SA 4.0, see data/shadow/LICENSE.md),
plus brickcad's own overlay (src/brickcad/overlay/*.dat, same syntax) for parts the shadow library lacks or
gets wrong. Connector information is inherited down the type-1 reference tree: a part gets the connectors of
the primitives and subparts it references, transformed by the reference matrix.

A cylindrical connector (kind "cyl") is a sequence of sections laid along its axis. The axis starts at the
connector origin and runs along the connector's local -Y direction (LDraw's "up"); with center=True the
sections are centred on the origin instead. We keep, per connector:
    m      4x4 frame; column 1 (local Y) negated is the axis direction `d`
    s0     axial coordinate where the first section starts (0, or -len/2 when centred)
    secs   [(shape, radius, length), ...] in order along `d`
    capA / capB  whether the start / end of the section run is closed
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .ldraw import Library, LFile, Scope, base_name, norm_name

_ATTR = re.compile(r"\[\s*([A-Za-z]+)\s*=\s*([^\]]*)\]")

KINDS = {"SNAP_CYL": "cyl", "SNAP_CLP": "clp", "SNAP_FGR": "fgr", "SNAP_GEN": "gen", "SNAP_SPH": "gen"}


@dataclass
class Conn:
    kind: str                    # cyl | clp | fgr | gen
    male: bool
    m: np.ndarray                # 4x4, rotation part orthonormal
    group: str = ""
    id: str = ""
    secs: tuple = ()             # cyl: ((shape, r, len), ...)
    center: bool = False
    slide: bool = False
    capA: bool = False
    capB: bool = False
    radius: float = 0.0          # clp, fgr
    length: float = 0.0          # clp
    seq: tuple = ()              # fgr finger widths
    first_male: bool = False     # fgr: gender of the first finger
    bounding: tuple = ()         # gen: ("pnt",) | ("box", x, y, z) | ("cube", s) | ("cyl", r, len) | ("sph", r)
    match: str = "shape"         # gen
    placement: str = "abs"       # gen
    scale: str = "none"
    src: str = ""                # file that declared it

    # ---- derived geometry
    @property
    def total(self) -> float:
        if self.kind == "cyl":
            return float(sum(s[2] for s in self.secs))
        if self.kind == "clp":
            return self.length
        if self.kind == "fgr":
            return float(sum(self.seq))
        return 0.0

    @property
    def s0(self) -> float:
        return -self.total / 2 if self.center else 0.0

    @property
    def origin(self) -> np.ndarray:
        return self.m[:3, 3]

    @property
    def axis(self) -> np.ndarray:
        return -self.m[:3, 1]

    def transformed(self, M: np.ndarray, src: str | None = None) -> "Conn":
        """This connector seen through the reference matrix M (which may scale or mirror)."""
        R = M[:3, :3] @ self.m[:3, :3]
        sx, sy, sz = np.linalg.norm(R, axis=0)
        out = Conn(**{k: getattr(self, k) for k in self.__dataclass_fields__})
        if src is not None:
            out.src = src
        y = R[:, 1] / (sy or 1)
        x = R[:, 0] / (sx or 1)
        x = x - y * (x @ y)
        nx = np.linalg.norm(x)
        x = x / nx if nx > 1e-9 else _perp(y)
        z = np.cross(x, y)
        mm = np.eye(4)
        mm[:3, 0], mm[:3, 1], mm[:3, 2] = x, y, z
        mm[:3, 3] = M[:3, :3] @ self.m[:3, 3] + M[:3, 3]
        out.m = mm
        ys = sy if self.scale in ("YOnly", "YandR") else 1.0
        rs = (sx + sz) / 2 if self.scale in ("ROnly", "YandR") else 1.0
        if abs(ys - 1) > 1e-6 or abs(rs - 1) > 1e-6:
            if self.kind == "cyl":
                out.secs = tuple((sh, r * rs, ln * ys) for sh, r, ln in self.secs)
            elif self.kind == "clp":
                out.radius, out.length = self.radius * rs, self.length * ys
            elif self.kind == "fgr":
                out.radius, out.seq = self.radius * rs, tuple(w * ys for w in self.seq)
        return out

    def describe(self) -> str:
        g = "M" if self.male else "F"
        if self.kind == "cyl":
            body = " ".join(f"{sh}{r:g}x{ln:g}" for sh, r, ln in self.secs)
        elif self.kind == "clp":
            body = f"r{self.radius:g} len{self.length:g}"
        elif self.kind == "fgr":
            body = f"r{self.radius:g} seq{'/'.join(f'{w:g}' for w in self.seq)}"
        else:
            body = " ".join(str(b) for b in self.bounding)
        return f"{self.kind}:{g} {body}" + (f" [{self.group}]" if self.group else "")


def _perp(v):
    a = np.array([1.0, 0, 0]) if abs(v[0]) < 0.9 else np.array([0, 0, 1.0])
    p = a - v * (a @ v)
    return p / np.linalg.norm(p)


def _nums(s: str) -> list[float]:
    return [float(x) for x in s.split()]


def _mat(pos: str | None, ori: str | None) -> np.ndarray:
    m = np.eye(4)
    if ori:
        v = _nums(ori)
        if len(v) == 9:
            m[:3, :3] = np.array(v).reshape(3, 3)
    if pos:
        v = _nums(pos)
        if len(v) == 3:
            m[:3, 3] = v
    return m


def _grid(spec: str | None) -> list[np.ndarray]:
    if not spec:
        return [np.zeros(3)]
    toks = spec.split()
    axes, i = [], 0
    while i < len(toks) and len(axes) < 3:
        c = toks[i] == "C" or toks[i] == "c"
        if c:
            i += 1
        try:
            axes.append([c, int(float(toks[i]))])
        except (ValueError, IndexError):
            break
        i += 1
        if i < len(toks) and toks[i] not in ("C", "c") and len(axes) >= 2 and len(toks) - i in (len(axes),):
            break
    steps = [float(x) for x in toks[i:]]
    # 2-axis form means X and Z; 3-axis form means X, Y, Z
    if len(axes) == 2:
        layout = [(axes[0], 0), (axes[1], 2)]
    else:
        layout = [(axes[0], 0), (axes[1], 1), (axes[2], 2)]
    defaults = {0: 20.0, 1: 24.0, 2: 20.0}
    st = {}
    for k, (_, ax) in enumerate(layout):
        st[ax] = steps[k] if k < len(steps) and steps[k] != 0 else defaults[ax]
    pts = [np.zeros(3)]
    for (c, n), ax in layout:
        vals = [(j - (n - 1) / 2) * st[ax] if c else j * st[ax] for j in range(max(n, 1))]
        new = []
        for p in pts:
            for v in vals:
                q = p.copy(); q[ax] = v; new.append(q)
        pts = new
    return pts


def _caps(spec: str, male: bool) -> tuple[bool, bool]:
    spec = (spec or "one").strip()
    if spec == "two":
        return True, True
    if spec == "none":
        return False, False
    if spec == "A":
        return True, False
    if spec == "B":
        return False, True
    return (True, False) if male else (False, True)


def parse_snap(body: str, src: str = "") -> tuple[str, dict]:
    """body = '!LDCAD SNAP_CYL [k=v] ...' -> (keyword, attrs)."""
    w = body.split(None, 2)
    kw = w[1] if len(w) > 1 else ""
    attrs = {k.lower(): v.strip() for k, v in _ATTR.findall(body)}
    return kw, attrs


def make_conns(kw: str, a: dict, src: str) -> list[Conn]:
    kind = KINDS.get(kw)
    if kind is None:
        return []
    base = _mat(a.get("pos"), a.get("ori"))
    male = a.get("gender", "M").upper().startswith("M")
    c = Conn(kind=kind, male=male, m=base, group=a.get("group", ""), id=a.get("id", ""),
             center=a.get("center", "false").lower() == "true",
             slide=a.get("slide", "false").lower() == "true",
             scale=a.get("scale", "none"), src=src)
    if kind == "cyl":
        toks = a.get("secs", "").split()
        secs = []
        for i in range(0, len(toks) - 2, 3):
            try:
                secs.append((toks[i], float(toks[i + 1]), float(toks[i + 2])))
            except ValueError:
                pass
        if not secs:
            return []
        c.secs = tuple(secs)
        c.capA, c.capB = _caps(a.get("caps", "one"), male)
    elif kind == "clp":
        c.male = False
        c.radius = float(a.get("radius", 4))
        c.length = float(a.get("length", 8))
    elif kind == "fgr":
        c.radius = float(a.get("radius", 4) or 4)
        c.seq = tuple(_nums(a.get("seq", "")))
        c.first_male = a.get("genderofs", "M").upper().startswith("M")
        c.male = c.first_male
        # fingers sit centred on the snap's origin unless it says otherwise (the shadow library writes
        # center=false where it means it, 9 times in 335; a door's 132-long finger at y=70 spans 4..136 and its
        # frame's 2/132/2 at y=70 spans 2..138). Stacking them from the origin put a door 2 LDU up its frame.
        c.center = a.get("center", "true").lower() == "true"
    elif kind == "gen":
        if kw == "SNAP_SPH":
            c.bounding = ("sph", float(a.get("radius", 4)))
            c.match, c.placement = "size", "free"
        else:
            b = a.get("bounding", "pnt").split()
            c.bounding = (b[0],) + tuple(float(x) for x in b[1:]) if b else ("pnt",)
            c.match = a.get("match", "shape")
            c.placement = a.get("placement", "abs")
    out = []
    for g in _grid(a.get("grid")):
        cc = Conn(**{k: getattr(c, k) for k in c.__dataclass_fields__})
        mm = base.copy()
        mm[:3, 3] = base[:3, 3] + base[:3, :3] @ g
        cc.m = mm
        out.append(cc)
    return out


class Connectors:
    """Computes (and caches) the connectors of library and document files."""

    def __init__(self, lib: Library):
        self.lib = lib
        self._cache: dict[str, list[Conn]] = {}
        self._overlay = self._load_overlay()

    def _load_overlay(self) -> dict[str, list[str]]:
        from .config import paths
        out: dict[str, list[str]] = {}
        d = paths().overlay
        if d.exists():
            for p in sorted(d.glob("*.dat")):
                if p.name.startswith("."):
                    continue            # (macOS leaves "._plates.dat" beside a file copied to a disk or an archive)
                for line in p.read_text(encoding="utf-8").splitlines():
                    s = line.strip()
                    if s.startswith("0 FILE "):
                        cur = norm_name(s[7:])
                        out.setdefault(cur, [])
                    elif s.startswith("0 !LDCAD") or s.startswith("0 !BRICKCAD"):
                        out.setdefault(cur, []).append(s[2:])
        return out

    def of(self, name: str, scope: Scope | None = None) -> list[Conn]:
        key = norm_name(name)
        if key.startswith("b/b") and not self.lib.has(key) and self.lib.has(key[3:]):
            key = key[3:]
        if scope is not None and key in scope.files:
            base = base_name(key)
            if base != key and self.lib.has(base):
                hit = self.of(base)
                if hit:
                    return hit
            ck = ("emb", key, scope.files[key].digest)
            hit = self._cache.get(ck)
            if hit is None:
                self._cache[ck] = []
                hit = self._compute(scope.files[key], lambda n: self.of(n, scope), cache=False)
                self._cache[ck] = hit
            return hit
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        self._cache[key] = []   # cycle guard
        f = self.lib.file(key)
        if f is None:
            return []
        out = self._compute(f, lambda n: self.of(n), cache=True)
        self._cache[key] = out
        return out

    def _compute(self, f: LFile, child, cache: bool) -> list[Conn]:
        own: list[Conn] = []
        clear_all = False
        clear_ids: set[str] = set()
        lines = [s for _, s in f.snaps]
        ov = self._overlay.get(f.name)
        if ov is not None:
            if any(s.startswith("!BRICKCAD REPLACE") for s in ov):
                lines = []
            lines = lines + [s.replace("!BRICKCAD", "!LDCAD", 1) for s in ov if not s.startswith("!BRICKCAD REPLACE")]
        for body in lines:
            kw, a = parse_snap(body)
            if kw == "SNAP_CLEAR":
                key = a.get("id") or a.get("group")
                if key:
                    clear_ids.add(key)
                else:
                    clear_all = True
            elif kw == "SNAP_INCL":
                ref = a.get("ref")
                if not ref:
                    continue
                sub = child(norm_name(ref))
                base = _mat(a.get("pos"), a.get("ori"))
                for g in _grid(a.get("grid")):
                    mm = base.copy()
                    mm[:3, 3] = base[:3, 3] + base[:3, :3] @ g
                    own += [c.transformed(mm, f.name) for c in sub]
            else:
                own += make_conns(kw, a, f.name)
        inherited: list[Conn] = []
        if not clear_all:
            for r in f.refs:
                for c in child(r.name):
                    if c.id and c.id in clear_ids or c.group and c.group in clear_ids:
                        continue
                    inherited.append(c.transformed(r.m))
        return _dedupe(own, inherited)


def _extent(c: Conn):
    a = c.origin + c.axis * c.s0
    b = c.origin + c.axis * (c.s0 + c.total)
    return a, b


def _covers(big: Conn, small: Conn) -> bool:
    """small lies on big's axis, inside big's extent, same kind and gender."""
    if big.kind != small.kind or big.male != small.male or big.group != small.group:
        return False
    if abs(abs(big.axis @ small.axis) - 1) > 1e-3:
        return False
    d = small.origin - big.origin
    if np.linalg.norm(d - big.axis * (d @ big.axis)) > 0.05:
        return False
    if big.kind == "gen":
        return np.linalg.norm(d) < 0.05 and big.bounding == small.bounding
    lo, hi = sorted((big.s0, big.s0 + big.total))
    a, b = _extent(small)
    sa, sb = sorted(((a - big.origin) @ big.axis, (b - big.origin) @ big.axis))
    return sa >= lo - 0.05 and sb <= hi + 0.05


def _sig(c: Conn):
    o = np.round(c.origin * 20).astype(int)
    a = np.round(c.axis * 1000).astype(int)
    return (c.kind, c.male, c.group, tuple(o), tuple(a), c.secs, c.s0, c.radius, c.seq, c.bounding)


def _dedupe(own: list[Conn], inherited: list[Conn]) -> list[Conn]:
    """Drop inherited connectors that an own one already covers, and exact repeats (O(n * own))."""
    out = list(own)
    seen = {_sig(c) for c in own}
    for c in inherited:
        if own and any(_covers(o, c) for o in own):
            continue
        k = _sig(c)
        if k in seen:
            continue
        seen.add(k)
        out.append(c)
    return out
