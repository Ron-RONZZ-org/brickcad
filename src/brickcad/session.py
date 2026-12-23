"""An editable model for agents: parts with stable ids, submodels, steps, undo, and the kernel's checks.

    s = Session.new("truck")
    a = s.add("3001", "red")                       # first part, at the origin
    b = s.attach("3001", "blue", onto=a)           # best seat on part a
    for seat in s.seats("3020", onto=b)[:5]: ...   # look before placing
    s.check(); s.save("truck.mpd")
"""
from __future__ import annotations

import collections
import contextlib
import copy
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .analysis import Analyzer
from .document import Document, Instance
from .ldraw import MAIN, Library, norm_name, role
from .place import Placer, Seat

ID_TAG = "0 !BRICKCAD ID "
APART_TAG = "0 !BRICKCAD APART "
SHIFT_TAG = "0 !BRICKCAD SHIFT "        # <driving ring's id> <the id of the gear it stands in | middle>
BELT_TAG = "0 !BRICKCAD BELT "          # <name> <pulley a> <pulley b> [crossed] [ra=<r>] [rb=<r>]                      # <old id> <colour> <step> <piece ids, comma separated> <part name>: an
#                                                       actuator that was one part, now in the model as its pieces
LOOSE_TAG = "0 !BRICKCAD LOOSE "                      # <id> <why>: a part or placed submodel meant to lie loose
STUCK_TAG = "0 !BRICKCAD STUCK "                      # <sticker id> <part id>: the part a sticker is stuck on
POSE_TAG = "0 !BRICKCAD POSE "                        # <name> <part id> x y z a b c d e f g h i: a named pose of a model
RESERVE_TAG = "0 !BRICKCAD RESERVE "                  # <name> <i0> <k0> <i1> <k1> [<level> <level>]: cells kept for a
#                                                       block brought in later - or kept clear between two levels
PLOT_TAG = "0 !BRICKCAD PLOT "                        # <i0> <k0> <i1> <k1>: the cells the model is built within
RESERVE_WHY_TAG = "0 !BRICKCAD RESERVE_WHY "          # <name> <words>: the rule an area kept stands for, in the
#                                                       plan's words (reserve(why=))
TOP_LEVEL = 999                                       # reserve(levels=[L]): kept from level L up - a height limit
STUDS_UNDER = 4.0                                     # LDU: the studs of a course standing at a band's lower level
#                                                       reach up into it - they are not in it


def _area_space(row):
    """(x0, x1, z0, z1, y_top, y_bottom) in LDU of an area kept (reserve): its cells, and the levels it is kept
    between where it names two (y down: the higher level's y is the smaller) - every height where it names none.
    The lower level is taken a stud's height up: the studs of a course whose top is that level stand in no band
    kept from it (a roof's top course under a height limit, a plate under a pavement kept bare)."""
    i0, k0, i1, k1 = row[:4]
    if len(row) >= 6:
        y0, y1 = -8.0 * float(max(row[4], row[5])), -8.0 * float(min(row[4], row[5])) - STUDS_UNDER
    else:
        y0, y1 = -np.inf, np.inf
    return 20.0 * i0, 20.0 * (i1 + 1), 20.0 * k0, 20.0 * (k1 + 1), y0, y1


def _area_reply(row, why=None) -> dict:
    """An area kept, as a reply names it: its cells, and the levels it is kept between (where it names two; a
    height limit from a level up: [L, 999]) - and the rule it stands for, in the plan's words (where it has them)."""
    out = dict(cells=[list(row[:2]), list(row[2:4])])
    if len(row) >= 6:
        out["levels"] = [int(row[4]), int(row[5])]
    if why:
        out["why"] = why
    return out


def _id_key(x: str):
    """Ids in the order they were given: p2 before p10."""
    return (len(x), x)


@dataclass
class Ref:
    id: str
    name: str            # part file ("3001.dat") or submodel name ("wheel.ldr"), normalised
    color: int
    m: np.ndarray
    step: int = 1
    note: str = ""
    pre: list[str] = field(default_factory=list)   # lines that came right before it in the file (meta, comments)
    raw: str = ""                                  # the original type-1 line, written back if unchanged
    orig: tuple | None = None                      # (name, color, matrix bytes) when loaded

    def __deepcopy__(self, memo):
        """As copy.deepcopy makes it (shared arrays stay shared), without its general machinery: an edit's undo
        snapshot copies every part reference of the model, and a 9,000-part model's took 0.2 s (round 31)."""
        new = object.__new__(type(self))
        memo[id(self)] = new
        d = new.__dict__
        for k, v in self.__dict__.items():
            t = type(v)
            if t in _ATOMS:
                d[k] = v
            elif t is np.ndarray and v.dtype != object:
                c = memo.get(id(v))
                if c is None:
                    c = memo[id(v)] = v.copy(order="K")
                d[k] = c
            elif t is tuple and all(type(x) in _ATOMS for x in v):
                d[k] = v
            elif t is list and all(type(x) in _ATOMS for x in v):
                d[k] = list(v)
            else:
                d[k] = copy.deepcopy(v, memo)
        return new


_ATOMS = frozenset((str, int, float, bool, bytes, type(None)))



def _as_given(name: str) -> str:
    """A model's name as it was given - "block_E", "E_floor1.ldr" - for the file: LDraw reads names in any case,
    and brickcad keeps them in lower case, but a seaside bookshop's designer found its files saved as block_e.ldr
    and e_floor1.ldr (round 34)."""
    n = str(name).strip().replace("\\", "/")
    return n if n.lower().endswith((".ldr", ".mpd")) else n + ".ldr"

@dataclass
class Model:
    name: str
    refs: list[Ref] = field(default_factory=list)
    header: list[str] = field(default_factory=list)   # original lines before the first part (None: generate)
    tail: list[str] = field(default_factory=list)
    display: str = ""                                  # name as written in the file
    step_lines: dict = field(default_factory=dict)     # step -> line that ended it ("0 STEP", "0 ROTSTEP ...")
    end_step: str = ""                                 # a step line after the last part
    loaded: bool = False


def _fmt(x: float) -> str:
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


_NUMS: dict = {}            # a matrix's bytes (with its dtype and shape if not 4 x 4 floats) -> its twelve numbers
_F8 = np.dtype(float)       # as a part line writes them


def _nums(m: np.ndarray) -> str:
    """The twelve numbers of a part line for this matrix - where it stands, then its turn row by row - cleaned of
    float noise (_clean) and written short (_fmt). Kept by the matrix's bytes: to_text writes every part of every
    model at each change, and nearly all stand where they stood (a 5,000-part street built step by step: 87 of
    its 225 seconds went on writing the same numbers again, round 31)."""
    m = np.asarray(m)
    k = m.tobytes() if m.dtype is _F8 and m.shape == (4, 4) else (m.dtype.str, m.shape, m.tobytes())
    s = _NUMS.get(k)
    if s is None:
        c = _clean(m)
        s = " ".join(_fmt(v) for v in (c[0, 3], c[1, 3], c[2, 3], c[0, 0], c[0, 1], c[0, 2], c[1, 0], c[1, 1],
                                       c[1, 2], c[2, 0], c[2, 1], c[2, 2]))
        if len(_NUMS) >= 200000:
            _NUMS.clear()
        _NUMS[k] = s
    return s


def _blocked_sections(an, scope, ia, ib, na, nb) -> str:
    """Why two coaxial parts collide, in words: a section of one that cannot enter the other's hole there
    (the round pin end of an axle pin in an axle hole, a collar in a pin hole)."""
    from .connect import _intervals, fit, world_connectors, LAT_TOL
    W = world_connectors([ia, ib], an.cdb, scope)
    names = {0: na, 1: nb}
    word = {"A": "axle", "S": "square peg", "R": "round pin", "L": "pin ridge"}
    hole = {"A": "axle hole", "S": "square hole", "R": "round hole", "L": "hole"}
    for i in range(len(W.conns)):
        ci = W.conns[i]
        if ci.kind != "cyl" or not ci.male:
            continue
        for j in range(len(W.conns)):
            cj = W.conns[j]
            if W.inst[i] == W.inst[j] or cj.kind != "cyl" or cj.male:
                continue
            if abs(W.A[i] @ W.A[j]) < 0.999:
                continue
            d = W.O[i] - W.O[j]
            if np.linalg.norm(d - W.A[j] * (d @ W.A[j])) > LAT_TOL:
                continue
            sign = float(np.sign(W.A[i] @ W.A[j]))
            for a, b, msh, mr in _intervals(ci, sign, float(d @ W.A[j])):
                for c_, e, fsh, fr in _intervals(cj, 1.0, 0.0):
                    if min(b, e) - max(a, c_) > 0.5 and fit(msh, mr, fsh, fr)[0] == "block":
                        ms, fs = msh.strip("_")[:1], fsh.strip("_")[:1]
                        what = "collar" if ms == "R" and mr >= 7.5 else word.get(ms, "section")
                        return (f"{names[int(W.inst[i])]}'s {what} is inside {names[int(W.inst[j])]}'s "
                                f"{hole.get(fs, 'hole')} (c{int(W.idx[j])}), which it cannot enter")
    return ""


_ARCHES: dict = {}


def _wheel_arch(scope, insts, ka: int, kb: int, name, who: str | None = None) -> str:
    """A wheel run into a mudguard's arch, in words: how high official sets put this mudguard over the wheel
    holder under it (data/wheel_arches.json, from the official models) and how high it is here. A street block's
    car had its 3788 one plate over its 4600s - the sets put it 3, 4 or 5 plates over - and the tyres 2 LDU into
    the arches read "collision" and nothing more (round 32)."""
    if "t" not in _ARCHES:
        try:
            _ARCHES["t"] = json.loads((Path(__file__).parent / "data" / "wheel_arches.json").read_text()).get("arches", {})
        except Exception:
            _ARCHES["t"] = {}
    T = _ARCHES["t"]
    stem = lambda k: str(insts[k].part).lower().removesuffix(".dat")

    def title(k):
        f = scope.file(insts[k].part)
        return (f.title if f else "") or ""
    g, w = (ka, kb) if stem(ka) in T else (kb, ka) if stem(kb) in T else (None, None)
    if g is None or not any(x in title(w) for x in ("Tyre", "Tire", "Wheel", "Rim")):
        return ""
    holders = T[stem(g)]
    Rg, pg = insts[g].m[:3, :3], insts[g].m[:3, 3]
    best = None
    for k, ins in enumerate(insts):
        if stem(k) not in holders:
            continue
        d = Rg.T @ (ins.m[:3, 3] - pg)
        if abs(d[0]) <= 30 and abs(d[2]) <= 30 and -8 <= d[1] <= 56:
            if best is None or abs(d[0]) + abs(d[2]) < best[0]:
                best = (abs(d[0]) + abs(d[2]), k, float(d[1]))
    use = lambda h: ", ".join(f"{v} LDU ({int(v) // 8} plates) in {n}" for v, n in list(holders[h]["below_top"].items())[:3])
    who = who or name(w)
    if best is None:
        return (f"{who} runs into the arch of {name(g)} ({stem(g)}): official sets put its top over the top of "
                f"the wheel holder under it by " + "; ".join(f"{h}: {use(h)}" for h in list(holders)[:2]))
    _, h, dy = best
    top = next(iter(holders[stem(h)]["below_top"]))
    gap = float(top) - dy
    if gap > 0 and abs(gap / 8 - round(gap / 8)) < 1e-6:
        # (the fix named: a station's designer found the spacer plate by trial, round 32)
        n_ = int(round(gap / 8))
        how = (f"raise it {gap:g} LDU: {'a plate' if n_ == 1 else f'{n_} plates'} under it as a spacer, between it "
               f"and the holder (or lower the holder as much; chassis() lays the running gear the sets' way)")
    else:
        how = f"raise it (or lower the holder) {gap:g} LDU, plates or bricks between"
    return (f"{who} runs into the arch of {name(g)} ({stem(g)}), whose top is {dy:g} LDU over the top of the "
            f"wheel holder {name(h)} ({stem(h)}): official sets put it {use(stem(h))} of their uses - {how}")


def _stud_without_hole(an, scope, ia, ib, na, nb, point) -> str:
    """Why a part collides with the one it stands on, in words: a stud of one runs into the other where the
    other has no hole for it - a part whose underside is not all holes (a boat base 2626 with its overhanging
    back row, a wedge's solid rim) put down on a plate a row off where it fits. The joints it does make are
    found and the collision alone read "overlap 0.9 LDU": a harbour's boat base was left out after two tries."""
    from .connect import world_connectors
    W = world_connectors([ia, ib], an.cdb, scope)
    names = {0: na, 1: nb}
    p = np.asarray(point, float)
    for i in range(len(W.conns)):
        ci = W.conns[i]
        if ci.kind != "cyl" or not ci.male or ci.slide or ci.total > 6 or not (5.5 <= max(r for _, r, _ in ci.secs) <= 6.5):
            continue                                        # (a stud: round, 6 in radius, 4 long)
        mid = W.O[i] + W.A[i] * (ci.s0 + ci.total / 2)
        d0 = p - W.O[i]
        t0 = float(d0 @ W.A[i])
        if np.linalg.norm(d0 - W.A[i] * t0) > 6.6 or not (ci.s0 - 1.5 <= t0 <= ci.s0 + ci.total + 1.5):
            continue                                        # (the contact is not in this stud)
        held = False
        for j in range(len(W.conns)):
            cj = W.conns[j]
            if W.inst[j] == W.inst[i] or cj.kind != "cyl" or cj.male or abs(W.A[i] @ W.A[j]) < 0.99:
                continue
            d = mid - W.O[j]
            if np.linalg.norm(d - W.A[j] * (d @ W.A[j])) <= 1.5 and max(r for _, r, _ in cj.secs) >= 5.5:
                held = True
                break
        if not held:
            a_, b_ = names[int(W.inst[i])], names[1 - int(W.inst[i])]
            at = [round(float(v), 1) + 0.0 for v in mid]
            return (f"{a_}'s stud at {at} runs into {b_} where {b_} has no hole for it: put {b_} where each stud "
                    f"under it goes into one of its holes (connectors() lists them), or tile that stud")
    return ""


# Seats joining only the onto parts first? Off: asked with one neighbour (as agents ask), most-joints-first is
# better (quick replay rank1 43.8% vs 32.4%); it only wins when onto lists every neighbour, and then only=True
# says so explicitly.
RANK_ONTO_FIRST = False


def _rotation_between(a, b) -> np.ndarray:
    """The smallest rotation taking unit vector a to unit vector b."""
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        p = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 0, 1.0])
        p = p - a * (a @ p)
        p /= np.linalg.norm(p)
        return 2 * np.outer(p, p) - np.eye(3)          # half turn about an axis across a
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _clean(m: np.ndarray) -> np.ndarray:
    """Computed poses carry float noise (59.999947): snap values that are a hair off a round value."""
    m = m.copy()
    R = m[:3, :3]
    for v in (0.0, 0.5, 1.0, -0.5, -1.0):
        R[np.abs(R - v) < 2e-5] = v
    t = m[:3, 3]
    q = np.round(t * 2) / 2
    close = np.abs(t - q) < 2e-3
    t[close] = q[close]
    m[:3, :3], m[:3, 3] = R, t
    return m


def _matrix(rot=None, at=None) -> np.ndarray:
    m = np.eye(4)
    if rot is not None:
        r = np.asarray(rot, float)
        m[:3, :3] = r.reshape(3, 3)
    if at is not None:
        m[:3, 3] = np.asarray(at, float)
    return m


class Session:
    def __init__(self, lib: Library | None = None, analyzer: Analyzer | None = None):
        self.lib = lib or Library()
        self.an = analyzer or Analyzer(self.lib)

        def spins_free(part, ci, _s=self):
            # the input of an actuator that is one part in the file: its cross-shaped hole turns inside the part
            from . import motion
            r = motion.actuator_roles(_s, part)
            return bool(r) and f"c{ci}" in r["input"]
        self.an.spins_free = spins_free
        self.models: dict[str, Model] = {}
        self.main = ""
        self.embedded: dict[str, list[str]] = {}     # unofficial part files carried by the document
        self._n = 0
        self._undo: list = []
        self._redo: list = []
        self._doc_cache = None
        self.path: Path | None = None          # where save() writes without an argument
        self.source: Path | None = None        # the file it was opened from
        self.rev = 0                           # bumped by every change
        self._hist: dict = {}                  # rev -> models as they were at that revision
        self._one = None                       # inside one_step(): whether its snapshot is taken

    # ------------------------------------------------------------ files
    @classmethod
    def new(cls, name: str = "model", **kw) -> "Session":
        s = cls(**kw)
        s.main = s._model_name(name)
        s.models[s.main] = Model(s.main, display=_as_given(name))
        return s

    @classmethod
    def open(cls, path, **kw) -> "Session":
        s = cls(**kw)
        path = Path(path)
        s.source = path
        s.dirs = [path.resolve().parent]
        if path.suffix.lower() == ".io":
            text = _read_io(path)
            s._load_text(text, path.stem + ".ldr")
        else:
            s._load_text(path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff"), path.name)
        s._ref = dict(label=f"{path.name} as it was opened", wait=True)
        try:
            s.an.room = s.count_parts()             # (Analyzer.room: the checks keep what a model this big needs)
        except Exception:
            pass
        return s

    # ------------------------------------------------------------ what was there already
    def refer_to(self, path=None) -> dict:
        """Name what check() and review() tell the model's faults apart from: the file at `path` (the set a model
        is being rebuilt from, the person's file before the changes), or - no path - the model as it stands now.
        A file opened is compared with itself as it was opened until this says otherwise."""
        if path:
            p = Path(path).expanduser()
            if not p.is_file():
                raise FileNotFoundError(f"no file {p}")
            self._ref = dict(label=p.name, path=p)
        else:
            self._ref = dict(label="the model as it stood", wait=False, models=copy.deepcopy(self.models))
        return dict(compared_with=self._ref["label"])

    def _faults(self, mname: str):
        """(instances, owners, pairs, loose) - what check() objects to in a model as it stands: pairs of parts that
        collide, sit a little off or have a stop pushed into a hole; parts in no piece with the rest."""
        insts, owners, rep = self._report(mname, True)
        pairs = [(c.a, c.b) for c in rep.collisions if c.kind in ("collision", "misaligned")]
        pairs += [(j.a, j.b) for j in rep.joints if j.exact and j.clash_depth > 0.5]
        loose = sorted({k for p in rep.pieces[1:] for k in p} | set(rep.isolated))
        return insts, owners, pairs, loose

    def _faults_record(self, mname: str) -> dict:
        """The faults of a model in a form that can be found again in another state of it or in a file made from
        it: a pair by its two parts and how they stand to each other (wherever the two now are); a loose part
        by what it is and where it is."""
        insts, _, pairs, loose = self._faults(mname)
        rel = collections.defaultdict(list)
        for a, b in pairs:
            ia, ib = insts[a], insts[b]
            rel[(ia.part, ib.part)].append(np.linalg.inv(ia.m) @ ib.m)
            rel[(ib.part, ia.part)].append(np.linalg.inv(ib.m) @ ia.m)
        at = collections.defaultdict(list)
        for k in loose:
            at[insts[k].part].append(np.array(insts[k].m[:3, 3], float))
        return dict(pairs=dict(rel), loose={p: np.array(v) for p, v in at.items()})

    def _reference(self):
        """The record the model's faults are told apart from (worked out when first asked for), or None."""
        ref = getattr(self, "_ref", None)
        if not ref:
            return None
        if "pairs" in ref:
            return ref
        try:
            if ref.get("path") is not None:
                keep = getattr(self.an, "spins_free", None)      # (a session made on this analyser takes it over)
                try:
                    o = Session.open(ref["path"], lib=self.lib, analyzer=self.an)
                    rec = o._faults_record(o.main)
                finally:
                    self.an.spins_free = keep
            elif ref.get("models") is None:                      # nothing has changed since it was opened
                ref["wait"] = False
                rec = self._faults_record(self.main)
                rec["state"] = self._state()
            else:
                c = copy.copy(self)
                c.models, c._doc_cache, c._kept_for = ref["models"], None, None
                c._docs_by_text, c._kept_lru = [], []
                c._undo, c._redo, c._hist = [], [], {}
                rec = c._faults_record(c.main)
                rec["state"] = c._state()
        except Exception:
            self._ref = None
            return None
        ref.pop("models", None)
        ref.update(rec)
        return ref

    def _there_already(self, mname: str):
        """(label, pairs, loose): of the model's faults as it stands, those the reference had too - pairs as
        (owner a, owner b) both ways round, loose parts as owners. None when there is nothing to compare with."""
        ref = self._reference()
        if ref is None:
            return None
        insts, owners, pairs, loose = self._faults(mname)
        if mname == self.main and ref.get("state") is not None and ref["state"] == self._state():
            # the model as it stood when the record was taken (a file just opened): every fault of it is in the
            # record, each found again by itself - a scene of 375,000 parts spent 21 s finding them so. (Unless a
            # part of a pair has no inverse: then as below, which says so.)
            ks_ = sorted({k for ab in pairs for k in ab})
            if not ks_ or np.all(np.abs(np.linalg.det(np.stack([insts[k].m for k in ks_]).astype(float))) > 1e-12):
                old = {(owners[a], owners[b]) for a, b in pairs} | {(owners[b], owners[a]) for a, b in pairs}
                return ref["label"], old, {owners[k] for k in loose}
        old = set()
        for a, b in pairs:
            cand = ref["pairs"].get((insts[a].part, insts[b].part))
            if not cand:
                continue
            R = np.linalg.inv(insts[a].m) @ insts[b].m
            if any(np.abs(R[:3, :3] - C[:3, :3]).max() < 2e-3 and np.abs(R[:3, 3] - C[:3, 3]).max() < 0.06 for C in cand):
                old.add((owners[a], owners[b]))
                old.add((owners[b], owners[a]))
        was = set()
        if mname == self.main:                                   # (places are those of the model shown)
            for k in loose:
                P = ref["loose"].get(insts[k].part)
                if P is not None and len(P) and np.abs(P - insts[k].m[:3, 3]).max(axis=1).min() < 0.06:
                    was.add(owners[k])
        return ref["label"], old, was

    @classmethod
    def from_text(cls, text: str, name: str = "model.ldr", dirs=None, **kw) -> "Session":
        s = cls(**kw)
        s.dirs = dirs
        s._load_text(text, name)
        return s

    def _load_text(self, text: str, fname: str):
        """Read a document keeping every line we do not interpret, so saving loses nothing."""
        self.models.clear()
        self.embedded.clear()
        self.data_blocks = []
        self.single_file = not any(l.strip().startswith("0 FILE ") for l in text.splitlines())
        doc = Document.from_text(self.lib, text, fname, dirs=getattr(self, "dirs", None))
        self._doc_cache = doc
        self.main = doc.main
        lines = text.splitlines()
        # raw blocks: (kind, name as written, first line index, last line index exclusive, has NOFILE)
        blocks, cur = [], None
        for i, raw in enumerate(lines):
            st = raw.strip()
            if st.startswith("0 FILE ") or st.startswith("0 !DATA "):
                if cur:
                    cur[3] = i
                    blocks.append(cur)
                kind = "DATA" if st.startswith("0 !DATA ") else "FILE"
                cur = [kind, st.split(None, 2)[2].strip(), i + 1, None, False]
            elif st == "0 NOFILE":
                if cur:
                    cur[3], cur[4] = i, True
                    blocks.append(cur)
                    cur = None
            elif cur is None and i == 0 and self.single_file:
                cur = ["FILE", fname, 0, None, False]
            elif cur is None and not blocks and not self.single_file and st.startswith("1 ") and \
                    doc.main == "main.ldr":
                # a packed MPD: the main model (after a colour table) has no 0 FILE line
                cur = ["FILE", "main.ldr", 0, None, False]
        if cur:
            cur[3] = len(lines)
            blocks.append(cur)
        self.data_blocks = []
        ids = _ids_by_line(text)
        seen = set()
        for kind, disp, a, b, nofile in blocks:
            body = lines[a:b]
            if kind == "DATA":
                self.data_blocks.append((disp, body, nofile))
                continue
            name = norm_name(disp)
            if name in seen:
                continue
            seen.add(name)
            if doc.scope.is_part(name) and name != doc.main:
                self.embedded[name] = body
                self.embedded_nofile = getattr(self, "embedded_nofile", {})
                self.embedded_nofile[name] = nofile
                self.embedded_names = getattr(self, "embedded_names", {})
                self.embedded_names[name] = disp
                continue
            f = doc.scope.files.get(name)
            if name in doc.scope.external:
                continue
            refs_by_line = {r.line: r for r in (f.refs if f else [])}
            mdl = Model(name, display=disp, loaded=True)
            buf, header_done, step = [], False, 1
            for k, raw in enumerate(body):
                ln = a + k + 1                      # 1-based line number in the file
                st = raw.strip()
                if st.startswith(ID_TAG):
                    continue
                if st == "0 STEP" or st.startswith("0 STEP ") or st.startswith("0 ROTSTEP"):
                    if not header_done and not mdl.header:
                        mdl.header, buf = buf, []       # lines before the first step line are the header
                    mdl.step_lines[step] = raw          # a step before any part is an empty step
                    step += 1
                    continue
                r = refs_by_line.get(ln)
                if r is None:
                    buf.append(raw)
                    continue
                if not header_done:
                    if not mdl.header:
                        mdl.header, buf = buf, []
                    header_done = True
                rid = ids.get((name, ln))
                if rid is None:
                    self._n += 1
                    rid = f"p{self._n}"
                elif rid[1:].isdigit():
                    self._n = max(self._n, int(rid[1:]))
                ref = Ref(rid, r.name, r.color, r.m.copy(), step, pre=buf, raw=raw,
                          orig=(r.name, r.color, r.m.tobytes()))
                mdl.refs.append(ref)
                buf = []
            if not header_done:
                # (a model with no parts: brickcad's own lines at its end - the areas a site keeps for its blocks
                # before anything is laid (reserve), its plot - are its tail, read as they are after parts)
                j_ = len(buf)
                while j_ > 0 and buf[j_ - 1].strip().startswith("0 !BRICKCAD "):
                    j_ -= 1
                mdl.header, buf = buf[:j_], buf[j_:]
            # a step line after the last part
            if step in mdl.step_lines or (mdl.refs and step > mdl.refs[-1].step):
                mdl.end_step = mdl.step_lines.pop(mdl.refs[-1].step, "") if mdl.refs else ""
            mdl.tail = buf
            # design-document properties (cover title/logo/age/set number) may stand anywhere a comment line can:
            # read them out of the header, before parts, or the tail; to_text writes them back in one place
            from . import properties as _properties
            props_ = {}
            hdr_props, mdl.header = _properties.parse_lines(mdl.header)
            props_ = _properties.merge_props(props_, hdr_props)
            for ref_ in mdl.refs:
                if ref_.pre:
                    pre_props, ref_.pre = _properties.parse_lines(ref_.pre)
                    props_ = _properties.merge_props(props_, pre_props)
            tail_props, mdl.tail = _properties.parse_lines(mdl.tail)
            props_ = _properties.merge_props(props_, tail_props)
            mdl.properties = props_
            mdl.nofile = nofile
            self.models[name] = mdl
        # the stickers of a file read: the part each is on, so that they go with their parts - looked for the
        # first time the model is looked at or changed (_carriers_now), not here: opening a file stays quick
        for name in self.models:
            self.models[name].carriers_todo = True

    def save(self, path=None) -> str:
        """Write the document. Without a path it writes where it was last saved (never over the file
        it was opened from unless that path is given explicitly)."""
        if path is None:
            if self.path is None:
                raise ValueError("save needs a path (the opened file is not overwritten implicitly)")
            path = self.path
        path = Path(path)
        path.write_text(self.to_text(), encoding="utf-8")
        self.path = path
        return str(path)

    @staticmethod
    def _poses(mdl) -> dict:
        """The model's named poses {name: {part id: 4x4}}, read out of its saved lines the first time."""
        if not hasattr(mdl, "poses"):
            from . import strings as _strings
            mdl.poses = {}
            mdl.apart = {}
            mdl.strings = {}
            mdl.belts = {}
            mdl.shifts = {}
            mdl.rooms = {}
            mdl.floor = None
            mdl.loose_ok = {}
            mdl.stuck = {}
            mdl.properties = dict(getattr(mdl, "properties", None) or {})
            mdl.reserved = {}
            mdl.reserved_why = {}
            mdl.plot = None
            keep = []
            from . import room as _room
            for ln in mdl.tail:
                if ln.strip().startswith(RESERVE_TAG):
                    w = ln.strip()[len(RESERVE_TAG):].split()
                    try:
                        mdl.reserved[w[0]] = [int(v) for v in w[1:7 if len(w) >= 7 else 5]]
                        if len(mdl.reserved[w[0]]) != 4 and len(mdl.reserved[w[0]]) != 6:
                            raise ValueError
                    except (ValueError, IndexError):
                        mdl.reserved.pop(w[0], None) if w else None
                        keep.append(ln)
                elif ln.strip().startswith(RESERVE_WHY_TAG):
                    w = ln.strip()[len(RESERVE_WHY_TAG):].split(None, 1)
                    if len(w) == 2:
                        mdl.reserved_why[w[0]] = w[1]
                    else:
                        keep.append(ln)
                elif ln.strip().startswith(PLOT_TAG):
                    w = ln.strip()[len(PLOT_TAG):].split()
                    try:
                        mdl.plot = [int(w[0]), int(w[1]), int(w[2]), int(w[3])]
                    except (ValueError, IndexError):
                        keep.append(ln)
                elif ln.strip().startswith(LOOSE_TAG):
                    w = ln.strip()[len(LOOSE_TAG):].split(None, 1)
                    if w:
                        mdl.loose_ok[w[0]] = w[1] if len(w) > 1 else ""
                    else:
                        keep.append(ln)
                elif ln.strip().startswith(_room.ROOM_TAG):
                    # the travel a motion had when its room was noted (room(keep=True))
                    try:
                        k_, rec_ = _room.parse(ln)
                        mdl.rooms[k_] = rec_
                    except ValueError:
                        keep.append(ln)
                elif ln.strip().startswith(_room.FLOOR_TAG):
                    try:
                        nm_, f_ = _room.parse_floor(ln)
                        mdl.floor = dict(mdl.floor or {}, **{nm_: f_})
                    except ValueError:
                        keep.append(ln)
                elif ln.strip().startswith(SHIFT_TAG):
                    w = ln.strip()[len(SHIFT_TAG):].split()
                    if len(w) == 2:
                        mdl.shifts[w[0]] = w[1]
                    else:
                        keep.append(ln)
                elif ln.strip().startswith(BELT_TAG):
                    w = ln.strip()[len(BELT_TAG):].split()
                    if len(w) >= 3:
                        o_ = dict(x.split("=", 1) for x in w[3:] if "=" in x)
                        mdl.belts[w[0]] = dict(a=w[1], b=w[2], crossed="crossed" in w[3:],
                                               ra=float(o_["ra"]) if "ra" in o_ else None,
                                               rb=float(o_["rb"]) if "rb" in o_ else None)
                    else:
                        keep.append(ln)
                elif ln.strip().startswith(_strings.STRING_TAG):
                    try:
                        nm_, st_ = _strings.parse(ln)
                        mdl.strings[nm_] = st_
                    except ValueError:
                        keep.append(ln)
                elif ln.strip().startswith(APART_TAG):
                    w = ln.strip()[len(APART_TAG):].split(None, 4)
                    try:
                        mdl.apart[w[0]] = dict(color=int(w[1]), step=int(w[2]), pieces=w[3].split(","), name=w[4])
                    except (ValueError, IndexError):
                        keep.append(ln)
                elif ln.strip().startswith(STUCK_TAG):
                    w = ln.strip()[len(STUCK_TAG):].split()
                    if len(w) == 2:
                        mdl.stuck[w[0]] = w[1]
                    else:
                        keep.append(ln)
                elif ln.strip().startswith(POSE_TAG):
                    w = ln.strip()[len(POSE_TAG):].split()
                    try:
                        v = [float(x) for x in w[2:14]]
                        M = np.eye(4)
                        M[:3, 3] = v[:3]
                        M[:3, :3] = np.array(v[3:12]).reshape(3, 3)
                        mdl.poses.setdefault(w[0], {})[w[1]] = M
                    except (ValueError, IndexError):
                        keep.append(ln)
                else:
                    keep.append(ln)
            from . import properties as _properties
            tail_props, keep = _properties.parse_lines(keep)
            if tail_props:
                mdl.properties = _properties.merge_props(mdl.properties, tail_props)
            mdl.tail = keep
        return mdl.poses

    def properties(self, model: str | None = None) -> dict:
        """The design-document properties of the model (title, logo, intended age, set number, photo,
        background, photo role, photo filter, pieces, theme, box size, and the repeatable custom text/graphics):
        values from the `0 !BRICKCAD
        TITLE|LOGO|AGE|SETNUM|PHOTO|BACKGROUND|PHOTOROLE|PHOTOFILTER|PIECES|THEME|BOXSIZE|CUSTOM_TEXT|CUSTOM_GRAPHIC`
        comment lines, empty fields left out."""
        mdl = self.model(model)
        self._poses(mdl)
        return {k: v for k, v in getattr(mdl, "properties", {}).items() if v}

    _UNSET = object()

    def set_properties(self, title=_UNSET, logo=_UNSET, intended_age=_UNSET, set_number=_UNSET,
                       photo=_UNSET, background=_UNSET, photo_role=_UNSET, photo_filter=_UNSET,
                       pieces=_UNSET, theme=_UNSET, box_size=_UNSET, custom_text=_UNSET,
                       custom_graphic=_UNSET, model: str | None = None) -> dict:
        """Set design-document properties (one undo step): `title`, `logo`, `intended_age`, `set_number`,
        `photo`, `background`, `photo_role` (background|scene), `photo_filter`, `pieces`, `theme`,
        `box_size` (WxHxD mm or a 3-tuple), `custom_text`, `custom_graphic` (lists of overlay dicts; `[]`
        clears, the list replaces the stored one). Strings are trimmed; `""` clears a property, omitted
        fields are left as they are."""
        from . import properties as _properties
        mdl = self.model(model)
        self._poses(mdl)
        given = {}
        for field, value in (("title", title), ("logo", logo), ("intended_age", intended_age),
                             ("set_number", set_number), ("photo", photo), ("background", background),
                             ("photo_role", photo_role), ("photo_filter", photo_filter),
                             ("pieces", pieces), ("theme", theme), ("box_size", box_size)):
            if value is not self._UNSET:
                given[field] = _properties.clean(value, field)
        for field, value in (("custom_text", custom_text), ("custom_graphic", custom_graphic)):
            if value is not self._UNSET:
                items = _properties.clean_custom_list(field, value)
                given[field] = items or None
        now = getattr(mdl, "properties", None)
        if now is None:
            now = mdl.properties = {}
        changes = {k: v for k, v in given.items() if now.get(k) != v}
        if changes:
            self._snapshot()
            for field, value in changes.items():
                if value:
                    now[field] = value
                else:
                    now.pop(field, None)
        return dict(properties={k: v for k, v in now.items() if v}, changed=sorted(changes), rev=self.rev)

    def keep_pose(self, name: str, model: str | None = None) -> dict:
        """Remember how the model stands now under a name (kept in the file when it is saved)."""
        mdl = self.model(model)
        name = "_".join(str(name).split())
        if not name:
            raise ValueError("a pose needs a name")
        poses = self._poses(mdl)
        new = name not in poses
        self._snapshot()
        poses[name] = {r.id: r.m.copy() for r in mdl.refs}
        return dict(pose=name, parts=len(mdl.refs), kept="new" if new else "replaced", poses=sorted(poses))

    @staticmethod
    def _posed_ids(poses: dict):
        """The parts the kept poses move: those that stand otherwise in one pose than in another (or are in one
        and not in another). None with fewer than two poses (then every part is the pose's)."""
        if len(poses) < 2:
            return None
        ps = list(poses.values())
        out = set()
        for i in set().union(*[set(p) for p in ps]):
            Ms = [p[i] for p in ps if i in p]
            if len(Ms) < len(ps) or any(not np.allclose(Ms[0], M, atol=1e-6) for M in Ms[1:]):
                out.add(i)
        return out

    def show_pose(self, name: str | None = None, model: str | None = None) -> dict:
        """Put the model into a named pose (one undo) - or list the poses it has. With two poses or more, only
        the parts they move are put back: a part that stands alike in every pose, changed by hand since (a
        leaf turned, a flower moved), stays as it is now (a farm's designer had to keep both poses again
        after turning one leaf: each would have turned it back)."""
        mdl = self.model(model)
        poses = self._poses(mdl)
        posed = self._posed_ids(poses)
        now = {r.id: r.m for r in mdl.refs}
        moved = lambda p: sum(1 for k, M in p.items() if k in now and (posed is None or k in posed)
                              and not np.allclose(M, now[k], atol=1e-6))
        if not name:
            return dict(poses=[dict(name=n, parts_that_stand_elsewhere_now=moved(p)) for n, p in poses.items()])
        name = "_".join(str(name).split())
        if name not in poses:
            raise KeyError(f"no pose {name!r}: it has {sorted(poses) or 'none'} (keep_pose(name) makes one)")
        p = poses[name]
        n = moved(p)
        kept_now = [k for k, M in p.items() if posed is not None and k not in posed and k in now
                    and not np.allclose(M, now[k], atol=1e-6)]
        self._snapshot()
        mdl = self.model(model)
        swapped = self._apply_pose(mdl, p, only=posed)
        n += len(swapped)
        now = {r.id: r.m for r in mdl.refs}
        gone = sorted(set(p) - set(now))
        added = sorted(set(now) - set(p))
        return dict(pose=name, moved=n, rev=self.rev,
                    **({"actuators": swapped} if swapped else {}),
                    **({"parts_added_since": added[:20]} if added else {}),
                    **({"parts_no_longer_there": gone[:20]} if gone else {}),
                    **({"left_as_they_are_now": dict(
                        parts=sorted(kept_now)[:20], n=len(kept_now),
                        what="they stand alike in every pose kept and elsewhere now - changed since by hand: "
                             "they stay (keep_pose again to make where they stood part of a pose)")}
                       if kept_now else {}))

    def _apply_pose(self, mdl, p: dict, only=None) -> dict:
        """Put a model's parts where a kept pose has them (no undo step of its own) - only those in `only`
        when it is given (the parts the poses move). Returns what became of one-part actuators."""
        # an actuator that was one part when this pose was kept and is drawn out now (drive(apply=True) put its
        # body, input and piston into the model in its place) comes back as the one part, under its own id -
        # and the other way round for a pose kept with it drawn out. (The pieces used to stay where they
        # were while everything round them went back: collisions, a loose piston, and a file saved so.)
        swapped = {}
        by_id = {r.id: r for r in mdl.refs}
        for old, rec in list(getattr(mdl, "apart", {}).items()):
            pcs = rec["pieces"]
            if old in p and old not in by_id and all(x in by_id for x in pcs):
                for x in pcs:
                    mdl.refs.remove(by_id[x])
                mdl.refs.append(Ref(old, rec["name"], rec["color"], p[old].copy(), rec["step"]))
                swapped[old] = "one part again, as in this pose (its pieces " + ", ".join(pcs) + " are gone)"
            elif old in by_id and old not in p and all(x in p for x in pcs):
                from .motion import _assembly
                tops = (_assembly(self.lib, rec["name"]) or {}).get("tops") or []
                if len(tops) != len(pcs):
                    continue
                mdl.refs.remove(by_id[old])
                for (n_, c_, _, _), x in zip(tops, pcs):
                    mdl.refs.append(Ref(x, n_, rec["color"] if c_ == 16 else self._color(c_), p[x].copy(), rec["step"]))
                swapped[old] = "drawn out as in this pose: it is in the model as " + ", ".join(pcs)
        for r in mdl.refs:
            if r.id in p and (only is None or r.id in only or r.id in swapped):
                r.m = p[r.id].copy()
        self._doc_cache = None
        return swapped

    def to_text(self) -> str:
        self._sync_stickers()
        out = []
        order = [self.main] + [n for n in self.models if n != self.main]
        plain = getattr(self, "single_file", False) and len(self.models) == 1 and not self.embedded \
            and not getattr(self, "data_blocks", [])
        for name in order:
            mdl = self.models[name]
            if not plain:
                out.append(f"0 FILE {mdl.display or name}")
            if mdl.loaded:
                out += mdl.header
            else:
                out += [f"0 {Path(mdl.display or name).stem}", f"0 Name: {mdl.display or name}", "0 Author: brickcad",
                        "0 !LDRAW_ORG Unofficial_Model"]
            refs = sorted(mdl.refs, key=lambda r: r.step)
            if refs:
                for st in range(1, refs[0].step):              # empty steps before the first part
                    out.append(mdl.step_lines.get(st, "0 STEP"))
            for k, r in enumerate(refs):
                if k and r.step != refs[k - 1].step:
                    for st in range(refs[k - 1].step, r.step):   # one line per step, empty ones included
                        out.append(mdl.step_lines.get(st, "0 STEP"))
                out += r.pre
                out.append(ID_TAG + r.id + (f" {r.note}" if r.note else ""))
                if r.raw and r.orig == (r.name, r.color, r.m.tobytes()):
                    out.append(r.raw)
                else:
                    nm = r.raw.split(None, 14)[14].strip() if r.raw and r.orig and r.orig[0] == r.name else r.name
                    if nm == r.name and r.name in self.models and self.models[r.name].display:
                        nm = self.models[r.name].display       # (a submodel by the name it was given)
                    # (a direct colour - "#RRGGBB" - as LDraw writes it: 0x2RRGGBB, which other programs read)
                    col_ = f"0x{r.color:07X}" if isinstance(r.color, int) and r.color >= 0x2000000 else r.color
                    out.append(f"1 {col_} {_nums(r.m)} {nm}")
            if mdl.loaded:
                if mdl.end_step:
                    out.append(mdl.end_step)
            elif refs:
                out.append("0 STEP")
            self._poses(mdl)
            for nm_, st_ in getattr(mdl, "strings", {}).items():
                # strings (add_string): no part of the file, a comment line to any other program
                from . import strings as _strings
                out.append(_strings.line_of(nm_, st_))
            for rg_, to_ in getattr(mdl, "shifts", {}).items():
                # where a driving ring stands (shift): a comment line to any other program
                out.append(SHIFT_TAG + f"{rg_} {to_}")
            for nm_, bt_ in getattr(mdl, "belts", {}).items():
                out.append(BELT_TAG + f"{nm_} {bt_['a']} {bt_['b']}" + (" crossed" if bt_.get("crossed") else "") +
                           (f" ra={bt_['ra']:g}" if bt_.get("ra") else "") + (f" rb={bt_['rb']:g}" if bt_.get("rb") else ""))
            if getattr(mdl, "rooms", None) or getattr(mdl, "floor", None):
                # the travel each motion had when its room was noted, and the line of the model's top then
                # (room(keep=True)): comment lines to any other program
                from . import room as _room
                out += [_room.line_of(rec_) for rec_ in mdl.rooms.values()]
                out += _room.floor_lines(mdl.floor)
            for nm_, row_ in getattr(mdl, "reserved", {}).items():
                # cells kept for a block brought in later, or kept clear between two levels (reserve): a comment
                # line to any other program
                out.append(RESERVE_TAG + nm_ + "".join(f" {int(v_)}" for v_ in row_))
                why_ = (getattr(mdl, "reserved_why", None) or {}).get(nm_)
                if why_:
                    out.append(RESERVE_WHY_TAG + nm_ + " " + " ".join(str(why_).split()))
            if getattr(mdl, "plot", None):
                # the cells the model is built within (reserve(mine=True)): a comment line to any other program
                out.append(PLOT_TAG + " ".join(str(int(v)) for v in mdl.plot))
            for id_, why_ in getattr(mdl, "loose_ok", {}).items():
                # parts meant to lie loose (loose_on_purpose): a comment line to any other program
                out.append((LOOSE_TAG + f"{id_} {' '.join(str(why_).split())}").rstrip())
            ids_ = None
            found_ = getattr(mdl, "stuck_found", ())
            for sid_, cid_ in getattr(mdl, "stuck", {}).items():
                # the part each sticker is stuck on: a comment line to any other program (not those found at
                # reading the file: found again at the next)
                ids_ = ids_ or {r_.id for r_ in mdl.refs}
                if sid_ in ids_ and cid_ in ids_ and sid_ not in found_:
                    out.append(STUCK_TAG + f"{sid_} {cid_}")
            for old_, rec_ in getattr(mdl, "apart", {}).items():
                # (kept only while a pose still names the one part or its pieces: that is what it is for)
                if any(old_ in pp_ or any(x in pp_ for x in rec_["pieces"]) for pp_ in mdl.poses.values()):
                    out.append(APART_TAG + f"{old_} {rec_['color']} {rec_['step']} {','.join(rec_['pieces'])} {rec_['name']}")
            for pname, pose_ in self._poses(mdl).items():
                # named poses (keep_pose): where each part stands in that pose, by id - plain comment lines to
                # any other program
                for rid, M_ in pose_.items():
                    out.append(POSE_TAG + f"{pname} {rid} " + _nums(M_))
            from . import properties as _properties
            out += _properties.to_lines(getattr(mdl, "properties", {}))
            out += mdl.tail
            if not plain and getattr(mdl, "nofile", True):
                out.append("0 NOFILE")
        names = getattr(self, "embedded_names", {})
        nof = getattr(self, "embedded_nofile", {})
        from . import stickers as _stk
        used_ = None
        dropped_ = set()
        for name, lines in self.embedded.items():
            if name.startswith(_stk.PREFIX):
                # a sticker brickcad drew that nothing places now (taken off, or undone): not written. (Placed
                # by a model, or by a part file the model carries: a stickered tile from elsewhere, one file)
                if used_ is None:
                    used_ = {norm_name(n_) for n_ in {r_.name for m_ in self.models.values() for r_ in m_.refs}}
                    for lines_ in self.embedded.values():
                        for l_ in lines_:
                            w_ = l_.split(None, 14)
                            if len(w_) == 15 and w_[0] == "1":
                                used_.add(norm_name(w_[14].strip()))
                if name not in used_:
                    dropped_.add(name[:-4] + ".png")
                    continue
            out.append(f"0 FILE {names.get(name, name)}")
            out += lines
            if nof.get(name, True):
                out.append("0 NOFILE")
        for disp, body, nofile in getattr(self, "data_blocks", []):
            if norm_name(disp) in dropped_:
                continue
            out.append(f"0 !DATA {disp}")
            out += body
            if nofile:
                out.append("0 NOFILE")
        return "\n".join(out) + "\n"

    # ------------------------------------------------------------ helpers
    def _model_name(self, name: str) -> str:
        n = norm_name(name)
        if n in self.models:
            return n
        return n if n.endswith((".ldr", ".mpd")) else n + ".ldr"

    def _part_name(self, part: str) -> str:
        n = norm_name(part)
        if n in self.models or n + ".ldr" in self.models:
            return n if n in self.models else n + ".ldr"
        if n in self.embedded:
            return n
        if not self.lib.has(n):
            if not n.endswith(".dat"):
                n += ".dat"
            if not (self.lib.has(n) or n in self.embedded):
                raise KeyError(f"unknown part {part!r}; try parts_search")
        # a number LDraw has since given up ("~Moved to 32123a"): the part under its present number, so the
        # model, its parts list and the shop all call it the same. (A file named outright - "4265c.dat", as a
        # model that already has it does - is taken as it stands: re-adding a part must not rename it.)
        asked = n
        for _ in range(4 if not norm_name(part).endswith(".dat") else 0):
            f = self.lib.file(n) if n not in self.embedded else None
            if f is None or not f.alias_of or not self.lib.has(f.alias_of):
                break
            n = f.alias_of
        if n != asked:
            if not hasattr(self, "renumbered"):
                self.renumbered = {}
            self.renumbered[norm_name(part).removesuffix(".dat")] = n.removesuffix(".dat")
        return n

    def _color(self, c) -> int:
        if c is None:
            return MAIN
        return self.lib.colours.find(c)

    @contextlib.contextmanager
    def one_step(self):
        """Several edits as one change: one revision, taken back whole by one undo (a person's "move these
        three parts" in the studio). Inside another one_step it adds to that one."""
        if getattr(self, "_one", None) is not None:
            yield
            return
        self._one = False
        try:
            yield
        finally:
            self._one = None

    def _snapshot(self):
        # (every edit begins with the stickers where their parts have taken them: a sticker moved by itself after
        # its part was moved goes on from where the part took it)
        self._carriers_now()
        self._sync_stickers()
        one = getattr(self, "_one", None)
        if one:
            # (a later edit of one step: the step's snapshot holds the state before all of them)
            self._doc_cache = None
            return
        if one is False:
            self._one = True
        # one copy, kept twice: as the revision it was (read only) and as the state undo goes back to (undo()
        # takes a copy of it, so the revision kept stays as it was)
        snap = self._hist[self.rev] = copy.deepcopy(self.models)
        ref = getattr(self, "_ref", None)
        if ref and ref.get("wait"):
            # (the model as it was opened, before its first change: what its faults are told apart from)
            ref["wait"] = False
            ref["models"] = self._hist[self.rev]
        if len(self._hist) > 60:
            self._hist.pop(next(iter(self._hist)))
        self.rev += 1
        self._undo.append((snap, self._n))
        self._redo.clear()
        self._doc_cache = None
        if len(self._undo) > 200:
            self._undo.pop(0)

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append((copy.deepcopy(self.models), self._n))
        models, self._n = self._undo.pop()
        self.models = copy.deepcopy(models)          # (the snapshot is also the revision kept: left as it was)
        self._doc_cache = None
        self.rev += 1
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append((copy.deepcopy(self.models), self._n))
        self.models, self._n = self._redo.pop()
        self._doc_cache = None
        self.rev += 1
        return True

    def _carriers_now(self):
        """The parts the stickers of a file read are on, found once (_find_carriers) - before the model is first
        changed or looked at, so that they go with their parts from the first edit."""
        if getattr(self, "_finding_carriers", False):
            return
        todo = [n for n, m in self.models.items() if m.__dict__.get("carriers_todo")]
        if not todo:
            return
        self._finding_carriers = True
        try:
            for n in todo:
                self.models[n].carriers_todo = False
                try:
                    self._find_carriers(n)
                except Exception:
                    pass
        finally:
            self._finding_carriers = False

    def _sync_stickers(self):
        """Stickers go with the parts they are stuck on: a part moved or turned since the last look takes its
        stickers along, as they were stuck to it (a sticker moved by itself stays where it was put, stuck there
        now); a sticker is built in its part's step or later. Every edit, however made, is followed so - a tool,
        the person's hand in the studio, a motion applied, undo. A sticker put somewhere else by itself - moved
        onto another part, copied without its part, added as a part - is stuck to what lies right behind it
        there, or to nothing."""
        if getattr(self, "_syncing", False):
            return
        again = {}                      # model: the stickers to look behind again (_find_carriers)
        for mname, mdl in self.models.items():
            if not hasattr(mdl, "poses"):
                if any(STUCK_TAG in l_ for l_ in mdl.tail):
                    self._poses(mdl)
            st = mdl.__dict__.get("stuck") or {}
            last = mdl.__dict__.setdefault("stuck_last", {}) if st else {}
            found = mdl.__dict__.get("stuck_found", ())      # (a set's file: its steps as the file has them)
            refs = {r.id: r for r in mdl.refs} if st else {}
            for sid in list(st):
                s_, c_ = refs.get(sid), refs.get(st[sid])
                if s_ is None or c_ is None:
                    st.pop(sid, None)
                    last.pop(sid, None)
                    continue
                cb = np.asarray(c_.m, float).tobytes()
                sb = np.asarray(s_.m, float).tobytes()
                prev = last.get(sid)
                if prev is not None and prev[0] != cb and prev[1] == sb:
                    c0 = np.frombuffer(prev[0]).reshape(4, 4)
                    s_.m = np.asarray(c_.m, float) @ np.linalg.solve(c0, np.asarray(s_.m, float))
                    sb = s_.m.tobytes()
                    self._doc_cache = None
                elif prev is not None and prev[1] != sb:
                    # the sticker was moved - by itself, or not as its part was: stuck to what is behind it now
                    c0, s0 = np.frombuffer(prev[0]).reshape(4, 4), np.frombuffer(prev[1]).reshape(4, 4)
                    if not np.allclose(np.linalg.solve(c0, s0), np.linalg.solve(np.asarray(c_.m, float),
                                                                                np.asarray(s_.m, float)), atol=1e-4):
                        again.setdefault(mname, []).append(sid)
                if s_.step < c_.step and sid not in found:
                    s_.step = c_.step
                    self._doc_cache = None
                last[sid] = (cb, sb)
            if mdl.__dict__.get("carriers_todo") or getattr(self, "_finding_carriers", False):
                continue                # (a file's stickers: found once, as the file has them - _carriers_now)
            none = mdl.__dict__.get("stuck_none", {})
            kept_ = self.__dict__.setdefault("_sticker_kept", {})       # (_is_sticker's answers, read here: this
            for r in mdl.refs:                                           # runs at every look, over every part)
                # a sticker stuck to nothing: put down since the last look, or moved since it was on nothing
                if r.id in st:
                    continue
                v_ = kept_.get(r.name)
                if not (self._is_sticker(r.name) if v_ is None else v_):
                    continue
                if none.get(r.id) != np.asarray(r.m, float).tobytes():
                    again.setdefault(mname, []).append(r.id)
        if again:
            self._syncing = True
            try:
                for mname, ids in again.items():
                    try:
                        self._find_carriers(mname, ids)
                    except Exception:
                        # (not looked for again until it is moved: a part that cannot be read would have it
                        # looked for at every look)
                        mdl_ = self.models.get(mname)
                        if mdl_ is not None:
                            none_ = mdl_.__dict__.setdefault("stuck_none", {})
                            for r_ in mdl_.refs:
                                if r_.id in ids and r_.id not in mdl_.__dict__.get("stuck", {}):
                                    none_[r_.id] = np.asarray(r_.m, float).tobytes()
            finally:
                self._syncing = False

    def stuck(self, model: str | None = None) -> dict:
        """{sticker id: the id of the part it is stuck on} in a model."""
        mdl = self.model(model)
        self._carriers_now()
        self._poses(mdl)
        self._sync_stickers()           # (and none of a sticker or a part no longer there)
        return dict(getattr(mdl, "stuck", {}))

    def _is_sticker(self, name: str) -> bool:
        """Is part `name` a sticker (ldraw.role) - told without the document: brickcad's own by their name,
        others by the title and category of the library's file or the one the model carries. Kept by name."""
        kept = self.__dict__.setdefault("_sticker_kept", {})
        v = kept.get(name)
        if v is None:
            from . import stickers as _stk
            from .ldraw import parse_text
            n = norm_name(name)
            if n in self.models or self._model_name(n) in self.models:
                v = False
            elif n.rsplit("/", 1)[-1].startswith(_stk.PREFIX):
                v = True
            else:
                lines = self.embedded.get(n)
                try:
                    f = parse_text(n, lines) if lines is not None else self.lib.file(n)
                    v = role(n, f, self.lib) == "sticker"
                except Exception:
                    v = False
            kept[name] = v
        return v

    # ------------------------------------------------------------ stickers
    def _carrier_of(self, on: str, model: str | None = None):
        """(the model part `on` is in, its Ref, the 4x4 that takes that model's frame to the shown one's) of the
        part a sticker goes on: a solid part - not a placed submodel, not another sticker."""
        mname, r, F = self.locate(str(on), model)
        if self._model_name(r.name) in self.models:
            raise ValueError(f"{on} places the submodel {r.name}: a sticker goes on one of its parts ({on}.<id> - "
                             f"list_parts(model='{r.name}') names them)")
        ro = role(r.name, self.doc().scope.file(r.name), self.lib)
        if ro == "sticker":
            raise ValueError(f"{on} is a sticker ({r.name.removesuffix('.dat')}): give the part it is stuck on")
        if ro not in ("part", "chain"):
            raise ValueError(f"{on} ({r.name.removesuffix('.dat')}) is no solid part (a {ro}): a sticker goes on a part")
        return mname, r, F

    def _faces_on(self, name: str, R) -> list[dict]:
        """stickers.all_faces_of part `name` turned by R (3x3: as it stands in the model shown) - its flat faces and
        its round ones - kept by part and turn."""
        from . import stickers as _stk
        R = np.asarray(R, float)[:3, :3]
        scope = self.doc().scope
        key = (scope.key(name), np.round(R, 4).tobytes())
        kept = self.__dict__.setdefault("_faces_kept", {})
        if key not in kept:
            f = scope.flat(name)
            kept[key] = _stk.all_faces_of(f, R) if f is not None else []
            if len(kept) > 300:
                kept.pop(next(iter(kept)))
        return kept[key]

    def _bend(self, part: str) -> dict | None:
        """stickers.bend_of sticker `part`: how a film brickcad drew is bent round a round face (None: flat), kept
        by name (a drawn sticker's name holds its hash)."""
        from . import stickers as _stk
        if not str(part).replace("\\", "/").rsplit("/", 1)[-1].lower().startswith(_stk.PREFIX):
            return None
        kept = self.__dict__.setdefault("_bend_kept", {})
        if part not in kept:
            kept[part] = _stk.bend_of(self.doc().scope.file(part))
        return kept[part]

    def _figure_turn(self, r, W):
        """A minifig's part (a torso, a head) as it stands: its turn (3x3), whose -z is the figure's own front - or
        None for any other part."""
        try:
            f_ = self.doc().scope.file(r.name) or self.lib.file(r.name)
            t_ = " ".join(((f_.title if f_ else "") or "").lstrip("~=_ ").split())
        except Exception:
            t_ = ""
        return np.asarray(W, float)[:3, :3] if t_.startswith("Minifig") else None

    @staticmethod
    def _pick_face(faces: list, face, on, own=None) -> dict:
        """The face named (an id "f2", a name "front", "top", "slope front", "front 2") - or, none named, the
        largest free one, the front's and the top's first among about as large. own: the turn of a minifig's part
        (_figure_turn) - its "front" and "back" are its own (a runner's chest, wherever it looks), the model's
        are "+x", "-z" ..."""
        if face not in (None, ""):
            ax = str(face).strip().lower()
            if re.fullmatch(r"[+-]?[xyz]", ax):
                # a direction as placement replies name them ("-x"): the largest face that looks that way
                from . import stickers as _stk
                ax = ax if ax[0] in "+-" else "+" + ax
                hit = [f for f in faces if _stk.facing(f["n"]) == ax]
                if hit:
                    return max(hit, key=lambda f: f["free_area"])
                raise KeyError(f"no face of {on} looks toward {ax}: it has " +
                               ", ".join(f"{f['id']} ({f['name']}, {_stk.facing(f['n']) or 'askew'})" for f in faces))
            q = " ".join(str(face).lower().replace("_", " ").replace("-", " ").split())
            q = {"up": "top", "upper": "top", "down": "bottom", "under": "bottom", "underside": "bottom",
                 "slope": "slope front", "sloped": "slope front"}.get(q, q)
            if own is not None and q in ("front", "back"):
                # a figure turned to look along +x: face="front" put a runner's number on its side (round 34)
                from . import stickers as _stk
                d_ = np.asarray(own, float) @ np.array(dict(_stk._DIRS)[q], float)
                hit = [f for f in faces if float(np.asarray(f["n"], float) @ d_) > 0.94]
                if hit:
                    return max(hit, key=lambda f: f["free_area"])
            for f in faces:
                if q in (f["id"], f["name"], f["name"].replace("-", " ")):
                    return f
            for f in faces:
                if f["name"].replace("-", " ").startswith(q):
                    return f
            for f in faces:
                # ("front" on a part whose front is round: "round front")
                if f["name"].replace("-", " ").startswith("round " + q):
                    return f
            raise KeyError(f"no face {face!r} on {on}: it has " +
                           ", ".join(f"{f['id']} ({f['name']})" for f in faces) +
                           f" - sticker_faces('{on}') gives their sizes")
        good = [f for f in faces if not f["broken"]] or faces
        front, top = np.array([0.0, 0.0, -1.0]), np.array([0.0, -1.0, 0.0])
        return max(good, key=lambda f: f["free_area"] * (1 + 0.3 * float(f["n"] @ front) + 0.15 * float(f["n"] @ top)))

    def _on_sticker(self, shown: str, M, w: float, h: float, skip=(), bend=None, measure=None) -> list[str]:
        """Ids of the parts of the model shown that stand on a sticker w x h at M (4x4 of its middle) or press
        into it. bend (r, wrap): one bent round a round face. measure (a dict): how much of a flat one they hide
        is put in it (share, reach, d: stickers.covered_share) - none of it but its margin: no ids."""
        from . import stickers as _stk
        from .collide import Collider
        insts, owners = self._parts(shown)
        scope = self.doc().scope
        flat_of = lambda ins: scope.flat(ins.part)
        col = Collider(flat_of, self.an.cache)
        sk = {k for k, o in enumerate(owners) if o in skip}
        ks = _stk.covering(insts, flat_of, col, np.asarray(M, float), w, h, sk, keyf=lambda ins: scope.key(ins.part),
                           bend=bend)
        if measure is not None and ks and not bend:
            share, reach, d = _stk.covered_share(insts, flat_of, col, np.asarray(M, float), w, h, ks,
                                                 keyf=lambda ins: scope.key(ins.part))
            if reach <= _stk.EDGE_ONLY:
                return []                 # (a part along its edge, over its margin: as check() says nothing of it)
            measure.update(share=share, reach=reach, d=d)
        return sorted({owners[k] for k in ks})

    def sticker_faces(self, on: str, model: str | None = None) -> dict:
        """The faces of part `on` a sticker can go on: for each its id and name, the free area on it and the
        largest sticker it takes (LDU and studs), which way it looks, its middle in the model, and the parts that
        stand on it (`covered_by`). `default`: the face stick() takes when none is named."""
        from . import stickers as _stk
        shown = self._model_name(model) if model else self.main
        mname, r, F = self._carrier_of(on, model)
        W = F @ np.asarray(r.m, float)
        faces = self._faces_on(r.name, W[:3, :3])
        rows = []
        own_ = self._figure_turn(r, W)
        RF_ = np.asarray(F, float)[:3, :3]
        turned_ = not np.allclose(RF_, np.eye(3), atol=1e-6)
        for f in faces:
            row = _stk.face_row(f, W[:3, 3])
            if own_ is not None:
                row["its_own"] = _stk.own_word(own_, f["n"])
            if turned_:
                # (the way it looks in the submodel it is in, placed turned: a bus's own sides - round 35)
                row["in_its_submodel"] = _stk.facing(RF_.T @ np.asarray(f["n"], float)) or "askew"
            x0, y0, x1, y1 = f["rect"]
            Mc = _stk.placement(f, W[:3, 3], (x1 - x0, y1 - y0))
            ww, hh = max(x1 - x0 - 1, 0.5), max(y1 - y0 - 1, 0.5)
            bend = dict(r=f["r"], wrap=_stk.wrap_of(f), w=ww, h=hh) if f.get("kind") == "round" else None
            meas_ = {}
            hits = self._on_sticker(shown, Mc, ww, hh, {str(on)}, bend=bend, measure=meas_)
            if hits:
                row["covered_by"] = hits[:6]
                if meas_ and meas_["share"] < 0.6:
                    row["hidden_share"], row["hidden"] = round(meas_["share"], 2), _stk.where_word(meas_["d"])
            rows.append(row)
        out = dict(part=str(on), is_a=r.name.removesuffix(".dat"), faces=rows)
        if faces:
            out["default"] = self._pick_face(faces, None, on)["id"]
        else:
            out["none"] = (f"no flat face {_stk.MIN_SIDE:g} LDU across or more, nor a round one of "
                           f"{_stk.MIN_RADIUS:g} LDU radius or more")
        if any(f.get("kind") == "round" for f in faces):
            out["round_faces"] = ("a sticker on a round face is bent round it (its size is as printed, flat: "
                                  "`free` measures round the face; turn=1 turns it to go round it the other way)")
        pre = str(on).rsplit(".", 1)[0] + "." if "." in str(on) else ""
        on_it = [pre + sid for sid, cid in self.stuck(mname).items() if cid == r.id]
        if on_it:
            out["stickers_on_it"] = on_it
        if turned_:
            out["in_its_submodel"] = (f"{on} is in {str(mname).removesuffix('.ldr')}, placed turned: `facing` is the way "
                                      f"a face looks in the scene, `in_its_submodel` the way it looks in "
                                      f"{str(mname).removesuffix('.ldr')} itself (face= takes the face's id, or the "
                                      f"scene's way)")
        return out

    def stick(self, on: str, face: str | None = None, text: str = "", size=None, at=None, turn: int = 0,
              part: str | None = None, film=None, model: str | None = None, dry_run: bool = False,
              **design) -> dict:
        """Put a sticker on a face of part `on`: one brickcad draws - `text`, and `design` as
        stickers.draw_picture takes it (background, ink, draw, image, font, bold, align, vertical, fit, border,
        padding) - or one of LDraw's (`part`, a sticker of an official set). face: an id or a name
        sticker_faces() gives ("f2", "front", "top", "slope front"); none: the largest free face, the front's
        or the top's first. size [w, h] LDU, as the sticker is read (none: as large as the face takes, a little
        in from its edges); at [right, up] LDU from the middle of the face's free area; turn: quarter turns
        anticlockwise as one looks at it. film: the film's colour - its edges, and what shows where the picture
        is clear ("clear": the part shows through); none: the background's. The sticker is built in its part's
        step and goes with the part wherever it is moved (taken off with it too). dry_run: say what it would be,
        change nothing. On a round face (a round brick's side, a tank, a curved slope: sticker_faces names them
        "round ...") the sticker is bent round it - its size as printed, flat; `at` and the face's `free` measure
        round it - and only one brickcad draws (LDraw's stickers are flat)."""
        from . import stickers as _stk
        shown = self._model_name(model) if model else self.main
        mname, r, F = self._carrier_of(on, model)
        W = F @ np.asarray(r.m, float)
        faces = self._faces_on(r.name, W[:3, :3])
        if not faces:
            raise ValueError(f"{on} ({r.name.removesuffix('.dat')}) has no flat face {_stk.MIN_SIDE:g} LDU across "
                             f"or more for a sticker, nor a round one of {_stk.MIN_RADIUS:g} LDU radius or more")
        own_ = self._figure_turn(r, W)
        fc = self._pick_face(faces, face, on, own=own_)
        rnd = fc.get("kind") == "round"
        x0, y0, x1, y1 = fc["rect"]
        fw, fh = x1 - x0, y1 - y0
        mg = _stk.MARGIN if min(fw, fh) > 6 else 0.5
        turn = int(turn) % 4
        design = {k: v for k, v in design.items() if v is not None}
        if "ink" in design:
            design["color"] = design.pop("ink")
        notes: dict = {}
        ways_ = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1)}
        RF_ = np.asarray(F, float)[:3, :3]
        if str(face or "").strip() in ways_ and not np.allclose(RF_, np.eye(3), atol=1e-6):
            # a part in a submodel placed turned, its face named by the way it looks: the scene's way - said, with
            # the submodel's own (a campus's planner put a school bus's names on faces no one sees: face="+x" on a
            # wall of the bus, turned a quarter in the scene; round 35)
            own_way = _stk.facing(RF_.T @ np.asarray(fc["n"], float)) or "askew"
            asked_ = _stk.facing(RF_ @ np.asarray(ways_[str(face).strip()], float))
            sub_ = str(mname).removesuffix(".ldr")
            notes["face_in_the_scene"] = (
                f"{on} is in {sub_}, placed turned: face='{face}' is the way a face looks in the scene - this one "
                f"looks {own_way} in {sub_} itself" + (f"; the face that looks {face} in {sub_} is face='{asked_}' here"
                                                     if asked_ and asked_ != str(face).strip() else ""))
        if face in (None, "") and min(fw, fh) < 12 and not rnd:
            fl_ = self.doc().scope.flat(r.name)
            if fl_ is not None and len(fl_.tris):
                d_ = sorted((np.asarray(fl_.bbox()[1], float) - np.asarray(fl_.bbox()[0], float)).tolist(), reverse=True)
                if d_[0] * d_[1] > 2.5 * fw * fh:
                    # (a plate stood up as a sign: its big face has studs, and the sign went on its edge, 8 LDU
                    # high, its letters 0.4 LDU)
                    notes["face_note"] = (f"the face taken is {fw:.0f} x {fh:.0f} LDU, an edge: the part's larger "
                                          f"sides have studs on them or are not flat. A sign goes on a tile, or a "
                                          f"brick's or panel's side - or name the face (face=)")
        off = np.eye(4)
        st = None
        bend = None
        if part and rnd:
            raise ValueError(f"face {fc['id']} of {on} ({fc['name']}) is round, and LDraw's stickers are flat: one "
                             f"brickcad draws (text=, draw=, image=) is bent round it - or name a flat face "
                             f"(sticker_faces('{on}'))")
        if part:
            pname = self._part_name(part)
            scope = self.doc().scope
            if role(pname, scope.file(pname), self.lib) != "sticker":
                raise ValueError(f"{part} is no sticker ({(scope.file(pname).title if scope.file(pname) else '')}): "
                                 f"stickers(query) finds LDraw's stickers; text=/draw=/image= draw one")
            fl = scope.flat(pname)
            lo, hi = fl.bbox()
            w, h = float(hi[0] - lo[0]), float(hi[2] - lo[2])
            off[:3, 3] = [-(lo[0] + hi[0]) / 2, -float(hi[1]), -(lo[2] + hi[2]) / 2]
            colour = self._color(film) if film not in (None, "") else self._color("White")
        else:
            if size is not None:
                try:
                    w, h = float(size[0]), float(size[1])
                except (TypeError, ValueError, IndexError):
                    raise ValueError("size: [width, height] LDU (1 stud = 20)")
            else:
                w, h = fw - 2 * mg, fh - 2 * mg
                if turn % 2:
                    w, h = h, w
            if min(w, h) < 1.0 or max(w, h) > 2000:
                raise ValueError(f"a sticker {w:g} x {h:g} LDU: 1 to 2000 LDU a side")
            if not text and not design.get("draw") and not design.get("image") and "background" not in design:
                raise ValueError("a sticker of nothing: give text=, draw= (shapes), image= (a picture file) or a "
                                 "background colour - or part= for one of LDraw's (stickers(query) finds them)")
            words = " ".join(str(text or "").split()) or \
                (Path(str(design["image"])).stem if design.get("image") else "")
            recipe = dict(size=[round(w, 2), round(h, 2)], **({"text": text} if text else {}), **design)
            if rnd:
                wrap = _stk.wrap_of(fc, turn)
                round_len, most = (w if wrap == "width" else h), 0.95 * 2 * math.pi * fc["r"]
                if round_len > most:
                    raise ValueError(f"a sticker {round_len:g} LDU round a face of radius {fc['r']:.4g}: it goes round "
                                     f"{most:.0f} LDU at most (all the way round is {2 * math.pi * fc['r']:.0f})")
                bend = dict(r=fc["r"], wrap=wrap)
            st = _stk.make(self.lib, w, h, words=words, recipe=recipe, bend=bend, text=text, **design)
            notes.update(st["notes"])
            if notes.get("characters_no_font_has") and not dry_run:
                # (put on anyway, it printed boxes for them, found in a render much later)
                raise ValueError(f"no font on this machine has {notes['characters_no_font_has']!r}: the sticker would "
                                 f"print boxes for them, and nothing was put on - {notes.get('fonts_hint', '')}; "
                                 f"or other words (dry_run=True says it without this error)")
            pname = st["name"]
            colour = _stk.colour_code(self.lib, film if film not in (None, "") else design.get("background", "White"))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if at is not None:
            try:
                cx, cy = cx + float(at[0]), cy + float(at[1])
            except (TypeError, ValueError, IndexError):
                raise ValueError("at: [right, up] LDU from the middle of the face's free area")
        Mc = _stk.placement(fc, W[:3, 3], (w, h), at=(cx, cy), turn=turn)
        Ml = np.linalg.solve(F, Mc @ off)
        face_r_ = _stk.face_row(fc, W[:3, 3])
        if own_ is not None:
            face_r_["its_own"] = _stk.own_word(own_, fc["n"])
        out = dict(on=str(on), face=face_r_, size=[round(w, 2), round(h, 2)],
                   at=[round(cx - (x0 + x1) / 2, 2), round(cy - (y0 + y1) / 2, 2)], turn=turn,
                   part=pname.removesuffix(".dat"))
        over = _stk.overhang(fc, (w, h), (cx, cy), turn)
        if over:
            out["overhang"] = dict(over, hint="past the free area of the face (its edge, or a stud or a wall that "
                                   "stands on it): smaller, or at= toward the other side")
        if rnd:
            deg_ = math.degrees((w if bend["wrap"] == "width" else h) / fc["r"])
            out["round"] = dict(radius=round(float(fc["r"]), 2), wraps_deg=round(deg_),
                                goes_round=("its width" if bend["wrap"] == "width" else "its height"))
        meas_ = {}
        hits = self._on_sticker(shown, Mc, w, h, {str(on)},
                                bend=dict(bend, w=w, h=h) if bend else None, measure=meas_)
        if hits:
            out["covered_by"] = hits[:8]
            if meas_ and meas_["share"] < 0.6:
                # (part of it: check() lists it as partly_covered, review() under look_at)
                out["hidden_share"], out["hidden"] = round(meas_["share"], 2), _stk.where_word(meas_["d"])
        # other stickers on this face that it would lie over
        n_, rr, uu = fc["n"], fc["right"], fc["up"]
        p0 = Mc[:3, 3]
        pre = str(on).rsplit(".", 1)[0] + "." if "." in str(on) else ""
        lap = []
        mdl = self.models[mname]
        self._poses(mdl)
        refs_ = {x.id: x for x in mdl.refs}
        for sid, cid in mdl.stuck.items():
            o_ = refs_.get(sid)
            if cid != r.id or o_ is None:
                continue
            fo = self.doc().scope.flat(o_.name)
            if fo is None or not len(fo.tris):
                continue
            Mo = F @ np.asarray(o_.m, float)
            if rnd:
                # (on a round face: where the other's back's middle lies on it unrolled, and how far it reaches)
                bo = self._bend(o_.name)
                if bo:
                    mo, (wo, ho) = Mo[:3, 3], (bo["w"], bo["h"])
                else:
                    lo_, hi_ = fo.bbox()
                    mo = Mo[:3, :3] @ np.array([(lo_[0] + hi_[0]) / 2, float(hi_[1]), (lo_[2] + hi_[2]) / 2]) + Mo[:3, 3]
                    wo, ho = float(hi_[0] - lo_[0]), float(hi_[2] - lo_[2])
                xo, yo, gap_, n_o = _stk.face_coords(fc, W[:3, 3], mo)
                if abs(gap_) > 0.6 or float(-Mo[:3, 1] @ n_o) < 0.99:
                    continue
                _, _, r_o, _ = _stk.round_at(fc, xo, yo)
                if abs(float(Mo[:3, 0] @ r_o)) < 0.7:
                    wo, ho = ho, wo
                ww, hh = (h, w) if turn % 2 else (w, h)
                if abs(xo - cx) < (wo + ww) / 2 - 0.2 and abs(yo - cy) < (ho + hh) / 2 - 0.2:
                    lap.append(pre + sid)
                continue
            if float(-Mo[:3, 1] @ n_) < 0.99 or abs(float((Mo[:3, 3] - p0) @ n_)) > 0.6:
                continue
            lo_, hi_ = fo.bbox()
            cs = np.array([[x, 0.0, z] for x in (lo_[0], hi_[0]) for z in (lo_[2], hi_[2])]) @ Mo[:3, :3].T + Mo[:3, 3]
            ax, ay = (cs - p0) @ rr, (cs - p0) @ uu
            ww, hh = (h, w) if turn % 2 else (w, h)
            if ax.max() > -ww / 2 + 0.2 and ax.min() < ww / 2 - 0.2 and ay.max() > -hh / 2 + 0.2 and ay.min() < hh / 2 - 0.2:
                lap.append(pre + sid)
        if lap:
            out["over_stickers"] = lap
        out.update(notes)
        if dry_run:
            out["dry_run"] = True
            return out
        self._snapshot()
        if st is not None:
            if pname not in self.embedded:
                self.embedded[pname] = st["lines"]
                self.embedded_names = getattr(self, "embedded_names", {})
                self.embedded_names[pname] = pname
                self.embedded_nofile = getattr(self, "embedded_nofile", {})
                self.embedded_nofile[pname] = True
            self.data_blocks = getattr(self, "data_blocks", [])
            if not any(norm_name(d_) == st["png"] for d_, _, _ in self.data_blocks):
                self.data_blocks.append((st["png"], st["data"], True))
        self._n += 1
        sid = f"p{self._n}"
        mdl.refs.append(Ref(sid, pname, colour, Ml, r.step))
        mdl.stuck[sid] = r.id
        mdl.__dict__.setdefault("stuck_last", {})[sid] = (np.asarray(r.m, float).tobytes(), Ml.tobytes())
        self._doc_cache = None
        res = dict(sticker=pre + sid, **out)
        if pre:
            n_pl = self.placed(mname, model)
            res["in_submodel"] = (f"on {r.id} of {mname}" + (f", which stands {n_pl} times in the model: the "
                                  f"sticker is on every copy" if n_pl > 1 else ""))
        return res

    def sticker_info(self, sid: str, model: str | None = None) -> dict:
        """A sticker as it was put on: the part it is on, the face (id and name, as sticker_faces gives them),
        its size, `at` and `turn` on that face - stick()'s arguments - and, for one brickcad drew, how it was
        drawn (`design`: text, colours, shapes). What putting it on again changed needs."""
        from . import stickers as _stk
        shown = self._model_name(model) if model else self.main
        mname, r, F = self.locate(str(sid), model)
        scope = self.doc().scope
        if role(r.name, scope.file(r.name), self.lib) != "sticker":
            raise ValueError(f"{sid} is no sticker ({r.name.removesuffix('.dat')})")
        fl = scope.flat(r.name)
        lo, hi = fl.bbox()
        bend = self._bend(r.name)
        w, h = (bend["w"], bend["h"]) if bend else (float(hi[0] - lo[0]), float(hi[2] - lo[2]))
        out = dict(sticker=str(sid), part=r.name.removesuffix(".dat"), size=[round(w, 2), round(h, 2)],
                   film=self.lib.colours.name(r.color))
        rec = _stk.recipe_of(scope.file(r.name))
        if rec:
            out["design"] = {k: v for k, v in rec.items() if k not in ("size", "round")}
        if bend:
            out["round"] = dict(radius=round(bend["r"], 2), goes_round=("its width" if bend["wrap"] == "width"
                                                                        else "its height"))
        cid = self.stuck(mname).get(r.id)
        if not cid:
            return out
        pre = str(sid).rsplit(".", 1)[0] + "." if "." in str(sid) else ""
        out["on"] = pre + cid
        try:
            _, c, Fc = self.locate(pre + cid, model)
        except KeyError:
            return out
        W = Fc @ np.asarray(c.m, float)
        S = F @ np.asarray(r.m, float)
        mid_l = np.zeros(3) if bend else np.array([(lo[0] + hi[0]) / 2, float(hi[1]), (lo[2] + hi[2]) / 2])
        mid = S[:3, :3] @ mid_l + S[:3, 3]
        n_s = -S[:3, 1] / max(np.linalg.norm(S[:3, 1]), 1e-9)
        best = None
        for f in self._faces_on(c.name, W[:3, :3]):
            # (where its back's middle lies on each face - unrolled on a round one - and which way the face looks
            # there)
            x_, y_, gap, n_f = _stk.face_coords(f, W[:3, 3], mid)
            if float(n_f @ n_s) < 0.99 or abs(gap) >= 0.6:
                continue
            if best is None or abs(gap) < best[0]:
                best = (abs(gap), f, x_, y_)
        if best is None:
            return out
        _, f, x_, y_ = best
        x0, y0, x1, y1 = f["rect"]
        if f.get("kind") == "round":
            _, _, r_f, u_f = _stk.round_at(f, x_, y_)
        else:
            r_f, u_f = f["right"], f["up"]
        ax = S[:3, 0] / max(np.linalg.norm(S[:3, 0]), 1e-9)
        out.update(face=f["id"], face_name=f["name"],
                   at=[round(x_ - (x0 + x1) / 2, 2), round(y_ - (y0 + y1) / 2, 2)],
                   turn=int(round(math.degrees(math.atan2(float(ax @ u_f), float(ax @ r_f))) / 90.0)) % 4)
        return out

    def sticker_list(self, model: str | None = None) -> list[dict]:
        """The stickers in a model (and in the submodels it places: by dotted id): id, part, what it shows, its
        size (LDU), the part it is on, and whether brickcad drew it (`print`: to be printed - make the sheet with
        sticker_sheet)."""
        from . import stickers as _stk
        shown = self._model_name(model) if model else self.main
        insts, owners = self._parts(shown)
        scope = self.doc().scope
        step_of = {x.id: x.step for x in self.models[shown].refs}
        out = []
        for ins, o in zip(insts, owners):
            if ins.role != "sticker":
                continue
            f = scope.file(ins.part)
            fl = scope.flat(ins.part)
            w, h = _stk.size_of(fl, f) if fl is not None and len(fl.tris) else (0.0, 0.0)
            row = dict(id=o, part=ins.part.removesuffix(".dat"), title=(f.title if f else ""),
                       size=[round(w, 1), round(h, 1)], color=self.lib.colours.name(ins.color),
                       step=step_of.get(o.split(".")[0], 0))
            pre, _, own = o.rpartition(".")
            try:
                mn_, _, _ = self.locate(o, model)
                cid = self.stuck(mn_).get(own)
                if cid:
                    row["on"] = (pre + "." if pre else "") + cid
            except KeyError:
                pass
            if ins.part.startswith(_stk.PREFIX):
                rec = _stk.recipe_of(f) or {}
                if rec.get("text"):
                    row["text"] = rec["text"]
                # every word on it, the texts of its drawn shapes too (a station's name and a timetable drawn as
                # texts in boxes had no `text`, and read as a sticker with nothing written on it)
                said_ = [str(rec["text"])] if rec.get("text") else []
                said_ += [str(d_["text"]) for d_ in (rec.get("draw") or []) if isinstance(d_, dict) and d_.get("text")]
                if said_:
                    row["words"] = " ".join(" ".join(said_).split())
                row["print"] = True
            out.append(row)
        return out

    def _find_carriers(self, mname: str, ids=None) -> dict:
        """The part each sticker of a model read from a file is on (stickers.carrier: what lies right behind it),
        noted as if it had been stuck there - so the stickers of a set's file go with their parts as brickcad's
        do. Not written back (found again at the next reading): a file opened and saved stays as it was.
        ids: these stickers, put somewhere by themselves since (moved, copied, added as a part) - stuck to the
        part behind them now, written back; or to nothing, and looked at again when they are moved."""
        from . import stickers as _stk
        from .collide import Collider
        mdl = self.models[mname]
        self._poses(mdl)
        scope = self.doc().scope
        if ids is None:
            todo = [x for x in mdl.refs if x.id not in mdl.stuck and x.name not in self.models
                    and role(x.name, scope.file(x.name), self.lib) == "sticker"]
        else:
            ids = set(ids)
            todo = [x for x in mdl.refs if x.id in ids]
        if not todo:
            return {}
        insts, owners, lo_, hi_ = self._boxes(mname)               # (kept: what list_parts and check use too)
        flat_of = lambda ins: scope.flat(ins.part)
        col = Collider(flat_of, self.an.cache)
        bx = (lo_, hi_)
        found = mdl.__dict__.setdefault("stuck_found", set())
        none = mdl.__dict__.setdefault("stuck_none", {})
        last = mdl.__dict__.setdefault("stuck_last", {})
        refs = {r.id: r for r in mdl.refs}
        where = {o: k for k, o in enumerate(owners)}
        out = {}
        for x in todo:
            if x.id not in where:
                continue
            c = _stk.carrier(insts, flat_of, col, where[x.id], keyf=lambda ins: scope.key(ins.part), bx=bx,
                             bend=self._bend(x.name))
            if c is None or "." in owners[c] or owners[c] not in refs:
                # (on nothing - or on a part inside a placed submodel, which this model's line cannot name)
                none[x.id] = np.asarray(x.m, float).tobytes()
                if ids is not None:
                    mdl.stuck.pop(x.id, None)
                    last.pop(x.id, None)
                    found.discard(x.id)
                continue
            none.pop(x.id, None)
            mdl.stuck[x.id] = owners[c]
            c_ = refs[owners[c]]
            last[x.id] = (np.asarray(c_.m, float).tobytes(), np.asarray(x.m, float).tobytes())
            if ids is None:
                found.add(x.id)
            else:
                found.discard(x.id)
                if x.step < c_.step:
                    # (built in its part's step or later)
                    x.step = c_.step
                    self._doc_cache = None
            out[x.id] = owners[c]
        return out

    def stuck_deep(self, model: str | None = None) -> dict:
        """{sticker: the part it is on} for every sticker the model shows - those in its placed submodels by
        their dotted ids ("p94.p30": "p94.p12"), as the model's instances are owned."""
        shown = self._model_name(model) if model else self.main
        self._carriers_now()
        has = {n for n, m in self.models.items() if m.__dict__.get("stuck")}
        if not has:
            return {}
        _, owners = self._parts(shown)
        out, kept = {}, {}
        for o in owners:
            pre, _, own = o.rpartition(".")
            if pre:
                try:
                    mn = self.locate(o, model)[0]
                except KeyError:
                    continue
            else:
                mn = shown
            if mn not in has:
                continue
            st = kept.get(mn)
            if st is None:
                st = kept[mn] = self.stuck(mn)
            c = st.get(own)
            if c:
                out[o] = (pre + "." if pre else "") + c
        return out

    def doc(self) -> Document:
        if self._doc_cache is None:
            self._sync_stickers()
        if self._doc_cache is None:     # (looking behind a sticker moved by itself makes one)
            text = self.to_text()
            dirs = getattr(self, "dirs", None)
            key = (self.main, text, tuple(str(d) for d in (dirs or ())))
            # the last few documents, by their text: a part tried and taken out again (a dry run, where_it_fits'
            # trials, undo) gives the model back its document - reading an 8,000-part street's text again took a
            # fifth of a second - and what was worked out from it (_kept) holds again
            docs = self.__dict__.get("_docs_by_text")
            if docs is None:
                docs = self._docs_by_text = []
            for k_, d_ in docs:
                if k_ == key:
                    self._doc_cache = d_
                    break
            else:
                self._doc_cache = Document.from_text(self.lib, text, self.main, dirs=dirs)
                self._doc_cache.cap_is_part = self._cap_is_part
                docs.append((key, self._doc_cache))
                del docs[:-3]
        return self._doc_cache

    def _cap_is_part(self, name: str) -> bool:
        """Is what LDCad draws at the end of a path - a cable, a hose, a string - a part of the model? When it
        has a pin hole or an axle hole: a motor, a sensor, a receiver. Technic parts are built onto those, and
        a motor's axle hole is where a drive train begins."""
        try:
            return any(_what(c) in ("pin hole", "axle hole")
                       for c in self.an.cdb.of(name, self._doc_cache.scope if self._doc_cache else None))
        except Exception:
            return False

    def _state(self, steps: bool = True) -> bytes:
        """A fingerprint of every placed part of every model as it stands now (id, part, colour, step, pose): what
        the analysis of the model depends on. A millisecond for a thousand parts. steps=False: the same without the
        steps - what joins what, and where each part stands, is the same whatever its step."""
        import hashlib
        self._carriers_now()
        self._sync_stickers()
        h = hashlib.blake2b(digest_size=16)
        for name, mdl in self.models.items():
            refs = mdl.refs
            h.update(f"{name}#{len(refs)}#".encode())
            # (each model's in two pieces - its words, then its matrices - not two for each part: compared only
            # with another of this session's)
            h.update("".join([f"|{r.id}|{r.name}|{r.color}|{r.step}|" for r in refs]).encode() if steps else
                     "".join([f"|{r.id}|{r.name}|{r.color}|" for r in refs]).encode())
            h.update(b"".join([np.ascontiguousarray(r.m, dtype=float).tobytes() for r in refs]))
        return h.digest()

    def _kept(self, key, make):
        """Something worked out from the model as it stands, kept until the model is another: told by the
        fingerprint of its parts, so it holds however the change was made (a tool, a pose tried in place, undo).
        For what is only read."""
        kept = self._kept_now()
        if key not in kept:
            kept[key] = make()
        return kept[key]

    def _kept_now(self) -> dict:
        """What is kept for the model as it stands now (emptied when the model is another)."""
        st = self._state()
        kept = getattr(self, "_kept_for", None)
        if kept is None or kept[0] != st:
            # (the last few states' are kept too, each beside the document it was worked out from: a part tried
            # and taken out again finds what was worked out before it, the same document read the same)
            doc = self.doc()
            lru = self.__dict__.get("_kept_lru")
            if lru is None or kept is None:          # (_kept_for = None forgets all that was kept, as before)
                lru = self._kept_lru = []
            for st_, d_, doc_ in lru:
                if st_ == st and doc_ is doc:
                    kept = self._kept_for = (st, d_)
                    break
            else:
                kept = self._kept_for = (st, {})
                lru.append((st, kept[1], doc))
                del lru[:-3]
        return kept[1]

    def count_parts(self, mname: str | None = None) -> int:
        """How many parts the model places, its submodels counted out - a count, no instances made (a scene of
        375,000 parts: a few milliseconds)."""
        memo: dict = {}

        def n(name, seen):
            if name in memo:
                return memo[name]
            mdl = self.models.get(name)
            if mdl is None or name in seen:
                return 1
            tot = 0
            for r in mdl.refs:
                tot += n(r.name, seen | {name}) if isinstance(r.name, str) and r.name in self.models else 1
            memo[name] = tot
            return tot
        return n(self._model_name(mname) if mname else self.main, frozenset())

    def _parts(self, mname: str):
        """(instances, owners) of a model as it stands, as _instances_of gives them - kept, and so only to be
        read (what poses or changes instances takes its own from _instances_of)."""
        def make():
            got = self._instances_of(mname)
            if mname == self.main:
                self.an.room = len(got[0])             # (what the analyzer keeps of its checks: see Analyzer.room)
            return got
        return self._kept(("parts", mname), make)

    def _report(self, mname: str, depth: bool = False):
        """(instances, owners, report): the whole-model analysis of a model as it stands - joints, collisions,
        pieces - worked out once for each state of the model (a thousand-part model: half a second, which
        every check, inspect_part and physics of the same state used to pay again). Not to be changed."""
        def make():
            insts, owners = self._parts(mname)
            return insts, owners, self._treads_held(mname, insts, owners,
                                                    self.an.check(insts, self.doc().scope, depth=depth))
        return self._kept(("report", mname, bool(depth)), make)

    def _treads_held(self, mname: str, insts, owners, rep):
        """A loop of links that tread() laid round wheels cannot leave them: it is joined to each of those
        wheels it still goes round. (A link is taken as lying on a sprocket where their meshes meet. Round
        sprockets that stood a tooth further round, the links of two treads lay 1.1 LDU clear of every tooth:
        a finished excavator was "in 3 pieces", its treads "joined to nothing: they would fall".)"""
        import re
        treads = {}
        for name, m_ in self.models.items():
            line = next((h for h in (m_.header or []) if "!BRICKCAD TREAD" in h), None)
            got = re.search(r"\[round=([^\]]*)\]", line) if line else None
            if got:
                treads[name] = [w for w in got.group(1).split(",") if w]
        if not treads:
            return rep
        placed = {r.id: self._model_name(r.name) for m_ in self.models.values() for r in m_.refs
                  if isinstance(r.name, str) and not r.name.lower().endswith(".dat") and self._model_name(r.name) in treads}
        if not placed:
            return rep
        if owners is None:
            owners = self._parts(mname)[1]
        loops, first = {}, {}
        for k, o in enumerate(owners):
            ids = str(o).split(".")
            first.setdefault(str(o), k)
            for i, pid in enumerate(ids[:-1]):
                if pid in placed:
                    loops.setdefault((".".join(ids[:i]), placed[pid], pid), []).append(k)
                    break
        from .analysis import grouped, joint_holds
        from .connect import Joint
        added = False
        for (up, name, _), ks in loops.items():
            if len(ks) < 3:
                continue
            P = np.array([insts[k].m[:3, 3] for k in ks])
            c = P.mean(0)
            vt = np.linalg.svd(P - c)[2]
            poly = (P - c) @ vt[:2].T                              # the loop, link after link, in its own plane
            for wid in treads[name]:
                kw = first.get(f"{up}.{wid}" if up else wid)
                if kw is None:
                    continue
                w = insts[kw].m[:3, 3] - c
                x, y = float(w @ vt[0]), float(w @ vt[1])
                inside = False
                for i in range(len(poly)):                          # (is the wheel's middle within the loop?)
                    (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % len(poly)]
                    if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
                        inside = not inside
                if not inside or abs(float(w @ vt[2])) > 60.0:
                    continue
                mine = set(ks)
                if any(j.kind != "align" and joint_holds(j) and ((j.a in mine and j.b == kw) or (j.b in mine and j.a == kw))
                       for j in rep.joints):
                    continue                                        # (its links lie on the wheel already)
                near = ks[int(np.argmin(np.linalg.norm(P - insts[kw].m[:3, 3], axis=1)))]
                rep.joints.append(Joint(int(near), int(kw), -1, -1, "track", 0.0))
                added = True
        if added:
            rep.pieces, rep.isolated = grouped(insts, rep.joints)
        return rep

    def _report_about(self, mname: str, insts, sub):
        """The analysis a verdict on the parts `sub` reads. The whole model's, if it is there already for this
        state or this is the second question about the same state (reading: a loop over the parts of a model
        asks a thousand times, and the whole analysis answers them all). The first question about a new state
        (editing: a part put down, looked at, the next one put down) looks at those parts alone, at half the
        price."""
        kept = self._kept_now()
        hit = kept.get(("report", mname, True))
        if hit is not None:
            return hit[2]
        if kept.get(("asked", mname)):
            return self._report(mname, True)[2]
        kept[("asked", mname)] = True
        return self._treads_held(mname, insts, None, self.an.check(insts, self.doc().scope, depth=True, subset=sub))

    def _world(self, mname: str):
        """(instances, owners, connectors in the world, candidate pairs) of a model as it stands; kept likewise."""
        from .connect import world_connectors, candidate_pairs

        def make():
            insts, owners = self._parts(mname)
            W = self.an.world(insts, self.doc().scope)
            return insts, owners, W, [(int(i), int(j)) for i, j in candidate_pairs(W)]
        return self._kept(("world", mname), make)

    def model(self, name: str | None = None) -> Model:
        return self.models[self._model_name(name) if name else self.main]

    def _now_in_pieces(self, rid) -> str:
        """An id that is gone because the actuator it named was taken apart (an applied drive that sent a
        one-part actuator part of the way out): what stands in its place - or ''."""
        for mdl in self.models.values():
            rp_ = (mdl.__dict__.get("replaced") or {}).get(str(rid))
            if rp_ and not any(r.id == str(rid) for r in mdl.refs):
                # (a brick of a wall that cladding() took out and put bricks with side studs in its place)
                names = {r.id: r.name for r in mdl.refs}
                now_ = [f"{i} ({names[i].replace('.dat', '')})" for i in rp_.get("now", []) if i in names]
                return (f"{rid} ({rp_.get('part')}) was taken out by {rp_.get('by', 'cladding')}(): in its place " +
                        (", ".join(now_) if now_ else "nothing of it is left now") +
                        " (`anchors.replaced` in that reply; leave=[cells] keeps a brick it should not touch)")
            was = (getattr(mdl, "apart", None) or {}).get(str(rid))
            if was:
                names = {r.id: r.name for r in mdl.refs}
                pcs = [f"{i} ({names[i].replace('.dat', '')})" if i in names else i for i in was.get("pieces", [])]
                return (f"{rid} was an actuator in one part: since a drive(apply=True) sent it part of the way out it "
                        f"is in the model as its pieces {', '.join(pcs)} (`taken_apart` in that reply; undo brings "
                        f"the one part back)")
        return ""

    def find(self, rid: str, model: str | None = None, hint: bool = True) -> Ref:
        """The model's own part `rid`. hint=False: the KeyError of an id that is not one says so without
        naming the dotted ids it goes by in placed submodels (for a caller that tries a name next: a tree
        asked connectors() of its parts' names 6,000 times, and each miss looked through the whole model)."""
        mdl = self.model(model)
        for r in mdl.refs:
            if r.id == rid:
                if rid in mdl.__dict__.get("stuck", ()):
                    self._sync_stickers()           # (a sticker: where its part has taken it since)
                return r
        gone = self._now_in_pieces(rid)
        if gone:
            raise KeyError(gone)
        if "." in str(rid):
            try:
                sub, r, _ = self.locate(rid, model)
            except KeyError:
                pass
            else:
                if not hint:
                    raise KeyError(f"{rid} is {r.id} inside the placed submodel {sub}")  # (not read: see hint)
                top = rid.rsplit(".", 1)[0]
                n = self.placed(sub, model)
                raise KeyError(f"{rid} is {r.id} inside the placed submodel {top} ({sub}"
                               f"{f', which stands {n} times in the model' if n > 1 else ''}): this works on the "
                               f"parts of one model - give it id '{r.id}' with model='{sub}' (in the submodel's own "
                               f"frame{'; every copy changes' if n > 1 else ''}), or flatten_submodel('{top.split('.')[0]}') "
                               f"first to make its parts the model's own")
        raise KeyError(f"no part {rid!r} in {model or self.main}" + (self._inner_hint(rid, model) if hint else ""))

    def _inner_hint(self, rid: str, model: str | None = None) -> str:
        """For an id that is not one of the model's own: the dotted ids it goes by where it is a part of a
        placed submodel ("p222" of tram.ldr, placed as p260: "p260.p222") - or ''."""
        try:
            mname = self._model_name(model) if model else self.main
            _, owners = self._parts(mname)            # (only read: kept per state - a placement asks twice)
        except Exception:
            return ""
        rid = str(rid)
        hits = sorted({o for o in owners if o and "." in o and o.split(".")[-1] == rid})
        if not hits:
            return ""
        sub = None
        try:
            sub = self.locate(hits[0], model)[0]
        except Exception:
            pass
        # (or by its own id with that model named, as the call that placed it had it: an observatory's builder put
        # a sticker on the id place_many(model=...) gave, without model= - round 35)
        return (f": {rid} is a part of {sub or 'a placed submodel'} - in {mname} it goes by "
                f"{', '.join(repr(h) for h in hits[:3])}{' ...' if len(hits) > 3 else ''}" +
                (f" (or {rid!r} with model={str(sub)!r}, as the call that placed it had it)" if sub else ""))

    def locate(self, rid: str, model: str | None = None):
        """(model name, Ref, frame) of the line that places part `rid`: "p94.p12" is p12 in the submodel that p94
        places ("p94.p20.p12": two deep), and `frame` the 4x4 that takes that submodel's own coordinates to those
        of the model shown. A plain id: its own model, the identity."""
        mname = self._model_name(model) if model else self.main
        F = np.eye(4)
        *tops, last = str(rid).split(".")
        for t in tops:
            r = next((x for x in self.models[mname].refs if x.id == t), None)
            if r is None:
                raise KeyError(f"no part {t!r} in {mname}")
            sub = self._model_name(r.name)
            if sub not in self.models:
                raise KeyError(f"{t} in {mname} is a single part ({r.name}), not a placed submodel: no {rid!r}")
            F = F @ np.asarray(r.m, float)
            mname = sub
        r = next((x for x in self.models[mname].refs if x.id == last), None)
        if r is None:
            raise KeyError((not tops and self._now_in_pieces(rid)) or
                           (f"no part {last!r} in {mname}" if tops else
                            f"no part {rid!r} in {mname}" + self._inner_hint(rid, model)))
        if last in self.models[mname].__dict__.get("stuck", ()):
            self._sync_stickers()
        return mname, r, F

    def placed(self, sub: str, model: str | None = None) -> int:
        """How many times the model `sub` stands in the model shown (itself: once)."""
        sub = self._model_name(sub)
        memo = {}

        def count(m):
            if m == sub:
                return 1
            if m not in memo:
                memo[m] = 0                                     # (a model that places itself: counted no further)
                memo[m] = sum(count(n_) for n_ in (self._model_name(r.name) for r in self.models[m].refs)
                              if n_ in self.models)
            return memo[m]
        return count(self._model_name(model) if model else self.main)

    def inside(self, ids, model: str | None = None) -> dict:
        """For ids of parts inside placed submodels, what a change to each of them is a change of: {id: "p12 of
        cabin.ldr, which stands 2 times in the model: every copy changes ..."}. Empty for plain ids."""
        out = {}
        for i in ([ids] if isinstance(ids, str) else ids):
            if "." not in str(i):
                continue
            try:
                sub, r, _ = self.locate(i, model)
            except KeyError:
                continue
            n = self.placed(sub, model)
            top = str(i).split(".")[0]
            out[i] = (f"{r.id} of {sub}, which stands {n} times in the model: every copy changes "
                      f"(flatten_submodel('{top}') first, to change this one alone)" if n > 1 else f"{r.id} of {sub}")
        return out

    def _instances_of(self, model: str) -> tuple[list[Instance], list[str]]:
        """Instances of a model in its own frame, and the ref id each came from."""
        self.doc()
        mdl = self.models.get(model)
        if mdl is None:
            # (said whole: render_model(model="block_ss.ldr", frame=a box) of a file without it answered "frame (a
            # box): block_ss.ldr", and the campus's mender took it for a box that framed nothing; round 36)
            raise KeyError(f"no model {model!r} in this file (its models: {', '.join(list(self.models)[:12])}"
                           f"{', ...' if len(self.models) > 12 else ''})")
        insts, owners = [], []
        order = {}
        def inner(ins, k):
            # "p94.p12": part p12 of the submodel placed as p94 (deeper: "p94.p20.p12")
            ids = []
            for sub, idx in ins.path:
                if sub not in self.models:
                    return str(k)
                if sub not in order:
                    order[sub] = sorted(self.models[sub].refs, key=lambda r_: r_.step)
                if idx >= len(order[sub]):
                    return str(k)
                ids.append(order[sub][idx].id)
            return ".".join(ids) if ids else str(k)
        new_ = object.__new__
        for r in mdl.refs:
            item = self._item(r.name, r.color)
            for k, ins in enumerate(item):
                # (a shallow copy, as copy.copy makes it - without its round trip: 375,000 parts, 1.4 s; round 36)
                c = new_(type(ins))
                c.__dict__.update(ins.__dict__)
                c.m = r.m @ ins.m
                insts.append(c)
                owners.append(r.id if len(item) == 1 and not ins.path else f"{r.id}.{inner(ins, k)}")
        return insts, owners

    def _item(self, name: str, color: int) -> list[Instance]:
        d = self.doc()
        if d.is_part(name):
            ro = role(name, d.scope.file(name), self.lib)
            return [Instance(name, color, np.eye(4), (), 0, 0, ro in ("flex", "decor"), ro)]
        out = d.instances(name)
        for i in out:
            if i.color == MAIN:
                i.color = color
        return out

    # ------------------------------------------------------------ editing
    def add(self, part: str, color=None, at=None, rot=None, m=None, step: int | None = None,
            model: str | None = None, note: str = "") -> str:
        """Put a part (or a submodel) at an explicit pose. Returns its id."""
        name = self._part_name(part)
        mdl = self.model(model)
        self._snapshot()
        self._n += 1
        rid = f"p{self._n}"
        mm = np.asarray(m, float) if m is not None else _matrix(rot, at)
        st = step if step is not None else (max([r.step for r in mdl.refs], default=0) or 1)
        mdl.refs.append(Ref(rid, name, self._color(color), mm, st, note))
        return rid

    def _add_raw(self, name, color, m, model=None, step=None) -> str:
        """add() without its own undo snapshot (for operations that already took one)."""
        mdl = self.model(model)
        self._n += 1
        rid = f"p{self._n}"
        st = step if step is not None else (max([r.step for r in mdl.refs], default=0) or 1)
        mdl.refs.append(Ref(rid, name, self._color(color), np.asarray(m, float), st))
        self._doc_cache = None
        return rid

    def remove(self, rid: str, model: str | None = None):
        if "." in rid and rid.split(".")[0].startswith("p"):
            # a part inside a placed submodel ("p59.p57"): removed from that submodel (every copy of it)
            inst, inner = rid.split(".", 1)
            return self.remove(inner, self._model_name(self.find(inst, model).name))
        mdl = self.model(model)
        k = next((i for i, r in enumerate(mdl.refs) if r.id == rid), None)
        if k is None:
            # (before the undo step is made: a removal that failed left one behind, and the undo() meant for
            # the change before it then undid nothing)
            raise KeyError(self._now_in_pieces(rid) or f"no part {rid!r}")
        self._snapshot()
        gone = mdl.refs.pop(k)
        # the stickers stuck on it go with it
        self._poses(mdl)
        st_ = getattr(mdl, "stuck", {})
        st_.pop(rid, None)
        with_it = [sid for sid, cid in st_.items() if cid == rid]
        if with_it:
            mdl.refs = [r for r in mdl.refs if r.id not in set(with_it)]
            for sid in with_it:
                st_.pop(sid, None)
        self.removed_with = with_it
        # a hose or cable laid by flex() is a generated submodel placed once: with its placing gone nothing is
        # left to build from it - it stayed in the file, and the parts list counted its segments (a wire laid
        # three times over a tram stop: 118 parts that were nowhere in the model)
        gm = self.models.get(self._model_name(gone.name)) if isinstance(gone.name, str) else None
        if gm is not None and gm is not mdl \
                and any("GENERATED [generator=brickcad flex" in h or "!BRICKCAD TREAD" in h for h in (gm.header or [])) \
                and not any(r.name == gone.name for m_ in self.models.values() for r in m_.refs):
            del self.models[self._model_name(gone.name)]
        # lines that came before it (meta such as LSynth markers, comments) stay in the file, with the next part
        if gone.pre:
            if k < len(mdl.refs):
                mdl.refs[k].pre = gone.pre + mdl.refs[k].pre
            else:
                mdl.tail = gone.pre + mdl.tail
        self._doc_cache = None

    def unplaced(self) -> dict:
        """The submodels of the file that nothing places - a subassembly waiting for its step, or what is left
        of one whose placing was removed: name -> the single parts in it."""
        used = {r.name for mdl in self.models.values() for r in mdl.refs}
        out = {}
        for name in self.models:
            if name != self.main and name not in used:
                out[name] = sum(1 for i in self.doc().instances(name) if i.role != "decor")
        return out

    def remove_submodel(self, name: str) -> dict:
        """Delete a submodel's definition from the file. Only one that nothing places (one undo step)."""
        mname = self._model_name(name)
        if mname not in self.models:
            raise KeyError(f"no submodel {name!r}: the file has {sorted(m_ for m_ in self.models if m_ != self.main)}")
        if mname == self.main:
            raise KeyError(f"{mname} is the model itself")
        where = [(m_, r.id) for m_, mdl in self.models.items() for r in mdl.refs if r.name == mname]
        if where:
            raise KeyError(f"{mname} is still placed: " + ", ".join(f"{i} in {m_}" for m_, i in where[:6]) +
                           (f" and {len(where) - 6} more" if len(where) > 6 else "") +
                           " - remove_part those first (or flatten_submodel to keep its parts)")
        n = sum(1 for i in self.doc().instances(mname) if i.role != "decor")
        inner = sorted({r.name for r in self.models[mname].refs if r.name in self.models})
        self._snapshot()
        del self.models[mname]
        self._doc_cache = None
        left = self.unplaced()
        return dict(removed=mname, parts_in_it=n, rev=self.rev,
                    **({"now_placed_nowhere": {k: left[k] for k in inner if k in left}}
                       if any(k in left for k in inner) else {}))

    def swap(self, rid: str, part: str, color=None, model: str | None = None) -> dict:
        """Another part in the place of a placed one: the line that places `rid` names `part` instead - same id,
        position, turn and building step (one undo step). The two parts' own origins and axes decide whether
        that is the same place in the model: the caller looks at the verdict."""
        mname, ref, _ = self.locate(rid, model)
        new = self._part_name(part)
        if new in self.models and (new == mname or self.placed(mname, new)):
            raise KeyError(f"{new} holds {mname}: it cannot stand inside it")
        code = self._color(color) if color not in (None, "") else None
        was = (ref.name, ref.color)
        self._snapshot()
        ref.name = new
        if code is not None:
            ref.color = code
        self._doc_cache = None
        return dict(was=was[0], was_color=was[1], now=new, color=ref.color)

    def piece_of(self, rid: str, model: str | None = None) -> list[str]:
        """Top-level ids of everything joined (directly or through other parts) to part `rid`."""
        mname = self._model_name(model) if model else self.main
        insts, owners, rep = self._report(mname)
        top = [o.split(".")[0] if o else None for o in owners]
        want = rid.split(".")[0]
        for p in rep.pieces:
            ids = {top[k] for k in p}
            if want in ids:
                order = {r.id: k for k, r in enumerate(self.models[mname].refs)}
                return sorted((i for i in ids if i), key=lambda i: order.get(i, 0))
        return [want]

    def move_piece(self, rid: str, at=None, rot=None, by=None, turn=None, model: str | None = None,
                   ids=None, until_contact: bool = False, step: float = 2.0):
        """Move the whole joined piece part `rid` belongs to, rigidly (one undo step): `turn` = [x, y, z, degrees]
        about that axis through the part's origin, then the part goes to rotation `rot` / position `at`, or
        shifts `by`; everything joined to it keeps its place relative to it. Returns the ids moved.
        ids: the parts that move together, instead of the piece (a minifigure's eleven parts, a chassis not yet
        joined to anything). until_contact (with `by`): the group goes along `by` and stops just before one of
        its parts runs into a part outside it (what its parts did to each other before is not counted)."""
        mname = self._model_name(model) if model else self.main
        if ids is None:
            ids = self.piece_of(rid, model)
        else:
            ids = list(dict.fromkeys([rid.split(".")[0]] + [str(i).split(".")[0] for i in ids]))
            for i in ids:
                self.find(i, model)                     # (a KeyError for an id that is not in this model)
        r = self.find(rid.split(".")[0], model)
        if until_contact:
            if by is None or turn is not None or rot is not None or at is not None:
                raise ValueError("until_contact goes along by= only")
            return self._slide_group(ids, by, model, step)
        M0 = np.asarray(r.m, float).copy()
        M1 = M0.copy()
        if turn is not None:
            ax = np.asarray(turn[:3], float)
            ax = ax / max(np.linalg.norm(ax), 1e-9)
            th = np.radians(float(turn[3]))
            K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)
            M1[:3, :3] = R @ M1[:3, :3]
        if rot is not None:
            M1[:3, :3] = np.asarray(rot, float).reshape(3, 3)
        if at is not None:
            M1[:3, 3] = np.asarray(at, float)
        if by is not None:
            M1[:3, 3] = M1[:3, 3] + np.asarray(by, float)
        T = M1 @ np.linalg.inv(M0)
        self._snapshot()
        for ref in self.models[mname].refs:
            if ref.id in ids:
                ref.m = T @ np.asarray(ref.m, float)
        self._doc_cache = None
        return ids

    def _slide_group(self, ids, by, model, step=2.0):
        """Move parts `ids` together along `by` until one of them would run into a part outside the group (to
        0.05 LDU). Returns (ids, how far they went)."""
        mname = self._model_name(model) if model else self.main
        mine = set(ids)
        refs = [r_ for r_ in self.models[mname].refs if r_.id in mine]
        d = np.asarray(by, float)
        L = float(np.linalg.norm(d))
        u = d / max(L, 1e-9)

        def hits():
            return self._hits_across(list(mine), model)

        def shift(h):
            for r_ in refs:
                r_.m[:3, 3] += u * h
            self._doc_cache = None

        self._snapshot()
        before = hits()
        done = 0.0
        # (a step where no box of the group comes near a box outside it has no collision across: not checked)
        clear_ = self._clear_way(list(mine), u, L, model)
        while done < L - 1e-9:
            h = min(step, L - done)
            shift(h)
            if clear_(done + h) and hits() - before:
                shift(-h)
                lo, hi = 0.0, h
                while hi - lo > 0.05:
                    mid = (lo + hi) / 2
                    shift(mid)
                    hit = bool(hits() - before)
                    shift(-mid)
                    lo, hi = (lo, mid) if hit else (mid, hi)
                shift(lo)
                done += lo
                done -= self._back_to_joints(refs, u, list(mine), model, before_pairs=before, cross=mine)
                break
            done += h
        return ids, round(done, 2)

    def _axial_fit(self, ids, u, model, reach=1.5):
        """How far back along u (toward where the moved parts came from) their studs and stud holes are into
        those of the parts around them: the median of the coaxial pairs' overlaps of up to `reach` LDU, or None.
        A stud's base and a hole's mouth are both the start of the connector's length; mated, they meet.
        (From the connectors as the library has them, not the rounded figures connectors() reports.)"""
        mine = set(i.split(".")[0] for i in ids)
        mname = self._model_name(model) if model else self.main
        u = np.asarray(u, float)
        insts, owners = self._instances_of(mname)
        scope = self.doc().scope
        cache = {}

        def ends(ins):
            if ins.role not in ("part", "chain"):
                return []
            if ins.part not in cache:
                rows = []
                for c in self.an.cdb.of(ins.part, scope):
                    w = _what(c)
                    if w == "stud" or w in ("stud hole", "square socket"):
                        rows.append((w == "stud", c.origin + c.axis * c.s0, c.axis))
                cache[ins.part] = rows
            R, t = ins.m[:3, :3], ins.m[:3, 3]
            out = []
            for male, b, a in cache[ins.part]:
                aw = R @ a
                aw = aw / max(np.linalg.norm(aw), 1e-12)
                if abs(float(aw @ u)) >= 0.95:
                    out.append((male, R @ b + t, aw))
            return out
        mv, boxes = [], []
        for ins, o in zip(insts, owners):
            if o.split(".")[0] in mine:
                mv += ends(ins)
        if not mv:
            return None
        P = np.array([q[1] for q in mv])
        lo, hi = P.min(0) - 2.0, P.max(0) + 2.0
        fx = []
        for ins, o in zip(insts, owners):
            if o.split(".")[0] in mine:
                continue
            for q in ends(ins):
                if np.all(q[1] > lo) and np.all(q[1] < hi):
                    fx.append(q)
        offs = []
        for is_m, b, a in mv:
            for is_m2, b2, a2 in fx:
                if is_m == is_m2 or float(a @ a2) < 0.95:
                    continue
                d = b2 - b
                along = float(d @ a)
                if np.linalg.norm(d - along * a) > 1.0:
                    continue
                s_ = -float(d @ u)              # the moved end has to go this far back along u to meet the other
                if -1e-9 <= s_ <= reach:
                    offs.append(s_)
        return float(np.median(offs)) if offs else None

    def _back_to_joints(self, refs, u, ids, model, before_pairs=None, cross=None, reach=1.5):
        """After a move along u has stopped at the first contact: the collision test lets a part sink up to
        about 0.9 LDU into another (a brick dropped onto a plate stopped 0.875 LDU low, joined to nothing).
        Back off along -u by up to `reach` LDU, in eighths, to where the moved parts make the most joints with
        no new collision; there they stay. Returns how far it went back (0 when no joint was found)."""
        def state():
            v = self.verdict(ids, model)
            cols = {tuple(sorted((c_["a"], c_["b"]))) for c_ in v["collisions"]
                    if cross is None or (c_["a"].split(".")[0] in cross) != (c_["b"].split(".")[0] in cross)}
            n = sum(sum(k.values()) if isinstance(k, dict) else 1 for k in (v.get("joined") or {}).values())
            return n, cols

        def shift(h):
            for r_ in refs:
                r_.m[:3, 3] -= u * h
            self._doc_cache = None

        n0, _ = state()
        # first the exact way: studs and the holes over them, coaxial and a little into each other - the shift
        # back that puts each stud's base on its hole's mouth
        e = self._axial_fit(ids, u, model, reach)
        if e is not None and e > 1e-6:
            shift(e)
            n, cols = state()
            if n >= n0 and not (cols - (before_pairs or set())):
                return e
            shift(-e)
        best, back = (n0, 0.0), 0.0
        for q in range(1, int(reach * 8) + 1):
            shift(0.125)
            back += 0.125
            n, cols = state()
            if cols - (before_pairs or set()):
                continue
            if n > best[0]:
                best = (n, back)
        shift(best[1] - back)
        return best[1]

    def move(self, rid: str, m=None, at=None, rot=None, by=None, model: str | None = None,
             until_contact: bool = False, step: float = 1.0):
        """Set a part's pose, or shift it `by` an offset. until_contact: go along `by` in `step` LDU steps
        and stop just before the part would collide (returns how far it went). A part inside a placed submodel
        ("p59.p57", as check() names it) is moved in that submodel; m/at/rot/by are in world coordinates."""
        if "." in rid and rid.split(".")[0].startswith("p"):
            inst, inner = rid.split(".", 1)
            iref = self.find(inst, model)
            sub = self._model_name(iref.name)
            Mi = np.asarray(iref.m, float)
            Ri = Mi[:3, :3]
            if by is not None:
                by = (Ri.T @ np.asarray(by, float)).tolist()
            if m is not None:
                m = (np.linalg.inv(Mi) @ np.asarray(m, float)).tolist()
            if at is not None:
                at = (Ri.T @ (np.asarray(at, float) - Mi[:3, 3])).tolist()
            if rot is not None:
                rot = (Ri.T @ np.asarray(rot, float).reshape(3, 3)).reshape(-1).tolist()
            return self.move(inner, m=m, at=at, rot=rot, by=by, model=sub, until_contact=until_contact, step=step)
        r = self.find(rid, model)
        if until_contact and by is not None:
            d = np.asarray(by, float)
            L = float(np.linalg.norm(d))
            u = d / max(L, 1e-9)
            self._snapshot()
            done = 0.0
            # (each step asks only for the collisions, and none where no box of the part comes near a box of
            # another: what it does to itself - a submodel's parts - is asked at the first step, and is the same
            # at the others, the part only shifted. The same steps, the same stop: a loco lowered onto its rails
            # took 54 s, round 31)
            clear_ = self._clear_way(rid, u, L, model)
            # (what it touches before it goes - a neighbour it is in already - does not stop it; only a part
            # outside it does, as a group's slide: _slide_group)
            before_ = self._hits_across(rid, model)
            first_ = True
            while done < L - 1e-9:
                h = min(step, L - done)
                r.m[:3, 3] += u * h
                self._doc_cache = None
                if first_ or clear_(done + h):
                    hits_ = self._hits_across(rid, model) - before_
                else:
                    hits_ = set()
                first_ = False
                if hits_:
                    r.m[:3, 3] -= u * h
                    self._doc_cache = None
                    # the contact lies within this last step: close in on it (to 0.05 LDU)
                    lo, hi = 0.0, h
                    while hi - lo > 0.05:
                        mid = (lo + hi) / 2
                        r.m[:3, 3] += u * mid
                        self._doc_cache = None
                        hit = bool(self._hits_across(rid, model) - before_)
                        r.m[:3, 3] -= u * mid
                        self._doc_cache = None
                        lo, hi = (lo, mid) if hit else (mid, hi)
                    r.m[:3, 3] += u * lo
                    self._doc_cache = None
                    done += lo
                    done -= self._back_to_joints([r], u, [rid], model)
                    break
                done += h
            return round(done, 2)
        self._snapshot()
        if m is not None:
            r.m = np.asarray(m, float)
        if at is not None:
            r.m[:3, 3] = at
        if rot is not None:
            r.m[:3, :3] = np.asarray(rot, float).reshape(3, 3)
        if by is not None:
            r.m[:3, 3] += np.asarray(by, float)

    def recolor(self, rid: str, color, model: str | None = None):
        if "." in rid and rid.split(".")[0].startswith("p"):
            # a part inside a placed submodel ("p59.p57"): recoloured in that submodel (every copy of it)
            inst, inner = rid.split(".", 1)
            return self.recolor(inner, color, self._model_name(self.find(inst, model).name))
        r = self.find(rid, model)
        self._snapshot()
        r.color = self._color(color)
        self._doc_cache = None

    def new_model(self, name: str, snapshot: bool = True) -> str:
        n = self._model_name(name)
        if snapshot:
            self._snapshot()
        self.models.setdefault(n, Model(n, display=_as_given(name)))
        return n

    def next_step(self, model: str | None = None) -> int:
        mdl = self.model(model)
        return max([r.step for r in mdl.refs], default=0) + 1

    # ------------------------------------------------------------ connectors and seats
    def connectors(self, part_or_id: str, model: str | None = None) -> list[dict]:
        """Connectors of a part (in part space) or of a placed part (world space of its model)."""
        if self._model_name(part_or_id) in self.models and part_or_id not in {r.id for r in self.model(model).refs}:
            # a submodel: every part's connectors, named "p12:c3" as using= takes them (submodel frame)
            sub = self._model_name(part_or_id)
            item = self._item(sub, 16)
            inner = self._inner_ids(sub, item)
            out = []
            for ins, iid in zip(item, inner):
                for row in self.connectors(ins.part):
                    a = np.asarray(row["at"], float)
                    row["at"] = [round(float(v), 2) for v in ins.m[:3, :3] @ a + ins.m[:3, 3]]
                    row["axis"] = [round(float(v), 3) for v in ins.m[:3, :3] @ np.asarray(row["axis"], float)]
                    row["i"] = f"{iid}:c{row['i']}"
                    out.append(row)
            return out
        try:
            r = self.find(part_or_id, model, hint=False)    # (a miss is read below: a part's name, an inner id)
            name, M = r.name, r.m
            if self._model_name(name) in self.models and self._model_name(name) != (self._model_name(model) if model
                                                                                      else self.main):
                # a placed submodel: each inner part's connectors, named as seats(to=...) takes them ("p94.p87:c4")
                mname = self._model_name(model) if model else self.main
                insts, owners = self._parts(mname)          # (only read: kept per state - check() asks 40 times)
                out = []
                for ins, o in zip(insts, owners):
                    if not o.startswith(part_or_id + "."):
                        continue
                    for row in self.connectors(ins.part):
                        a = np.asarray(row["at"], float)
                        row["at"] = [round(float(v), 2) for v in ins.m[:3, :3] @ a + ins.m[:3, 3]]
                        row["axis"] = [round(float(v), 3) for v in ins.m[:3, :3] @ np.asarray(row["axis"], float)]
                        row["i"] = f"{o}:c{row['i']}"
                        out.append(row)
                return out
        except KeyError:
            if "." in part_or_id and part_or_id.split(".")[0].startswith("p"):
                # a part inside a placed submodel, addressed as check() reports it ("p16.4")
                insts, owners = self._parts(self._model_name(model) if model else self.main)
                hit = [k for k, o in enumerate(owners) if o == part_or_id]
                top, _, rest = part_or_id.partition(".")
                if not hit and rest.isdigit():          # older form: the n-th part of the placed submodel
                    under = [k for k, o in enumerate(owners) if o.split(".")[0] == top]
                    hit = under[int(rest):int(rest) + 1]
                if not hit:
                    raise KeyError(f"no part {part_or_id!r}")
                name, M = insts[hit[0]].part, insts[hit[0]].m
            elif re.fullmatch(r"p\d+", part_or_id):
                # an id, but not in this model: say which model has it
                where = [mn for mn, mdl in self.models.items() if any(r_.id == part_or_id for r_ in mdl.refs)]
                if where:
                    raise KeyError(f"{part_or_id} is in {where[0]}: pass model={where[0]!r} (its coordinates are "
                                   f"that model's)")
                raise KeyError(self._now_in_pieces(part_or_id) or f"no part {part_or_id!r} in any model")
            else:
                name, M = self._part_name(part_or_id), np.eye(4)
        d = self.doc()
        out = []
        for k, c in enumerate(self.an.cdb.of(name, d.scope)):
            a = M[:3, :3] @ c.axis
            mid = c.origin + c.axis * (c.s0 + c.total / 2)          # the middle of the connector
            o = M[:3, :3] @ mid + M[:3, 3]
            row = dict(i=k, what=_what(c), at=[round(float(v), 2) for v in o],
                       axis=[round(float(v), 3) for v in a], length=round(c.total, 1), spec=c.describe())
            if c.kind == "cyl" and not c.male and c.capA != c.capB:
                # (the way a hole closed at one end opens, for which side of the part it is said on: a train base's
                # 160 stud holes end 8 above the bottom of its rim and were said on its top as well)
                row["_opens"] = [round(float(v), 3) + 0.0 for v in (-a if c.capB else a)]
            if c.kind == "cyl" and len(c.secs) > 1:
                # what lies where along the axis, from -length/2 (start) to +length/2, e.g. pin | collar | axle
                s0 = -c.total / 2
                parts_ = []
                for sh, r, ln in c.secs:
                    kind = {"A": "axle", "S": "square"}.get(sh, "lock ridge" if sh in ("L_", "_L") else
                                                           ("collar" if r >= 7.5 else ("pin" if r >= 5.5 else "bar")))
                    if not c.male:
                        kind = {"axle": "axle hole", "square": "square hole"}.get(kind, "hole" if r >= 5.5 else kind)
                    parts_.append(f"{kind} {round(s0, 1)}..{round(s0 + ln, 1)}")
                    s0 += ln
                # (a half pin's short end beyond its collar is a stud in all but name: said, or it is not found)
                if c.male and len(c.secs) >= 3:
                    (sh_l, r_l, ln_l), (sh_c, r_c, _) = c.secs[-1], c.secs[-2]
                    if sh_l not in ("A", "S", "L_", "_L") and 5.5 <= r_l <= 6.5 and 3.0 <= ln_l <= 5.0 and r_c >= 7.5:
                        parts_[-1] += " = a stud: plates and bricks go on it"
                    (sh_f, r_f, ln_f), (_, r_c2, _) = c.secs[0], c.secs[1]
                    if sh_f not in ("A", "S", "L_", "_L") and 5.5 <= r_f <= 6.5 and 3.0 <= ln_f <= 5.0 and r_c2 >= 7.5:
                        parts_[0] += " = a stud: plates and bricks go on it"
                row["along_axis"] = parts_
            if c.kind == "cyl" and not c.male and (c.slide or c.capA or c.capB) and c.total >= 8.0:
                # (the ring's joiner 18948 gives its two holes closed and not as holes a shaft slides in: they
                # were listed like through holes, and a 16-long layshaft was planned through two joiners)
                # a hole a shaft slides in, with a closed end (a wheel's hub face behind its axle hole, the wall
                # in the middle of an axle joiner): said, with the side it is open to - "axle hole, length 20"
                # had an 8-long axle put through two wheels, 10 LDU into each hub
                try:
                    shut = self.an.hole_closed(name, d.scope, k)
                except Exception:
                    shut = (False, False)
                if shut[0] != shut[1]:
                    way = a / max(float(np.linalg.norm(a)), 1e-9) * (1.0 if shut[0] else -1.0)
                    row["blind"] = (f"blind: open only toward {[round(float(v), 2) + 0.0 for v in way]} - a shaft goes "
                                    f"in {round(c.total, 1):g} LDU and stops there, it cannot pass through")
            out.append(row)
        return out

    def seats(self, part: str, onto=None, near=None, within=None, using=None, to=None, color=None,
              model: str | None = None, limit: int = 20, collisions: bool = True, holes: bool = False,
              align=None, to_all: bool = False, recent: bool = True, budget: float = 15.0,
              prefer=None, only: bool = False, pair: bool = False) -> list[Seat]:
        """Candidate poses for `part` (a part or submodel name) in `model`.

        onto: id or ids of parts to join; using: connector indices of the new part; to: connector
        refs on the model "p3:2" (part p3, connector 2) or a list of them; near/within: a point and
        radius limiting target connectors - and, with no `prefer`, where the part's middle should be: of
        the seats on those connectors the one that puts it nearest the point comes first.
        """
        if prefer is None and near is not None:
            prefer = [float(v) for v in near]
        mname = self._model_name(model) if model else self.main
        name = self._part_name(part)
        item = self._item(name, self._color(color))
        # one half of a hinge asked for a seat: its hinge is what it is for - the seats that mate it with the
        # other half come before the ones that sit it on studs (a hinge brick's top was offered eight seats
        # on studs and its own base's hinge not at all)
        try:
            f0_ = self.doc().scope.file(name) or self.lib.file(name)
            hinge_half = len(item) == 1 and "hinge" in ((f0_.title if f0_ else "") or "").lower()
        except Exception:
            hinge_half = False

        def off_hinge(st):
            return not any((j[2] if isinstance(j, tuple) else j.get("kind")) != "stud" for j in st.joints)
        assembly, owners = self._instances_of(mname)
        pl = Placer(self.an, self.doc().scope)
        targets = None
        if onto is not None:
            ids = [onto] if isinstance(onto, str) else list(onto)
            targets = {k for k, o in enumerate(owners) if o in ids or o.split(".")[0] in ids}
            if not targets:
                raise KeyError(f"no parts {ids} in {mname}")
        item_conns = None
        if using is not None:
            us = [using] if isinstance(using, (int, str)) else list(using)
            inner = self._inner_ids(name, item)
            item_conns = set()
            for u in us:
                if isinstance(u, str) and ":" in u:
                    # "p12:c3": connector 3 of part p12 inside the submodel being placed
                    pid, ci = u.rsplit(":", 1)
                    ks = [k for k, i_ in enumerate(inner) if i_ == pid]
                    if not ks:
                        raise KeyError(f"no part {pid!r} in {name} (its parts: {', '.join(inner[:12])})")
                    item_conns |= {(k, int(ci.lstrip("c"))) for k in ks}
                elif len(item) > 1:
                    raise ValueError(f"{name} is a submodel: name its connectors as 'p12:c3' (connectors('{name}'))")
                else:
                    item_conns.add((0, int(str(u).lstrip("c"))))
        if to is not None:
            tl = [to] if isinstance(to, str) else list(to)
            sel = []
            for t in tl:
                if ":" not in str(t) or not str(t).rsplit(":", 1)[1].lstrip("c").isdigit():
                    # (a part's id where a connector goes fell over in an unpacking error)
                    raise ValueError(f"to= names connectors as 'p3:c2' (part p3, connector 2): {t!r} is not one - "
                                     f"connectors('{str(t).split(':')[0]}') lists them; onto=[...] takes parts")
                rid, ci = t.rsplit(":", 1)
                ks = [k for k, o in enumerate(owners) if o == rid]
                if not ks:
                    raise KeyError(self._now_in_pieces(rid) or f"no part {rid!r} in {mname}")
                sel.append((ks, int(ci.lstrip("c"))))
            targets = {k for ks, _ in sel for k in ks}
            pl_target_conns = {(k, ci) for ks, ci in sel for k in ks}
        else:
            pl_target_conns = None
        self._near_miss = None
        self._near_what = None
        if near is not None:
            from .connect import world_connectors
            W = world_connectors(assembly, self.an.cdb, self.doc().scope)
            if len(W.O):
                ok = np.ones(len(W.O), bool) if targets is None else np.isin(W.inst, list(targets))
                if ok.any():
                    from .place import near_distance
                    nd_ = near_distance(W, near)
                    self._near_miss = float(nd_[ok].min())
                    # (what stands at near=, for the reply that nothing of the part fits there)
                    lim_ = float(within) if within is not None else 30.0
                    self._near_what = [(f"{owners[int(W.inst[q])]}:c{int(W.idx[q])}", _what(W.conns[q]))
                                       for q in np.argsort(nd_)[:40] if ok[q] and nd_[q] <= lim_][:4]
        # (prefer names a place: every pose is listed first and the free ones nearest that place kept - cutting
        # the list before ordering it by prefer gave a seat two studs off the preferred one, no tie reported)
        post = align is not None or (to_all and (to is not None or using is not None or onto is not None)) \
            or (only and (onto is not None or to is not None)) or pair or prefer is not None
        pref_ = None
        if prefer is not None:
            cs_ = []
            for ins in item:
                f = self.doc().scope.flat(ins.part)
                if f is not None and len(f.tris):
                    lo_, hi_ = f.bbox()
                    cs_.append(ins.m[:3, :3] @ ((lo_ + hi_) / 2) + ins.m[:3, 3])
            pref_ = (np.mean(cs_, 0) if cs_ else np.zeros(3), np.asarray(prefer, float))
        seats = pl.seats(item, assembly, targets=targets, item_conns=item_conns, near=near, within=within, budget=budget,
                         # twins (a symmetric part, or the same shape further along a slide) are merged later:
                         # ask for more, cut to limit after that, so seat k is the same whatever limit is passed
                         limit=3 * limit if not post else 10 ** 6, check_collisions=collisions and not post,
                         target_conns=pl_target_conns, holes=holes, prefer=pref_)
        if to_all and to is not None:
            need = {(k, ci) for ks, ci in sel for k in ks}
            need_ids = {(owners[k].split(".")[0], ci) for k, ci in need}
            seats = [st for st in seats
                     if need_ids <= {(owners[j[1]].split(".")[0], j[5]) for j in st.joints}]
        elif to_all and onto is not None and not isinstance(onto, str) and len(onto) > 1:
            # every part named in onto= is joined (onto= alone takes a seat on any of them)
            want_ = {str(o).split(".")[0] for o in onto}
            seats = [st for st in seats if want_ <= {owners[j[1]].split(".")[0] for j in st.joints}]
        if to_all and using is not None and not isinstance(using, (int, str)) and len(using) > 1:
            # every named connector of the part must join something (two pins of a subassembly both in holes)
            inner_u = self._inner_ids(name, item)
            def uconn(u):
                if isinstance(u, str) and ":" in u:
                    pid, ci = u.rsplit(":", 1)
                    return {(k, int(ci.lstrip("c"))) for k, i_ in enumerate(inner_u) if i_ == pid}
                return {(0, int(str(u).lstrip("c")))}
            wanted = [uconn(u) for u in using]
            seats = [st for st in seats if all(any((j[0], j[4]) in w for j in st.joints) for w in wanted)]
        if pair and to is not None and using is not None:
            # using[i] goes into to[i]: keep the seats that make exactly those pairings
            us_l = [using] if isinstance(using, (int, str)) else list(using)
            inner_ = self._inner_ids(name, item)
            def item_conn(u):
                if isinstance(u, str) and ":" in u:
                    pid, ci = u.rsplit(":", 1)
                    return {(k, int(ci.lstrip("c"))) for k, i_ in enumerate(inner_) if i_ == pid}
                return {(0, int(str(u).lstrip("c")))}
            want = [(item_conn(u), {(k, ci) for k in ks}) for u, (ks, ci) in zip(us_l, sel)]
            def paired(st):
                made = {((j[0], j[4]), (j[1], j[5])) for j in st.joints}
                return all(any((a, b) in made for a in ic for b in tc) for ic, tc in want)
            seats = [st for st in seats if paired(st)]
        self._align_left_none = None
        if align is not None:
            from .place import item_points
            n_al_ = len(seats)
            seats = _aligned(seats, align, item_points(item, self.an, self.doc().scope))
            if n_al_ and not seats:
                # (an axle asked through five round bricks with align= keeping it level: "only 0 seats: candidate
                # poses made no joint" - the seats were there, standing upright; round 37's Star Wars trial)
                self._align_left_none = (n_al_, align)
            pl.keep_turn = True                  # (a seat that turns freely is free as aligned, or not free)
            # ... save where align= holds at every turn of it (align_spin_free): such a seat still looks for
            # its free turn - when few are asked about (to=, or a short list). Thousands of one-stud seats of a
            # bogie under a train base, each turned all the way round, took 15 s an attach
            if sum(1 for st in seats if getattr(st, "align_spin_free", False)) > (200 if to is not None else 40):
                for st in seats:
                    st.align_spin_free = False
        if only and (onto is not None or to is not None):
            # nothing but the parts named - the onto parts, or those the connectors of to= belong to: drop seats
            # that would also join a neighbour. A part that slides in its seat (a pin, an axle) is judged pose by
            # pose where its free stretch is found: as listed it may reach into the next beam, where further out
            # along the same hole it does not (an axle pin for an exhaust tip, to=[one hole of the rear lip]: both
            # seats offered had its other end in the beam behind, only=True changed nothing, and offset= could
            # not bring it out - the stretch with one joint was no part of a seat with two)
            if onto is not None:
                keep = set([onto] if isinstance(onto, str) else onto)
            else:
                keep = {owners[k].split(".")[0] for ks, _ in sel for k in ks}
            inside = lambda o: o in keep or o.split(".")[0] in keep or any(o.startswith(k + ".") for k in keep)
            allowed = {k for k, o in enumerate(owners) if inside(o)}
            pl.only_insts = allowed
            seats = [st for st in seats if (any(j[1] in allowed for j in st.joints) if getattr(st, "free_slide", False)
                                            else all(j[1] in allowed for j in st.joints))]
        tight_ = False              # (the seats were found only as check() judges: < 0.9 LDU in is tight)
        if post:
            if prefer is not None and seats:
                cs_ = []
                for ins in item:
                    f = self.doc().scope.flat(ins.part)
                    if f is not None and len(f.tris):
                        lo_, hi_ = f.bbox()
                        cs_.append(ins.m[:3, :3] @ ((lo_ + hi_) / 2) + ins.m[:3, 3])
                c_ = np.mean(cs_, 0) if cs_ else np.zeros(3)
                p_ = np.asarray(prefer, float)
                seats.sort(key=lambda st: float(np.linalg.norm(st.m[:3, :3] @ c_ + st.m[:3, 3] - p_)))
            if hinge_half:
                seats.sort(key=off_hinge)                # (stable: the seats that mate the hinge first, before the cut)
            if collisions:
                lim_ = limit if prefer is None else 3 * limit
                seats_in_ = seats
                seats = pl.filter_collisions(item, assembly, seats_in_, lim_)
                if not seats and seats_in_ and not getattr(pl, "timed_out", False):
                    # every candidate collides: judged again as check() judges - two parts not joined that are less
                    # than 0.9 LDU into each other are tight, not in each other (a rail depot's brick on three pins
                    # out of a turntable: "all 2 candidate seats collide" where add_part() at the very pose was
                    # clean; round 32). Only then: a stud pushed past a pin hole's counterbore is that little into
                    # it too, and a seat clear of everything comes first
                    kept_ = (pl.last_stats, pl.blocked, getattr(pl, "_ctx", None), getattr(pl, "timed_out", False))
                    pl._tight = True
                    try:
                        seats = pl.filter_collisions(item, assembly, seats_in_, lim_)
                    finally:
                        pl._tight = False
                    if seats:
                        tight_ = True
                    else:
                        pl.last_stats, pl.blocked, pl._ctx, pl.timed_out = kept_
            if prefer is None:
                seats = seats[:limit]
        if recent and seats:
            # among seats making as many joints, prefer those on the parts placed most recently
            order = {r.id: k for k, r in enumerate(self.models[mname].refs)}
            def recency(st):
                ks = [order.get(owners[j[1]].split(".")[0], -1) if isinstance(j, tuple)
                      else order.get(j["to"].split(".")[0], -1) for j in st.joints]
                return max(ks) if ks else -1
            asked = None
            if onto is not None and RANK_ONTO_FIRST:
                asked = set([onto] if isinstance(onto, str) else onto)
            onto_ids_ = ({str(o_).split(".")[0] for o_ in ([onto] if isinstance(onto, str) else onto)}
                         if onto is not None else None)
            # where the part's middle is in its own frame: a part hung under what it joins (studs up into the
            # tubes of a plate above) comes after the same part standing on it - "onto" means on, when both fit
            mids_ = []
            for ins in item:
                f_ = self.doc().scope.flat(ins.part)
                if f_ is not None and len(f_.tris):
                    lo_, hi_ = f_.bbox()
                    mids_.append(ins.m[:3, :3] @ ((lo_ + hi_) / 2) + ins.m[:3, 3])
            mid_ = np.mean(mids_, 0) if mids_ else np.zeros(3)

            def under(st):
                js_ = [j for j in getattr(st, "jobjs", []) if j.axis is not None and abs(float(j.axis[1])) > 0.9
                       and j.kind in ("stud", "pin")]
                if not js_:
                    return False
                cy = float((st.m[:3, :3] @ mid_ + st.m[:3, 3])[1])
                return all(cy > float(j.point[1]) + 0.5 for j in js_)      # +y is down: its middle is below every joint

            pin_axle_ = []

            def turns_only(st):
                # an axle pin: the seat its pin end holds before the one where only its axle end turns in a round
                # hole (of two seats in one hole of a beam, which came first was chance)
                ks_ = [(j[2] if isinstance(j, tuple) else j.get("kind")) for j in st.joints]
                if not ks_ or any(k_ != "axle" for k_ in ks_):
                    return False
                if not pin_axle_:
                    try:
                        pin_axle_.append(len(item) == 1 and any(c_["what"] == "pin + axle" for c_ in self.connectors(part)))
                    except Exception:
                        pin_axle_.append(False)
                return pin_axle_[0]

            def weak(j):
                # a clip on under 3 LDU of a bar's end holds nothing (place.Placer.seats ranks so too: a flag on one
                # of a row of handles end to end, slid until its third clip caught the next one's bar; round 33)
                k_, e_ = (j[2], j[3]) if isinstance(j, tuple) else (j.get("kind"), j.get("engage", 9.0))
                return k_ == "clip" and float(e_) < 3.0

            def upside(st):
                # its top (the studs' side) facing down: of two seats alike on a hinge, the upright one first - a
                # click hinge's half came upside down by default, a fighter's wing built on it found out late
                # (round 37). Only on a hinge: a part clipped to a bar turns about it, and of its two seats the
                # one listed upright can be the one that stands where it collides (a ladder on a chimney's handle
                # went on tilted 38 degrees, at the middle of its free turn, not level at the seat's own angle)
                if not any((j[2] if isinstance(j, tuple) else j.get("kind")) == "hinge" for j in st.joints):
                    return False
                return bool((st.m[:3, :3] @ np.array([0.0, -1.0, 0.0]))[1] > 0.98)

            def made(st):
                # joints by a snap made for the pair (generic snaps: "fixed") - a spring shooter's projectile in its
                # barrel before the same projectile upright in a stud on top of it (round 37)
                return sum(1 for j in st.joints if (j[2] if isinstance(j, tuple) else j.get("kind")) == "fixed")

            # track onto track: end to end by the track's own joint before stacked on its sleepers' studs (a
            # train's designer asked a straight on at the next one's end and got it stacked, 36 stacking seats
            # before the two that join the ends; round 37)
            trk_ = []

            def stacked_track(st):
                if not trk_:
                    try:
                        sc_ = self.doc().scope
                        trk_.append(any(getattr(c_, "group", None) == "traintrk"
                                        for ins_ in item[:4] for c_ in self.an.cdb.of(ins_.part, sc_)))
                    except Exception:
                        trk_.append(False)
                st._stk = bool(trk_[0] and made(st) == 0)          # (read again when prefer= orders the seats)
                return st._stk

            def rank(st):
                tos = [(owners[j[1]] if isinstance(j, tuple) else j["to"]) for j in st.joints]
                tos = [t if asked is not None and t in asked else t.split(".")[0] for t in tos]
                n_good = sum(1 for j in st.joints if not weak(j))
                # a stop or collar pushed into a hole: the pose is wrong though excused; after clean ones
                clash = any(getattr(j, "clash_depth", 0.0) > 0.5 for j in getattr(st, "jobjs", []))
                if hinge_half and not off_hinge(st):
                    st._rk = (99, 0)                     # (before every seat that does not use the hinge)
                    return (-99, 0, -len(tos), clash, under(st), upside(st), -recency(st), -st.engage)
                if asked is None:
                    st._rk = (n_good, 0)
                    # (a seat slid along a bar line off the part asked onto, onto the next one only, is not on it:
                    # a flag asked onto one of a row of handles went to the next; after those that join it)
                    off_ = onto_ids_ is not None and not any(t.split(".")[0] in onto_ids_ for t in tos)
                    # (of seats as good, the one on the parts asked alone before one that joins the next part too -
                    # the flag clipped half on its own handle and half on the next, which was put in later)
                    extra_ = len({t.split(".")[0] for t in tos} - onto_ids_) if onto_ids_ is not None else 0
                    # (a clash before the count of joints: a dish onto a round plate went over on its back, its
                    # stud 6.7 LDU up into the plate's underside - two joints - before resting on the plate's
                    # stud, one; a terrace's designer, round 35)
                    return (off_, clash, stacked_track(st), -n_good, -len(tos), -made(st), turns_only(st), under(st),
                            upside(st), extra_, -recency(st), -st.engage)
                # joints with the parts asked for first; a pose that also joins a part nobody asked for
                # (a pin's far end in the neighbouring beam) comes after the one that does not
                n_on = sum(1 for t, j in zip(tos, st.joints) if t in asked and not weak(j))
                n_extra = len({t for t in tos if t not in asked})
                st._rk = (n_on, n_extra)
                return (n_on == 0, clash, stacked_track(st), -n_on, n_extra, -len(tos), -made(st), turns_only(st),
                        under(st), upside(st), -recency(st), -st.engage)
            seats.sort(key=rank)
        if prefer is not None and seats:
            # among seats making as many joints, the one that puts the part nearest `prefer` first
            pts = []
            for ins in item:
                f = self.doc().scope.flat(ins.part)
                if f is not None and len(f.tris):
                    lo, hi = f.bbox()
                    pts.append(ins.m[:3, :3] @ ((lo + hi) / 2) + ins.m[:3, 3])
            c = np.mean(pts, 0) if pts else np.zeros(3)
            p = np.asarray(prefer, float)
            # same leading keys as the default order (joints with the onto parts, fewest extra parts), then the
            # seats that grip properly before those that barely hold (a half pin's stud end in the hole, its
            # long end in the air, lies nearer a point "above the hole" than the pin pushed home: stage J
            # segment 1 got that one), then distance
            # ... and before all of that, the side of the parts asked onto that `prefer` lies on, along a seat's
            # joint axis: a seat on the other side after every seat on its own (a box asked for under a train's
            # floor, prefer below it, went on top - two more studs held it there; LEGO's bogie plate asked
            # under a base went on top on 24 studs; round 37, a train designer)
            ctr_ = None
            if targets:
                cs_ = []
                for k_ in list(targets)[:400]:
                    ins_ = assembly[k_]
                    f_ = self.doc().scope.flat(ins_.part)
                    if f_ is not None and len(f_.tris):
                        lo_, hi_ = f_.bbox()
                        cs_.append(ins_.m[:3, :3] @ ((lo_ + hi_) / 2) + ins_.m[:3, 3])
                ctr_ = np.mean(cs_, 0) if cs_ else None

            def other_side(st):
                if ctr_ is None or st.axis is None:
                    return False
                a_ = np.asarray(st.axis, float)
                n_ = float(np.linalg.norm(a_))
                if n_ < 1e-9:
                    return False
                want_ = float((p - ctr_) @ a_) / n_
                got_ = float((st.m[:3, :3] @ c + st.m[:3, 3] - ctr_) @ a_) / n_
                return abs(want_) > 1.0 and abs(got_) > 1.0 and (want_ > 0) != (got_ > 0)
            side_ = {id(st): other_side(st) for st in seats}
            e_best = max((st.engage for st in seats if not side_[id(st)]), default=0.0) or \
                max((st.engage for st in seats), default=0.0)
            seats.sort(key=lambda st: (side_[id(st)], getattr(st, "_stk", False), -(getattr(st, "_rk", (len(st.joints), 0))[0]),
                                       getattr(st, "_rk", (0, 0))[1], -len(st.joints), st.engage < 0.6 * e_best,
                                       float(np.linalg.norm(st.m[:3, :3] @ c + st.m[:3, 3] - p))))
        self._asked_parts = ({t.rsplit(":", 1)[0].split(".")[0] for t in tl} if to is not None else
                             {o.split(".")[0] for o in ([onto] if isinstance(onto, str) else onto)} if onto is not None else set())
        self._asked_kinds = {str(item[0].part).lower()} if len(item) == 1 else set()
        self.seats_info = self._why(pl, seats, owners, holes, mname)
        if not seats and str(self.seats_info.get("why", "")).startswith("no connector of the part fits"):
            # (a carrot's top 33183 onto a 4073 round plate: "no connector of the part fits", and the market's
            # designer took the part for one that joins nothing - round 33)
            try:
                kinds_ = {c["what"] for c in self.connectors(item[0].part)} if item else set()
            except Exception:
                kinds_ = set()
            if kinds_ and kinds_ <= {"bar"}:
                self.seats_info["why"] += (" - the part's bar goes into a hollow stud or a hole, not onto a plain "
                                           "stud (4073, 6141, 3024): 85861 (round plate 1 x 1 with an open stud), "
                                           "3062b (round brick 1 x 1), 4589 or 59900 (cones 1 x 1), 4740 (a dish), "
                                           "a clip or a figure's hand")
            elif kinds_ and onto is not None and to is None and using is None:
                # (what each has, side by side: a road sign's clip onto a lamp post 2039 heard only "no connector
                # of the part fits" - the post is no bar; the sets clip 30258 onto bars, a bus depot, round 35)
                try:
                    mine_ = collections.Counter(c["what"] for c in self.connectors(item[0].part))
                    on_ = [onto] if isinstance(onto, str) else list(onto)
                    theirs_ = collections.Counter(c["what"] for o_ in on_ for c in self.connectors(o_, mname))
                    say_ = lambda cn: ", ".join(f"{n} {w}{'s' if n > 1 and not w.endswith('s') else ''}"
                                                for w, n in cn.most_common(6))
                    self.seats_info["why"] += (f" - the part has {say_(mine_)}; {', '.join(on_)} "
                                               f"{'has' if len(on_) == 1 else 'have'} {say_(theirs_) or 'none'}")
                    if "clip" in mine_ and not any(w.startswith("bar") and "hole" not in w for w in theirs_):
                        self.seats_info["why"] += (": a clip goes on a bar - a handle, a bar 30374 or 87994, a "
                                                   "plate or a tile with a bar")
                except Exception:
                    pass
        if seats and tight_:
            self.seats_info["tight"] = ("no seat is clear of every part around it: these go less than 0.9 LDU into "
                                        "one - check() calls that tight, not a collision (a file's rounding)")
        if not seats and to is not None:
            # a named connector nothing of the part fits (a peg where the hole was meant: a beam's crane-arm peg
            # sits in its middle hole, and its number is the lower one)
            try:
                bad = self._to_misfits(item, assembly, tl, sel, holes)
            except Exception:
                bad = ""
            if bad:
                self.seats_info["why"] = bad + ("; " + self.seats_info["why"] if self.seats_info.get("why") else "")
        if not seats and (to is not None or using is not None) and \
                self.seats_info.get("why", "").startswith("no connector of the part fits"):
            # say what the named connectors are, so a pin asked into an axle hole is plain
            bits = []
            if to is not None:
                for t in tl:
                    rid, ci = t.rsplit(":", 1)
                    try:
                        row = next(r_ for r_ in self.connectors(rid, mname) if r_["i"] == int(ci.lstrip("c")))
                        bits.append(f"{t} is {_a(row['what'])}")
                    except Exception:
                        pass
            if item_conns is not None and len(item) == 1:
                rows = {r_["i"]: r_["what"] for r_ in self.connectors(name)}
                bits.append("the part's " + ", ".join(f"c{ci} is {_a(rows.get(ci, '?'))}" for _, ci in sorted(item_conns)))
            if bits:
                self.seats_info["why"] += " (" + "; ".join(bits) + ")"
        if not seats and len(item) == 1:
            seats = self._tyre_seats(item[0], assembly, targets, near, within)
            if seats:
                self.seats_info = dict(note="a tyre: seated around rims (coaxial, centred) by geometry")
            elif getattr(self, "_tyre_blocked", None):
                # it fits a rim but there is no room for it there: said as that, not as "no free connectors"
                rim_k, hits_ = self._tyre_blocked[0]
                # (into a mudguard's arch: how high the sets put it, and the spacer that lifts it - a station's
                # designer was told to slide the rim out, and found the plate by trial, round 32)
                arch_ = ""
                try:
                    for q, _d in sorted(set(hits_), key=lambda x: -x[1]):
                        arch_ = _wheel_arch(self.doc().scope, assembly, q, rim_k, lambda k_: owners[k_],
                                            who=f"the tyre on {owners[rim_k]}")
                        if arch_:
                            break
                except Exception:
                    arch_ = ""
                self.seats_info = dict(why=f"a tyre: it goes round the rim {owners[rim_k]}, but there it runs into " + ", ".join(
                    f"{owners[q]} ({d:.1f} LDU)" for q, d in sorted(set(hits_), key=lambda x: -x[1])[:3]) +
                    (" - " + arch_ if arch_ else
                     " - the wheel wants more room (slide the rim out along its axle), or a tyre less wide or less tall"))
        if not seats and to_all and to is not None and len(sel) >= 2:
            gap = self._spacing_gap(item, assembly, sel, holes)
            if gap:
                self.seats_info["why"] = gap
            if len(tl) >= 2:
                # the holes may belong to parts that turn (a linkage the book closes in this step): say how, for
                # the first pair of targets that is not on one line
                spec = lambda t: t if ":c" in t else t.replace(":", ":c")
                hint = self._closure_hint([spec(t) for t in tl])
                if hint:
                    self.seats_info["close_loop"] = hint
            if len(item) > 1:
                # a subassembly that must reach two places often does so through a part turning inside it (a
                # strut on a pivot): closing that is swing_to's job, not a rigid seat's
                self.seats_info["next"] = (
                    f"no rigid pose joins all of {list(tl)}. If a part inside {name} turns on a pin (a strut on a "
                    f"pivot), attach it by the first target only (to=['{tl[0]}'], using the connector that goes "
                    f"there), then swing_to('<instance>.<strut id>', '<its pivot id>', '{tl[-1]}') turns the strut "
                    f"(and the subassembly on its pin) until it reaches the second; check other_solutions")
        for st in seats:
            st.owners = owners
            _joint_dicts(st)
            for _, _, m_ in st.members:
                m_.owners = owners
                _joint_dicts(m_)
        seats = self._drop_twins(item, seats)[:limit]
        if len(item) > 1:
            inner = self._inner_ids(name, item)
            for st in seats:
                for q in [st] + [m_ for _, _, m_ in st.members]:
                    for j in q.joints:
                        if isinstance(j, dict) and isinstance(j.get("item"), int) and j["item"] < len(inner):
                            j["from"] = inner[j["item"]]
        self._annotate_ends(part, seats)
        asked_ = set()
        if to is not None:
            asked_ |= {t.rsplit(":", 1)[0].split(".")[0] for t in tl}
        elif onto is not None:
            asked_ |= {o.split(".")[0] for o in ([onto] if isinstance(onto, str) else onto)}
        self._asked_parts = asked_
        if collisions and getattr(pl, "blocked", None):
            asked_idx = {k for k, o in enumerate(owners) if o.split(".")[0] in asked_}
            pool = [st for st in pl.blocked if not asked_idx or asked_idx <= {j[1] for j in st.joints} or
                    {owners[j[1]].split(".")[0] for j in st.joints} >= asked_]
            bb = pl.nearly_free(item, assembly, pool, len(seats[0].joints) if seats else 0)
            if bb is not None:
                self._report_blocked(name, item, [bb], owners, mname, seats)
        if collisions and near is not None and getattr(pl, "blocked", None):
            try:
                self._report_nearer_blocked(pl, item, assembly, seats, owners, near)
            except Exception:
                pass
        elif collisions and prefer is not None and getattr(pl, "blocked", None):
            try:
                self._report_prefer_blocked(pl, item, assembly, seats, owners, prefer)
            except Exception:
                pass
        if prefer is not None and near is None and seats and isinstance(getattr(self, "seats_info", None), dict) \
                and "prefer_blocked" not in self.seats_info:
            try:
                self._report_prefer_off(item, seats[0], prefer)
            except Exception:
                pass
        return seats

    def _report_prefer_off(self, item, st, prefer, limit: float = 6.0):
        """The seat taken puts the part's middle further across from `prefer` than `limit` LDU (across its joint's
        axis: how high it sits is not asked) - no seat that joins as much is nearer. A 2 x 2 round tile asked for
        centred on a jumper's one stud went on by a corner of its underside, 14 LDU off, and nothing said so (its
        middle has no hole for a stud; round 37's Architecture trial)."""
        cs_ = []
        for ins in item:
            f = self.doc().scope.flat(ins.part)
            if f is not None and len(f.tris):
                lo_, hi_ = f.bbox()
                cs_.append(ins.m[:3, :3] @ ((lo_ + hi_) / 2) + ins.m[:3, 3])
        if not cs_ or st.axis is None:
            return
        mid = st.m[:3, :3] @ np.mean(cs_, 0) + st.m[:3, 3]
        a = np.asarray(st.axis, float)
        if float(np.linalg.norm(a)) < 1e-9:
            return
        a = a / np.linalg.norm(a)
        # (prefer= is read as where its middle goes, or where the part itself is put - its `at`: a windscreen
        # asked for at the very pose it took is no finding)
        org_ = st.m[:3, :3] @ item[0].m[:3, 3] + st.m[:3, 3] if len(item) == 1 else mid
        off_ = lambda q_: (lambda v_: float(np.linalg.norm(v_ - (v_ @ a) * a)))(q_ - np.asarray(prefer, float))
        across = min(off_(mid), off_(org_))
        if across > limit:
            self.seats_info["prefer_off"] = dict(across=round(across, 1), middle=[round(float(x), 1) for x in mid])

    def _report_prefer_blocked(self, pl, item, assembly, seats, owners, prefer, margin=10.0):
        """`prefer` names where the part is wanted. When the pose that puts its middle nearest that place, joining
        as much as the seat offered, was rejected for a collision and the part goes further off, say so: a car's
        windscreen asked for over its cowl (prefer= at that very pose) went on turned round over the bonnet - the
        driver's helmet 0.9 LDU into the pose asked for - and attach() said nothing of it (round 37)."""
        if not seats:
            return
        cs_ = []
        for ins in item:
            f = self.doc().scope.flat(ins.part)
            if f is not None and len(f.tris):
                lo_, hi_ = f.bbox()
                cs_.append(ins.m[:3, :3] @ ((lo_ + hi_) / 2) + ins.m[:3, 3])
        c_ = np.mean(cs_, 0) if cs_ else np.zeros(3)
        p_ = np.asarray(prefer, float)
        d_ = lambda st: float(np.linalg.norm(st.m[:3, :3] @ c_ + st.m[:3, 3] - p_))
        d_off, n_off = d_(seats[0]), len(seats[0].joints)
        cand = sorted((st for st in pl.blocked if len(st.joints) >= n_off), key=d_)
        ctx = getattr(pl, "_ctx", None) or pl._prepare(item, assembly)
        bb = by = None
        pairs_ = []
        for st in cand[:8]:
            if d_(st) + max(margin, 0.25 * d_off) >= d_off:
                break
            q = copy.copy(st)
            pl._collide(item, assembly, q, ctx, stop_after=3)
            hit = {}
            for c in q.collisions:
                o = owners[c[1]].split(".")[0]
                hit[o] = max(hit.get(o, 0.0), float(c[2]))
            # (a pose that runs into the very part it joins is a wrong pose, not a blocked one)
            if hit and not set(hit) & {owners[j[1]].split(".")[0] for j in st.joints}:
                bb, by = st, hit
                pairs_ = sorted({(int(c[0]), int(c[1])) for c in q.collisions})
                break
        if bb is None:
            return
        by.update(self._depths_of(pl, item, assembly, ctx, bb, pairs_, owners))
        self.seats_info["prefer_blocked"] = dict(
            from_prefer=round(d_(bb), 1), at=[round(float(v), 1) for v in bb.m[:3, 3]], joints=len(bb.joints),
            blocked_by=[dict(part=k, depth=round(d, 1)) for k, d in sorted(by.items(), key=lambda kv: -kv[1])][:4],
            offered_from_prefer=round(d_off, 1))

    def _depths_of(self, pl, item, assembly, ctx, bb, pairs_, owners) -> dict:
        """How deep a blocked pose `bb` goes into each part it hits, as check() measures it (the pairs the search
        found, tested again with larger shrinks) - not the search's mark of a hit: "it collides with p2 (0.2 LDU)"
        was said of a wall standing 5 LDU into a flower (round 32)."""
        deep_ = {}
        try:
            from .collide import DEPTHS, DELTA
            col_ = ctx["col"]
            for ii, j_ in pairs_[:24]:
                c_ = copy.copy(item[ii])
                c_.m = bb.m @ item[ii].m
                oi0 = col_.obj(c_, ctx["ikeys"][ii])[0]
                oj0 = col_.obj(assembly[j_], ctx["akeys"][j_])[0]
                if oi0 is None or oj0 is None or col_.collide_objs(oi0, oj0) is None:
                    continue
                d_ = 2 * DELTA
                for dl in DEPTHS:
                    oi_ = col_.obj(c_, ctx["ikeys"][ii], dl)[0]
                    oj_ = col_.obj(assembly[j_], ctx["akeys"][j_], dl)[0]
                    if oi_ is None or oj_ is None or col_.collide_objs(oi_, oj_) is None:
                        break
                    d_ = 2 * dl
                o_ = owners[j_].split(".")[0]
                deep_[o_] = max(deep_.get(o_, 0.0), d_)
        except Exception:
            pass
        return deep_

    def _report_nearer_blocked(self, pl, item, assembly, seats, owners, near, margin=3.0):
        """`near` names a place. When the pose that joins the connector nearest that place was rejected for a
        collision, and what is offered joins something further off (the other face of the same plate), say so:
        an agent asked for a flower on a stud beside a wall and got it under the base plate, verdict ok."""
        from .connect import world_connectors
        from .place import near_distance
        W = world_connectors(assembly, self.an.cdb, self.doc().scope)
        if not len(W.O):
            return
        dist = near_distance(W, near)
        row = {(int(W.inst[q]), int(W.idx[q])): float(dist[q]) for q in range(len(W.inst))}
        idx_of = {}
        for k, o in enumerate(owners):
            idx_of.setdefault(o, k)

        def d_of(st):
            ds = []
            for j in st.joints:
                if isinstance(j, dict):
                    k = idx_of.get(j.get("to"))
                    ds.append(row.get((k, j.get("to_conn")), 1e9))
                else:
                    ds.append(row.get((int(j[1]), int(j[5])), 1e9))
            return min(ds, default=1e9)
        d_off = min((d_of(st) for st in seats[:12]), default=1e9)
        full = getattr(pl, "_full_keys", set())
        cand = sorted((st for st in pl.blocked if not any((j[1], j[5]) in full for j in st.joints)), key=d_of)
        ctx = getattr(pl, "_ctx", None) or pl._prepare(item, assembly)
        bb = by = None
        pairs_ = []
        for st in cand[:8]:
            if d_of(st) + margin >= d_off:
                break
            q = copy.copy(st)
            pl._collide(item, assembly, q, ctx, stop_after=3)
            hit = {}
            for c in q.collisions:
                o = owners[c[1]].split(".")[0]
                hit[o] = max(hit.get(o, 0.0), float(c[2]))
            # a pose that runs into the very part it joins is a wrong pose, not a blocked one
            if hit and not set(hit) & {owners[j[1]].split(".")[0] for j in st.joints}:
                bb, by = st, hit
                pairs_ = sorted({(int(c[0]), int(c[1])) for c in q.collisions})
                break
        if bb is None:
            return
        # (how deep, as check() measures it - the pairs the search found tested again with larger shrinks - not
        # the search's mark of a hit: "it collides with p2 (0.2 LDU)" was said of a wall standing 5 LDU into a
        # flower; round 32)
        try:
            from .collide import DEPTHS, DELTA
            col_ = ctx["col"]
            deep_ = {}
            for ii, j_ in pairs_[:24]:
                c_ = copy.copy(item[ii])
                c_.m = bb.m @ item[ii].m
                oi0 = col_.obj(c_, ctx["ikeys"][ii])[0]
                oj0 = col_.obj(assembly[j_], ctx["akeys"][j_])[0]
                if oi0 is None or oj0 is None or col_.collide_objs(oi0, oj0) is None:
                    continue
                d_ = 2 * DELTA
                for dl in DEPTHS:
                    oi_ = col_.obj(c_, ctx["ikeys"][ii], dl)[0]
                    oj_ = col_.obj(assembly[j_], ctx["akeys"][j_], dl)[0]
                    if oi_ is None or oj_ is None or col_.collide_objs(oi_, oj_) is None:
                        break
                    d_ = 2 * dl
                o_ = owners[j_].split(".")[0]
                deep_[o_] = max(deep_.get(o_, 0.0), d_)
            by.update(deep_)
        except Exception:
            pass
        self.seats_info["nearer_blocked"] = dict(
            from_near=round(d_of(bb), 1), at=[round(float(v), 1) for v in bb.m[:3, 3]],
            blocked_by=[dict(part=k, depth=round(d, 1)) for k, d in sorted(by.items(), key=lambda kv: -kv[1])][:4],
            offered_from_near=None if d_off > 1e8 else round(d_off, 1))

    def _report_blocked(self, name, item, blocked, owners, mname, seats, tries=6, max_blockers=2):
        """A seat joining more parts than any offered was rejected for collisions with one or two parts: say what
        blocks it - often a part placed wrong earlier, not the new one."""
        best_n = len(seats[0].joints) if seats else 0
        parts_of = lambda st: {(owners[j[1]] if isinstance(j, tuple) else j["to"]).split(".")[0] for j in st.joints}
        # only poses that join every part the call asked for (a pose elsewhere is no lead for this request)
        asked = getattr(self, "_asked_parts", None)
        cands = sorted((st for st in blocked if len(st.joints) > best_n and (not asked or asked <= parts_of(st))),
                       key=lambda st: -len(st.joints))
        for bb in cands[:tries]:
            try:
                rid = self.add(name, self._color(item[0].color) if len(item) == 1 else None, m=bb.m, model=mname)
                v = self.verdict(rid, mname)
            except Exception:
                continue
            finally:
                try:
                    self.undo()
                except Exception:
                    pass
            by = {}
            for c in v.get("collisions", []):
                other = c["b"] if c["a"] == rid or c["a"].startswith(rid + ".") else c["a"]
                by[other.split(".")[0]] = max(by.get(other.split(".")[0], 0.0), float(c.get("depth", 0.0)))
            if by and len(by) <= max_blockers:
                break
        else:
            return
        joins = sorted(parts_of(bb))
        self.seats_info["blocked"] = dict(
            joints=len(bb.joints), joins=joins[:10],
            blocked_by=[dict(part=k, depth=round(d, 1)) for k, d in sorted(by.items(), key=lambda kv: -kv[1])][:6],
            note=(f"a pose joining {len(bb.joints)} connectors ({', '.join(joins[:6])}) - more than any seat offered "
                  f"({best_n}) - collides with {', '.join(sorted(by))}: if one of those is misplaced, fix it first"))

    def _drop_twins(self, item, seats):
        """Seats of a symmetric part that put the same shape in the same place with the same joints."""
        if len(seats) < 2:
            return seats
        pts = []
        for ins in item:
            f = self.doc().scope.flat(ins.part)
            if f is not None and len(f.tris):
                pts.append(f.tris.reshape(-1, 3) @ ins.m[:3, :3].T + ins.m[:3, 3])
        if not pts:
            return seats
        P = np.unique(np.round(np.vstack(pts), 1), axis=0)
        if len(P) > 20000:
            return seats
        seen, out = {}, []
        for st in seats:
            w = P @ st.m[:3, :3].T + st.m[:3, 3]
            ax = getattr(st, "axis", None)
            span = None
            if ax is not None and getattr(st, "free_slide", False):
                c = float((w @ ax).mean())
                w = w - np.outer(np.ones(len(w)), ax) * c          # same shape up to the slide ...
                o0 = float(getattr(st, "offset0", 0.0))
                fr = getattr(st, "free_slides", None) or [st.slide]
                span = [(c + a - o0, c + b - o0) for a, b in fr]     # ... where it can actually slide to
            w = np.round(w * 2).astype(np.int64)
            w = w[np.lexsort(w.T[::-1])]
            js = tuple(sorted((j["to"], j["to_conn"]) if isinstance(j, dict) else (j[1], j[5]) for j in st.joints))
            key = (w.tobytes(), js)
            twin = False
            for other in seen.get(key, []):
                if span is None or other is None or any(a <= d + 0.5 and c_ <= b + 0.5 for a, b in span
                                                        for c_, d in other):
                    twin = True
                    break
            if twin:
                continue
            seen.setdefault(key, []).append(span)
            out.append(st)
        return out

    def _inner_ids(self, name, item) -> list[str]:
        """Ids of a submodel's parts as listed by connectors(submodel): "p12", or "p20.p12" one level down."""
        if len(item) == 1 and not item[0].path:
            return [""]
        order, out = {}, []
        for k, ins in enumerate(item):
            ids = []
            for sub, idx in ins.path:
                if sub not in self.models:
                    ids = [str(k)]
                    break
                if sub not in order:
                    order[sub] = sorted(self.models[sub].refs, key=lambda r_: r_.step)
                ids.append(order[sub][idx].id if idx < len(order[sub]) else str(k))
            out.append(".".join(ids) or str(k))
        return out

    def _joined_conn(self, part, st):
        """The part's connector used by the seat's first joint (single parts only), or None."""
        name = self._part_name(part)
        if not self.doc().is_part(name) or not st.joints:
            return None
        j = st.joints[0]
        ci = j["conn"] if isinstance(j, dict) else j[4]
        conns = self.an.cdb.of(name, self.doc().scope)
        return conns[ci] if 0 <= ci < len(conns) else None

    def _annotate_ends(self, part, seats):
        """Where each end of an asymmetric shaft goes (pin end / axle end / collar end), in world terms."""
        def label(sh, r):
            sh = sh.strip("_")
            return "axle end" if sh == "A" else ("collar end" if r >= 7.5 else ("pin end" if sh in ("R", "L") else
                                                                                   "end"))
        for st in seats:
            c = self._joined_conn(part, st)
            if c is None or c.kind != "cyl" or not c.male or len(c.secs) < 2:
                continue
            la, lb = label(c.secs[0][0], c.secs[0][1]), label(c.secs[-1][0], c.secs[-1][1])
            if la == lb:
                # both ends alike (a long pin): name them by their length from the collar, "1L end" / "2L end"
                s, cs_ = c.s0, None
                for sh, r, ln in c.secs:
                    if r >= 7.5:
                        cs_ = s + ln / 2
                        break
                    s += ln
                if cs_ is None:
                    continue
                d0, d1 = cs_ - c.s0, c.s0 + c.total - cs_
                if abs(d0 - d1) < 4:
                    continue
                la, lb = f"{round(d0 / 20) or 0.5}L end", f"{round(d1 / 20) or 0.5}L end"
                if la == lb:
                    continue
            ends = {}
            for lab, s in ((la, c.s0), (lb, c.s0 + c.total)):
                p = st.m[:3, :3] @ (c.origin + c.axis * s) + st.m[:3, 3]
                ends[lab] = [round(float(v), 1) for v in p]
            st.ends = ends

    def offset_toward(self, part, st, point) -> float | None:
        """The offset along a sliding seat's axis that brings the part's own origin (the `at` of a seat row)
        nearest `point`. It used to be the joined connector's centre: three runs passed the place they wanted
        the part's origin at and got a hub half inserted, a pin 16 LDU out (stages J and K)."""
        ax = getattr(st, "axis", None)
        if ax is None:
            return None
        return float(getattr(st, "offset0", 0.0) + (np.asarray(point, float) - st.m[:3, 3]) @ ax)

    def _tyre_seats(self, tyre, assembly, targets, near=None, within=None) -> list:
        """Tyres have no connectors: put one around each rim (axes lined up, centres together, both ways round)
        where it does not collide."""
        import copy as _copy
        scope = self.doc().scope
        tk = self.an.kind_of(tyre, scope)
        self._tyre_blocked = []                      # rims it fits but cannot go on: (rim, [(what it runs into, depth)])
        if tk.kind != "tyre" or tk.axis is None:
            return []
        out = []
        ta = tk.axis / np.linalg.norm(tk.axis)
        for k, ins in enumerate(assembly):
            if targets is not None and k not in targets:
                continue
            rk = self.an.kind_of(ins, scope)
            if rk.kind != "rim" or rk.axis is None:
                continue
            a = ins.m[:3, :3] @ rk.axis
            a = a / np.linalg.norm(a)
            c = ins.m[:3, :3] @ rk.center + ins.m[:3, 3]
            if near is not None and np.linalg.norm(c - np.asarray(near, float)) > (within or 40.0) + rk.r_out:
                continue
            for sgn in (1.0, -1.0):
                R = _rotation_between(ta, sgn * a)
                M = np.eye(4)
                M[:3, :3] = R
                M[:3, 3] = c - R @ tk.center
                t = _copy.copy(tyre)
                t.m = M
                # (with depths: a tyre that brushes the frame by a fraction of an LDU is on, as the verdict has it)
                rep = self.an.check(list(assembly) + [t], scope, depth=True, subset={len(assembly)}, local=True)
                hit = [cc for cc in rep.collisions if cc.kind == "collision" and len(assembly) in (cc.a, cc.b)]
                if hit:
                    self._tyre_blocked.append((k, [(cc.b if cc.a == len(assembly) else cc.a, float(cc.depth or 0.0))
                                                   for cc in hit]))
                    continue
                if not any(j.kind == "tyre" and {j.a, j.b} == {k, len(assembly)} for j in rep.joints):
                    continue
                st = Seat(M, [(0, k, "tyre", 0.0, -1, -1)], 0.0, [], ())
                out.append(st)
        return out

    def _spacing_gap(self, item, assembly, sel, holes) -> str:
        """For to_all with several targets: are the targets as far apart as the part's matching connectors?"""
        from .connect import world_connectors
        from .place import _CompatCache
        cc = _CompatCache(holes)
        Wt = world_connectors(assembly, self.an.cdb, self.doc().scope)
        Wi = world_connectors(item, self.an.cdb, self.doc().scope)
        tgt = []
        for ks, ci in sel[:2]:
            hit = [k for k in range(len(Wt.inst)) if int(Wt.inst[k]) in ks and int(Wt.idx[k]) == ci]
            if not hit:
                return ""
            tgt.append(hit[0])
        mid = lambda W, k: W.O[k] + W.A[k] * (W.conns[k].s0 + W.conns[k].total / 2)
        D = float(np.linalg.norm(mid(Wt, tgt[0]) - mid(Wt, tgt[1])))
        best = None
        for p in range(len(Wi.conns)):
            if not cc(Wi.conns[p], Wt.conns[tgt[0]]):
                continue
            for q in range(len(Wi.conns)):
                if q != p and cc(Wi.conns[q], Wt.conns[tgt[1]]):
                    dd = float(np.linalg.norm(mid(Wi, p) - mid(Wi, q)))
                    if best is None or abs(dd - D) < abs(best - D):
                        best = dd
        if best is None and any(cc(Wi.conns[p], Wt.conns[tgt[0]]) and cc(Wi.conns[p], Wt.conns[tgt[1]])
                                for p in range(len(Wi.conns))):
            # one shaft of the part would have to go through both: are they on one line?
            a0, a1 = Wt.A[tgt[0]], Wt.A[tgt[1]]
            v = mid(Wt, tgt[1]) - mid(Wt, tgt[0])
            ang = float(np.degrees(np.arccos(min(1.0, abs(float(a0 @ a1))))))
            off = float(np.linalg.norm(v - a0 * (v @ a0)))
            if ang > 2.0 or off > 1.0:
                return (f"the two target connectors are not on one line ({off:.1f} LDU apart across the axis"
                        + (f", axes {ang:.0f} degrees apart" if ang > 2.0 else "") +
                        "): one shaft cannot pass through both")
            # on one line, and further apart along it than the part's shaft is long: a pin asked into a hole
            # and into "the same hole" of a mudguard that was the one at its far end, 240 LDU off, was told
            # "candidate poses made no joint (connectors too short, blocked or occupied)"
            along = abs(float(v @ a0))
            span = max((float(Wi.conns[p].total) for p in range(len(Wi.conns))
                        if cc(Wi.conns[p], Wt.conns[tgt[0]]) and cc(Wi.conns[p], Wt.conns[tgt[1]])), default=0.0)
            between = along - (float(Wt.conns[tgt[0]].total) + float(Wt.conns[tgt[1]].total)) / 2
            if span and between > span - 1.0:
                return (f"the two target connectors are on one line, but {along:.0f} LDU apart along it "
                        f"({between:.0f} LDU of air between them): this part's shaft is {span:.0f} LDU long and "
                        f"cannot be in both - name one of them, or a hole that lies against the first "
                        f"(connectors() gives each one's `at`)")
        if best is None or abs(best - D) <= 1.0:
            return ""
        return (f"the target connectors are {D:.1f} LDU apart, but the part's matching connectors are {best:.1f} "
                f"apart: the model is off somewhere (measure() the targets), or this part does not span them")

    def _to_misfits(self, item, assembly, tl, sel, holes) -> str:
        """Connectors named in to= that no connector of the part fits, and what the part does fit at that place."""
        from .connect import world_connectors
        from .place import _CompatCache
        cc = _CompatCache(holes)
        scope = self.doc().scope
        Wt = world_connectors(assembly, self.an.cdb, scope)
        Wi = world_connectors(item, self.an.cdb, scope)
        mid = lambda W, k: W.O[k] + W.A[k] * (W.conns[k].s0 + W.conns[k].total / 2)
        fits = lambda k: any(cc(Wi.conns[p], Wt.conns[k]) for p in range(len(Wi.conns)))
        notes = []
        for t, (ks, ci) in zip(tl, sel):
            hit = [k for k in range(len(Wt.inst)) if int(Wt.inst[k]) in ks and int(Wt.idx[k]) == ci]
            rid = t.rsplit(":", 1)[0]
            if not hit:
                notes.append(f"{rid} has no connector c{ci} (connectors('{rid}') lists them)")
                continue
            k = hit[0]
            if fits(k):
                continue
            alt = [q for q in range(len(Wt.inst)) if int(Wt.inst[q]) in ks and q != k and fits(q) and
                   float(np.linalg.norm(mid(Wt, q) - mid(Wt, k))) <= 12.0]
            notes.append(f"{rid}:c{ci} is a {_what(Wt.conns[k])}: nothing of this part goes on it" +
                         (f" - at the same place {rid} has c{int(Wt.idx[alt[0]])} ({_what(Wt.conns[alt[0]])}), which it does fit"
                          if alt else ""))
        return "; ".join(notes)

    def _named(self, rid: str, mname: str | None = None) -> str:
        """An id as a refusal names it: with its part and where it stands ("p3182 (3941 at [480, -96, 1020])") -
        a builder read "most often with p3182" and had to look it up (round 33)."""
        try:
            _, r_, F_ = self.locate(rid, mname)
            p_ = (F_ @ np.asarray(r_.m, float))[:3, 3]
            return f"{rid} ({r_.name.lower().removesuffix('.dat')} at [{p_[0]:.0f}, {p_[1]:.0f}, {p_[2]:.0f}])"
        except Exception:
            return str(rid)

    def _why(self, pl, seats, owners, holes, mname=None) -> dict:
        g = getattr(pl, "gen_stats", {})
        f = getattr(pl, "last_stats", {})
        info = dict(g, **{k: v for k, v in f.items() if k != "hot"})
        if getattr(pl, "timed_out", False):
            info["note"] = "search stopped at its time budget: narrow it (onto, to, near, using) for the rest"
        if seats:
            return info
        if not g.get("item_connectors"):
            info["why"] = "the part has no free connectors here"
        elif not g.get("target_connectors"):
            info["why"] = "no target connectors match onto/to/near"
            ft = getattr(pl, "filled_fitting", None) or getattr(pl, "filled_targets", [])
            if ft:
                info["why"] = ("the target connectors are already filled: " + ", ".join(
                    f"{owners[a]}:c{c} by {owners[o] if o >= 0 else '?'}" for a, c, o in ft[:6]) +
                    " (open_connectors(near=...) lists free ones)")
            nd = getattr(self, "_near_miss", None)
            if nd is not None:
                info["why"] += f" (the nearest connector passes {nd:.1f} LDU from near=: widen within, or open_connectors(near=...) lists what is free there)"
        elif g.get("compatible_pairs") == 0 and (getattr(pl, "filled_fitting", None) or []):
            # what it fits is there, and filled: a hand truck's second "wheel" heard "no connector of the part fits"
            # - the one 2496 in its two clips is both its wheels (a post office's designer, round 34)
            ftf = pl.filled_fitting
            by_: dict = {}
            for a, c, o in ftf:
                by_.setdefault(owners[o] if o >= 0 else "?", []).append(f"{owners[a]}:c{c}")
            info["why"] = ("what it fits here is filled already: " + "; ".join(
                f"{', '.join(v_[:4])} by {self._named(k_, mname)}" for k_, v_ in list(by_.items())[:4]))
            many_ = [k_ for k_, v_ in by_.items() if len(v_) > 1 and k_ != "?"]
            info["why"] += (f" - {many_[0]} alone holds {len(by_[many_[0]])} of them (a part with two ends, like a "
                            f"pair of wheels on one axle, goes in both at once)" if many_ else
                            " - what is in them is in the way of anything else put there")
        elif g.get("compatible_pairs") == 0:
            info["why"] = ("no connector of the part fits a target connector" +
                           ("" if holes else "; holes=True also lines up holes with holes (pin added later)"))
            there = getattr(self, "_near_what", None)
            if there:
                # (an excavator's builder asked for a pin at a cross block's axle hole eight times over: "only 0
                # seats", and what the hole was came from connectors(detail=True))
                kinds = {w for _, w in there}
                info["why"] += " - at near= there is " + ", ".join(f"{c} ({w})" for c, w in there)
                if kinds == {"axle hole"}:
                    info["why"] += (": an axle hole takes an axle, or the axle end of an axle pin (43093, 11214), "
                                    "and nothing else - a round pin does not go in")
        elif getattr(self, "_align_left_none", None):
            n_al_, al_ = self._align_left_none
            info["why"] = (f"{n_al_} seat(s) join it, but in none of them does the part stand as align= asks "
                           f"({al_}): align's first direction of each pair is the part's own (its LDraw axes: a "
                           f"Technic axle runs along its own x, a brick's studs point along its own -y) - leave "
                           f"align= out to see how the seats stand")
        elif g.get("poses", 0) and not f.get("candidates"):
            info["why"] = "candidate poses made no joint (connectors too short, blocked or occupied)"
        else:
            hot = f.get("hot")
            nc, nk = f.get("candidates"), f.get("collided")
            some = nk is not None and nc is not None and nk < nc
            info["why"] = (f"the {nk} of {nc} candidate seats checked before the time budget all collide" if some
                           else f"all {nc} candidate seats collide") + \
                (f", most often with {self._named(owners[hot[1]], mname)}" if hot and hot[1] < len(owners) else "")
            asked = getattr(self, "_asked_parts", None) or set()
            ft = getattr(pl, "filled_fitting", None)
            ft = getattr(pl, "filled_targets", []) if ft is None else ft
            if ft:
                # (a hole with a pin in it already: named, where the reply spoke of the asked part's shape)
                info["why"] += (". Filled already: " + ", ".join(
                    f"{owners[a]}:c{c} by {owners[o] if o >= 0 else '?'}" for a, c, o in ft[:6]) +
                    " - what is in a hole is in the way of anything else put there")
                # the same part in it already: a cupboard's second door (a bus depot's lockers, round 35: "Filled
                # already p409:c6", read as a fault - the sets give each 4532 one 4533)
                kinds_ = getattr(self, "_asked_kinds", None) or set()

                def kind_of_(rid):
                    try:
                        return self.locate(rid, mname)[1].name.lower()
                    except Exception:
                        return None
                same_ = sorted({owners[o] for _, _, o in ft if o >= 0 and kind_of_(owners[o]) in kinds_})
                if same_:
                    holders_ = sorted({owners[a] for a, _, o in ft if o >= 0 and owners[o] in same_})
                    k_ = next(iter(kinds_)).removesuffix(".dat")
                    info["why"] += (f" - {', '.join(holders_[:3])} holds a {k_} there already ({', '.join(same_[:3])}): "
                                    f"one is all it takes")
            elif hot and hot[1] < len(owners) and owners[hot[1]].split(".")[0] in asked:
                # every pose its connectors allow runs into the very part it was to join: not made for it
                info["why"] += (f" - the part it was asked onto. Its connectors match in size, but its shape does not "
                                f"fit there: it is most likely made for another part (part_info lists what each "
                                f"connector is; a door, glass or shutter belongs to its own frame)")
        return info

    def attach(self, part: str, color=None, onto=None, seat: int | Seat = 0, step: int | None = None,
               model: str | None = None, note: str = "", offset: float | None = None, angle: float | None = None,
               **kw) -> str:
        """Add `part` at a seat found by seats(...); seat = index into that list or a Seat.
        offset/angle choose among the seat's slide positions and turns (see Seat.slide, Seat.spins)."""
        if isinstance(seat, Seat):
            st = seat.pick(offset, angle)
        else:
            ss = self.seats(part, onto=onto, color=color, model=model, limit=max(int(seat) + 1, 20), **kw)
            if not ss:
                raise ValueError(f"no free seat for {part} with these constraints")
            if int(seat) >= len(ss):
                raise IndexError(f"only {len(ss)} seats")
            st = ss[int(seat)].pick(offset, angle)
            st.owners = getattr(ss[int(seat)], "owners", None)
            _joint_dicts(st)
        return self.add(part, color, m=st.m, step=step, model=model, note=note)

    # ------------------------------------------------------------ checks
    def _axial_overlap(self, ia, ib) -> float | None:
        """Two parts on one shaft line (a bush and a beam on the same axle): how long they overlap along it -
        the penetration depth alone reads a 20-long bush in a 10-long gap as under 1 LDU."""
        scope = self.doc().scope
        ca = [(ia.m[:3, :3] @ c.origin + ia.m[:3, 3], ia.m[:3, :3] @ c.axis) for c in self.an.cdb.of(ia.part, scope)
              if c.kind == "cyl"]
        cb = [(ib.m[:3, :3] @ c.origin + ib.m[:3, 3], ib.m[:3, :3] @ c.axis) for c in self.an.cdb.of(ib.part, scope)
              if c.kind == "cyl"]
        for pa, aa in ca:
            aa = aa / np.linalg.norm(aa)
            for pb, ab in cb:
                if abs(abs(aa @ ab) / np.linalg.norm(ab) - 1) > 1e-3:
                    continue
                d = pb - pa
                if np.linalg.norm(d - aa * (d @ aa)) > 1.0:
                    continue
                spans = []
                for ins in (ia, ib):
                    f = scope.flat(ins.part)
                    if f is None or not len(f.tris):
                        return None
                    v = f.tris.reshape(-1, 3) @ ins.m[:3, :3].T + ins.m[:3, 3]
                    rel = v - pa
                    t_ = rel @ aa
                    rad = np.linalg.norm(rel - np.outer(t_, aa), axis=1)
                    near = t_[rad <= 10.0]
                    if not len(near):
                        return None
                    spans.append((float(near.min()), float(near.max())))
                ov = min(spans[0][1], spans[1][1]) - max(spans[0][0], spans[1][0])
                return round(ov, 1) if ov > 0 else None
        return None

    def check(self, model: str | None = None, depth: bool = True, every: bool = False) -> dict:
        """Joints, collisions, loose pieces and hints of a model. every=True lists all the collisions, not the
        first 40 (what takes the colliding ones out needs them all: a canopy's fifty leaves laid with
        leave_out_colliding kept the overlaps past the 40th)."""
        mname = self._model_name(model) if model else self.main
        d = self.doc()
        insts, owners, rep = self._report(mname, depth)
        ids = lambda k: owners[k] if owners[k] else f"#{k}"
        top = lambda k: ids(k).split(".")[0]
        row = lambda c: dict(a=ids(c.a), b=ids(c.b), parts=[insts[c.a].part, insts[c.b].part], depth=c.depth,
                             at=[round(float(v), 1) for v in c.point], **({"off": c.err} if c.err else {}),
                             **({"why": "stop or collar pushed into the hole"} if c.note == "blocked" else
                                {"why": "moved part turned"} if c.note == "moved part turned" else
                                {"why": c.note} if c.note.startswith(("axle turned", "a shaft through", "a shaft drawn off")) else {}))
        cols = [row(c) for c in rep.collisions if c.kind == "collision"]
        for c_, c in zip(cols, [c for c in rep.collisions if c.kind == "collision"]):
            ov = self._axial_overlap(insts[c.a], insts[c.b]) if c_["depth"] < 3 else None
            if ov is not None and ov > c_["depth"] + 1.0:
                c_["axial_overlap"] = ov            # along their shared shaft: often a part of the wrong length
        mis = [row(c) for c in rep.collisions if c.kind == "misaligned"]
        tight = [row(c) for c in rep.collisions if c.kind == "tight"]
        heads_ = lambda k: [".".join(ids(k).split(".")[:j]) for j in range(1, ids(k).count(".") + 2)]
        whole = collections.Counter(h for p in rep.pieces for k in p for h in heads_(k))

        def named(p):
            # a placed submodel that is in the piece whole goes by its own id; parts of one that is in it only
            # partly by theirs ("p135.p189", a dish inside the placed p135: four loose pieces all read "p135") - and
            # one placed in a placed one by its dotted id: a fire engine parked in a block brought into a seaside
            # town was its 300 parts' ids, and check() and loose_on_purpose() of the town ran to 80 KB (round 34)
            cnt = collections.Counter(h for k in p for h in heads_(k))
            return sorted({next(h for h in heads_(k) if cnt[h] == whole[h]) for k in p})
        pieces = [sorted({top(k) for k in p}) for p in rep.pieces[:1]] + [named(p) for p in rep.pieces[1:]]
        parts_of_piece = {tuple(n_): p for n_, p in zip(pieces[1:], rep.pieces[1:])}
        # a submodel whose parts are all in one piece counts once
        from .analysis import joint_holds
        approx = [dict(a=ids(j.a), b=ids(j.b), kind=j.kind, off=round(j.err, 2),
                       **({"holds": False} if not joint_holds(j) else {})) for j in rep.joints if not j.exact]
        # a stop or collar inside a hole cannot happen: only the shaft fits (the joint region excuses the overlap)
        stops = [dict(a=ids(j.a), b=ids(j.b), depth=round(j.clash_depth, 1)) for j in rep.joints
                 if j.exact and j.clash_depth > 0.5]
        hints = []
        for st_ in stops[:3]:
            hints.append(f"{st_['a']}-{st_['b']}: a stop or collar sits {st_['depth']} LDU inside the hole - slide the "
                         f"shaft back along its axis (or it is the wrong part)")
        loose_j = [a_ for a_ in approx if a_.get("holds") is False]
        for a_ in loose_j[:3]:
            hints.append(f"{a_['a']}-{a_['b']} {a_['kind']} joint is {a_['off']} LDU off: it does not hold")
        order = {r.id: k for k, r in enumerate(self.models[mname].refs)}
        later = lambda a, b: a if order.get(a.split(".")[0], 0) >= order.get(b.split(".")[0], 0) else b
        byid = {ids(k): k for k in range(len(insts))}
        for c in cols[:5]:
            x = later(c["a"], c["b"]).split(".")[0]
            if str(c.get("why", "")).startswith("a shaft drawn off"):
                # (a hinge that is missing, not two parts laid into each other: "overlap 0.9 LDU, use seats()"
                # sent the reader to look for another place for a part that stands where it should, a little off)
                hints.append(f"{c['a']} and {c['b']}: a shaft runs through the other's hole {c.get('off')} LDU off "
                             f"its line, so no joint is made there (drawn off, not misplaced): move one of the two "
                             f"by that much onto the other - snap_part('{x}') does it for a part that is free")
                continue
            why = _blocked_sections(self.an, d.scope, insts[byid[c["a"]]], insts[byid[c["b"]]], c["a"], c["b"])
            gears_ = None if why else self._gears_off(insts, byid[c["a"]], byid[c["b"]], c["a"], c["b"], d.scope)
            stud_ = "" if (why or gears_ or c.get("why")) else _stud_without_hole(
                self.an, d.scope, insts[byid[c["a"]]], insts[byid[c["b"]]], c["a"], c["b"], c["at"])
            arch_ = "" if (why or gears_ or stud_ or c.get("why")) else _wheel_arch(
                d.scope, insts, byid[c["a"]], byid[c["b"]], ids)
            if arch_:
                c["why"] = arch_
                if arch_ not in hints:
                    hints.append(arch_)
            elif stud_:
                c["why"] = stud_
                hints.append(stud_)
            elif why:
                c["why"] = why
                hints.append(f"{why}: turn it end for end or slide it along the axis")
            elif gears_:
                # (a bevel put 15 LDU from the crossing of the two axles "collides with p205": by how much it
                # is off the place where the two mesh was in gear_places' reply alone)
                c["gears"] = gears_
                hints.append(f"{c['a']} and {c['b']} are gears that run into each other: {gears_}")
            else:
                hints.append(f"{c['a']} and {c['b']} overlap {c['depth']} LDU: snap_part('{x}') moves {x} to the "
                             f"nearest free seat, or remove it and use seats()")
        for c in mis[:3]:
            x = later(c["a"], c["b"]).split(".")[0]
            if str(c.get("why", "")).startswith("axle turned"):
                # (the turn of an axle in its cross hole: the axle is what gives - with what rides on it)
                rod = next((p_ for p_ in (c["a"], c["b"]) if _is_rod(self, p_)), c["a"]).split(".")[0]
                hints.append(f"{c['a']}-{c['b']}: the axle's cross and the hole's stand at different turns: "
                             f"snap_part('{rod}') turns the axle (with the bushes and gears that ride on it) to fit")
            elif c.get("why"):
                hints.append(f"{c['a']}-{c['b']}: a stop or collar is pushed into the hole (only the shaft fits): "
                             f"slide {x} back along its axis, or snap_part('{x}')")
            else:
                hints.append(f"{c['a']}-{c['b']} joint is {c.get('off', '?')} LDU off: snap_part('{x}')")
        nturn = sum(1 for c in rep.collisions if c.note == "moved part turned")
        if nturn:
            found, _ = self._turned_flagged(mname, rep)
            names = sorted({r.name for r in found.values()})
            ex = [rid for _, rid in sorted(found)][:6]
            hints.insert(0, f"{len(found)} parts ({', '.join(ex)}{'...' if len(found) > 6 else ''}: "
                            f"{', '.join(names)}) have numbers LDraw has since moved with a turn; this file places "
                            f"them as the new part unturned (at least {nturn} collisions go away): fix_moved_parts()")
        iso_name = lambda k: top(k) if whole[top(k)] <= 1 else ids(k)
        iso = sorted({iso_name(k) for k in rep.isolated})
        # what hangs on a string (add_string) is held by it: a hook on its rope is no loose piece
        on_strings = []
        try:
            mdl_ = self.models[mname]
            self._poses(mdl_)
            for nm_, st_ in getattr(mdl_, "strings", {}).items():
                load_ = st_["path"][-1].split(":")[0]
                drum_ = st_["path"][0].split(":")[0]
                for p_ in pieces[1:]:
                    if load_ in p_ and drum_ not in p_ and not any(o_["parts"] == p_ for o_ in on_strings):
                        on_strings.append(dict(string=nm_, parts=p_))
        except Exception:
            on_strings = []
        if on_strings:
            hung_ = [o_["parts"] for o_ in on_strings]
            pieces = [p_ for p_ in pieces if p_ not in hung_]
            iso = [i_ for i_ in iso if not any(i_ in p_ for p_ in hung_)]
        # what the designer marked as meant to lie loose (loose_on_purpose: a tram on its rails, a car parked, a
        # roof that lifts off): no loose piece, said apart - the main piece is the biggest of the rest
        on_purpose = []
        try:
            ok_ = self._loose_marks(mname)
        except Exception:
            ok_ = {}
        if ok_ and len(pieces) > 1:
            meant_ = lambda i_: any(i_ == j_ or i_.startswith(j_ + ".") for j_ in ok_)

            # a placed submodel marked whole (a fire engine parked in the street) is meant as the one piece it is
            # built as: a part of it that is loose inside it is no part of that. A plate in a fire engine's cab
            # joined to nothing once its back wall moved was passed over in the street's check(), the engine
            # being marked (round 37's City trial). Of the pieces wholly in such a submodel, its largest is meant
            sub_marks_ = [j_ for j_ in ok_ if any(i_.startswith(j_ + ".") for p_ in pieces for i_ in p_)]
            size_ = {tuple(n_): len(p_) for n_, p_ in parts_of_piece.items()}
            if pieces and rep.pieces:
                size_.setdefault(tuple(pieces[0]), len(rep.pieces[0]))
            stray_ = set()
            for j_ in sub_marks_:
                in_ = [p_ for p_ in pieces if p_ and all(i_ == j_ or i_.startswith(j_ + ".") for i_ in p_) and
                       not any(i_ != j_ and (i_ in ok_ or any(i_.startswith(k_ + ".") for k_ in ok_ if k_ != j_ and
                                                              k_.startswith(j_ + "."))) for i_ in p_)]
                if len(in_) > 1:
                    sz_ = lambda p_: size_.get(tuple(p_), len(p_))
                    big_ = max(in_, key=sz_)
                    # (only beside a piece built of several parts, and far smaller than it: a submodel of flags,
                    # each a part of its own, is marked whole as they are - bunting(); two cars in one submodel
                    # parked are two pieces as meant)
                    if sz_(big_) >= 2:
                        stray_ |= {tuple(p_) for p_ in in_ if p_ is not big_ and
                                   sz_(p_) < sz_(big_) and sz_(p_) <= max(2, 0.2 * sz_(big_))}

            def is_meant(p_):
                # (every part marked, or the most of it: _meant_loose)
                if not p_:
                    return False
                if tuple(p_) in stray_:
                    return False
                if all(meant_(i_) for i_ in p_):
                    return True
                if not any(meant_(i_) for i_ in p_):
                    return False
                return self._meant_loose(parts_of_piece.get(tuple(p_)) or [], insts, owners, meant_)

            marked_ = [p_ for p_ in pieces if is_meant(p_)]
            rest_ = [p_ for p_ in pieces if not is_meant(p_)]
            if marked_ and rest_:
                pieces = rest_
                on_purpose = [dict(parts=p_[:12], n=len(p_),
                                   why=next((ok_[j_] for j_ in ok_ if any(i_ == j_ or i_.startswith(j_ + ".") for i_ in p_)), ""))
                              for p_ in marked_]
                iso = [i_ for i_ in iso if not any(i_ in p_ for p_ in marked_) and
                       (not meant_(i_) or any(i_ in p_ for p_ in pieces))]
        # pieces each built on a base of their own that lies on the table - baseplates laid side by side, as a
        # town's layout or modular buildings stand: no loose piece, said apart (a campus's planner laid 15 plates
        # over the seams of 38 baseplates to make "the model is in 18 pieces" one, round 35)
        on_table = []
        if len(pieces) > 1:
            try:
                own_ = self._on_their_own_bases(mname, rep)
            except Exception:
                own_ = set()
            if own_:
                names_ = [named(rep.pieces[i_]) if i_ else sorted({top(k) for k in rep.pieces[0]}) for i_ in own_]
                on_table = [p_ for p_ in pieces[1:] if p_ in names_]
                pieces = pieces[:1] + [p_ for p_ in pieces[1:] if p_ not in names_]
                iso = [i_ for i_ in iso if not any(i_ in p_ for p_ in on_table)]
        floats_ = []
        if 2 <= len(pieces) <= 40:
            try:
                idx_ = {tuple(named(p_) if i_ else sorted({top(k) for k in p_})): p_ for i_, p_ in enumerate(rep.pieces)}
                floats_ = self._floats_over(mname, [idx_.get(tuple(p_)) for p_ in pieces], ids)
            except Exception:
                floats_ = []
            for f_ in floats_[:3]:
                hints.append(f"{f_['parts']} parts ({', '.join(f_['piece'][:3])}{' ...' if f_['parts'] > 3 else ''}) "
                             f"stand {f_['gap_ldu']:g} LDU over {f_['over']}'s top and join nothing under them - "
                             f"move_part('{f_['its_part']}', by=[0, {f_['gap_ldu']:g}, 0], piece=True) sets them on it, "
                             f"by {f_['gap_ldu'] + 4:g} onto its studs")
        if iso:
            hints.append(f"joined to nothing: {', '.join(iso[:6])} - snap_part(id) or move_part(id, by=[0,200,0], "
                         f"until_contact=True) to rest it on what is below")
        # what the file had already (the set a model is rebuilt from, the model as it was opened) apart from
        # what is new: the same two parts standing to each other as a faulty pair of the file does; a loose
        # piece at least half of whose parts were loose there
        since = {}
        try:
            got = self._there_already(mname) if depth and (cols or mis or stops or len(pieces) > 1) else None
        except Exception:
            got = None
        if got is not None:
            label, old, was = got
            for rows_ in (cols, mis, stops):
                for r_ in rows_:
                    if (r_["a"], r_["b"]) in old:
                        r_["already_there"] = True
                rows_.sort(key=lambda r_: bool(r_.get("already_there")))            # (the new ones first)
            old_pieces = []
            for p in rep.pieces[1:]:
                own_ = [owners[k] for k in p if owners[k]]
                if own_ and 2 * sum(1 for o in own_ if o in was) >= len(own_):
                    old_pieces.append(named(p))
            old_loose = [p for p in pieces[1:] if p in old_pieces]
            pieces = pieces[:1] + [p for p in pieces[1:] if p not in old_loose] + old_loose
            n_old = lambda rows_: sum(1 for r_ in rows_ if r_.get("already_there"))
            since = dict(compared_with=label,
                         new=dict(collisions=len(cols) - n_old(cols), misaligned=len(mis) - n_old(mis),
                                  stops_in_holes=len(stops) - n_old(stops),
                                  loose_pieces=len(pieces) - 1 - len(old_loose)),
                         already_there=dict(collisions=n_old(cols), misaligned=n_old(mis), stops_in_holes=n_old(stops),
                                            loose_pieces=len(old_loose)))
            if old_loose:
                since["loose_already_there"] = old_loose[:20]
            old_iso = [i_ for i_ in iso if i_ in {iso_name(k) for k in rep.isolated if owners[k] in was}]
            if old_iso:
                since["isolated_already_there"] = old_iso[:40]
        try:
            stk_ = self._sticker_faults(mname, insts, owners)
        except Exception:
            stk_ = None
        n_parts = len([i for i in insts if i.role in ("part", "chain")])
        if any(i.role == "flex" for i in insts):
            # (as bom() counts them: a bent hose, a flexible axle, a string of flags is the one part it stands for -
            # a campus's planner read 5,692 parts here and 5,700 in bom(): its eight strings of bunting, round 35)
            try:
                lots_ = self._lots(placed_only=True, model=None if mname == self.main else mname)
                n_parts = sum(n_ for (p_, _), n_ in lots_.items() if not str(p_).startswith("sticker-"))
            except Exception:
                pass
        return dict(parts=n_parts,
                    joints=len(rep.joints), collisions=cols if every else cols[:40], n_collisions=len(cols),
                    hints=hints,
                    misaligned=mis[:20], tight=tight[:20], approximate_joints=approx[:20],
                    pieces=len(pieces), loose=[p for p in pieces[1:]][:20],
                    **({"floats_over": floats_[:6]} if floats_ else {}),
                    isolated=iso[:40], **since,
                    **({"on_strings": [dict(o_, parts=o_["parts"][:12]) for o_ in on_strings]} if on_strings else {}),
                    **({"loose_on_purpose": on_purpose[:20]} if on_purpose else {}),
                    **({"on_the_table": dict(
                        pieces=len(on_table), each=[p_[:6] + ([f"+{len(p_) - 6}"] if len(p_) > 6 else [])
                                                    for p_ in on_table[:20]],
                        what="pieces each built on a base of its own (a baseplate, a big plate) lying on the table "
                             "beside the rest - as a town's baseplates or modular buildings stand side by side: "
                             "not loose")} if on_table else {}),
                    **({"stops_in_holes": stops[:20]} if stops else {}),
                    **({"stickers": stk_} if stk_ else {}),
                    ok=not cols and not mis and not stops and len(pieces) <= 1)

    def _floats_over(self, mname: str, pieces, ids) -> list:
        """Which piece stands a little over another and joins nothing under it (pieces: each a list of instance
        indices, the model's main piece first). A tower of 200 parts built one plate too high over its base was
        read in check() as "the base is loose" - the base being the smaller piece (an Architecture model's
        builder, round 37). Each: the piece (its ids), how many parts, the part of the other piece under it
        (`over`), its own part over that (`its_part`) and the gap between that one's underside and the other's
        top (its studs' tops), up to 30 LDU."""
        _, _, lo, hi = self._boxes(mname)
        ok = np.isfinite(lo).all(1) & np.isfinite(hi).all(1)
        out = []
        boxes = []
        for p_ in pieces:
            ks = np.array([k for k in (p_ or []) if k < len(ok) and ok[k]], int)
            boxes.append((ks, lo[ks].min(0) if len(ks) else None, hi[ks].max(0) if len(ks) else None))
        for a, (ka, la, ha) in enumerate(boxes):
            if la is None:
                continue
            bottom = float(ha[1])                                   # (y is down: the piece's lowest point)
            low_a = ka[hi[ka, 1] >= bottom - 30.0]
            best = None
            for b, (kb, lb, hb) in enumerate(boxes):
                if b == a or lb is None or float(hb[1]) <= bottom + 0.5:
                    continue
                if la[0] >= hb[0] - 2 or ha[0] <= lb[0] + 2 or la[2] >= hb[2] - 2 or ha[2] <= lb[2] + 2:
                    continue
                kb_ = kb[(lo[kb, 1] >= bottom - 4.0) & (lo[kb, 1] <= bottom + 30.0) & (lo[kb, 0] < ha[0] - 2) &
                         (hi[kb, 0] > la[0] + 2) & (lo[kb, 2] < ha[2] - 2) & (hi[kb, 2] > la[2] + 2)]
                la_ = low_a[(lo[low_a, 0] < hb[0] - 2) & (hi[low_a, 0] > lb[0] + 2) & (lo[low_a, 2] < hb[2] - 2) &
                            (hi[low_a, 2] > lb[2] + 2)]
                if not len(kb_) or not len(la_):
                    continue
                # (in rows of a few million pairs at most: a campus's ground storey is 100,000 parts)
                g_best, stands = None, False
                step_ = max(1, int(4e6 // len(kb_)))
                B_lo, B_hi = lo[kb_][None], hi[kb_][None]
                for r0 in range(0, len(la_), step_):
                    rows_ = la_[r0:r0 + step_]
                    A_lo, A_hi = lo[rows_][:, None], hi[rows_][:, None]
                    over = ((A_lo[..., 0] < B_hi[..., 0] - 2) & (A_hi[..., 0] > B_lo[..., 0] + 2) &
                            (A_lo[..., 2] < B_hi[..., 2] - 2) & (A_hi[..., 2] > B_lo[..., 2] + 2))
                    gap = B_lo[..., 1] - A_hi[..., 1]
                    if (over & (gap <= 0.5)).any():
                        stands = True                              # (it stands on that piece somewhere: no float)
                        break
                    good = over & (gap <= 30.0)
                    if good.any():
                        i_, j_ = np.unravel_index(np.where(good, gap, np.inf).argmin(), gap.shape)
                        if g_best is None or float(gap[i_, j_]) < g_best[0]:
                            g_best = (float(gap[i_, j_]), int(rows_[i_]), int(kb_[j_]))
                if stands or g_best is None:
                    continue
                if best is None or g_best[0] < best[0]:
                    best = (g_best[0], g_best[1], g_best[2], b)
            if best is not None and self._reaches_into(lo, hi, ok, ka, low_a, la, ha, bottom):
                best = None
            if best is not None:
                g_, ka_, kb1, b = best
                tops_ = sorted({ids(k).split(".")[0] for k in ka})
                out.append(dict(piece=tops_[:8], parts=len(ka), over=ids(kb1).split(".")[0],
                                its_part=ids(ka_).split(".")[0], gap_ldu=round(g_, 1)))
        return out

    @staticmethod
    def _reaches_into(lo, hi, ok, ka, low_a, la, ha, bottom) -> bool:
        """Whether a piece's lowest parts reach down into a part of another piece that goes on below them - a train's
        wheels between the rails, their flanges 8-9 LDU under the rails' tops: it stands in that, not over what is
        under it (an old tram stop's tram was said to stand 11 LDU over the baseplate under its track, and moving it
        down 11 would have driven it into the rails; round 37's same-answers run). By boxes."""
        mine_ = np.zeros(len(ok), bool)
        mine_[ka] = True
        kx_ = np.nonzero(ok & ~mine_ & (lo[:, 1] < bottom - 4.0) & (hi[:, 1] > bottom + 0.5) &
                         (lo[:, 0] < ha[0] - 2) & (hi[:, 0] > la[0] + 2) & (lo[:, 2] < ha[2] - 2) &
                         (hi[:, 2] > la[2] + 2))[0]
        if not len(kx_) or not len(low_a):
            return False
        X_lo, X_hi = lo[kx_][None], hi[kx_][None]
        step_ = max(1, int(4e6 // len(kx_)))
        for r0 in range(0, len(low_a), step_):
            rows_ = low_a[r0:r0 + step_]
            A_lo, A_hi = lo[rows_][:, None], hi[rows_][:, None]
            if ((A_lo[..., 0] < X_hi[..., 0] - 2) & (A_hi[..., 0] > X_lo[..., 0] + 2) &
                    (A_lo[..., 2] < X_hi[..., 2] - 2) & (A_hi[..., 2] > X_lo[..., 2] + 2) &
                    (A_lo[..., 1] < X_hi[..., 1] - 0.5) & (A_hi[..., 1] > X_lo[..., 1] + 0.5)).any():
                return True
        return False

    def _on_their_own_bases(self, mname: str, rep) -> set:
        """The pieces of rep.pieces (by index) built on a base of their own that lies on the table: a part at least
        8 x 8 studs across and no more than a plate high whose underside is the model's lowest - a baseplate, a road
        plate, a big plate. Baseplates laid side by side stand so: a town's layout, modular buildings, a campus's
        38 baseplates and its eight blocks, each on its own."""
        _, _, lo, hi = self._boxes(mname)
        ok = np.isfinite(lo).all(1) & np.isfinite(hi).all(1)
        if not ok.any():
            return set()
        table = float(hi[ok, 1].max())                    # (y is down: the model's lowest point)
        size = hi - lo
        base = ok & (hi[:, 1] >= table - 0.5) & (size[:, 0] >= 159.0) & (size[:, 2] >= 159.0) & (size[:, 1] <= 12.5)
        if not base.any():
            return set()
        return {i for i, p in enumerate(rep.pieces) if any(bool(base[k]) for k in p if k < len(base))}

    def _sticker_faults(self, mname: str, insts, owners) -> dict | None:
        """The stickers of a model that cannot be seen or are on nothing: `covered` - a part stands on it (a
        brick put on a stickered tile, a wall built over a sign); `on_nothing` - no part right behind it (its part
        moved away without it, or it was put in the air). None when every sticker is fine."""
        from . import stickers as _stk
        from .collide import Collider
        ks = [k for k, i in enumerate(insts) if i.role == "sticker"]
        if not ks:
            return None
        scope = self.doc().scope
        flat_of = lambda ins: scope.flat(ins.part)
        keyf = lambda ins: scope.key(ins.part)
        col = Collider(flat_of, self.an.cache)
        bx = _stk.boxes(insts, flat_of)
        covered, nothing, partly = {}, [], {}
        for k in ks:
            f = flat_of(insts[k])
            if f is None or not len(f.tris):
                continue
            bend = self._bend(insts[k].part)
            M = np.asarray(insts[k].m, float).copy()
            if bend:
                w, h = bend["w"], bend["h"]                  # (its back's middle at its origin)
            else:
                lo, hi = f.bbox()
                w, h = float(hi[0] - lo[0]), float(hi[2] - lo[2])
                M[:3, 3] = M[:3, :3] @ np.array([(lo[0] + hi[0]) / 2, float(hi[1]), (lo[2] + hi[2]) / 2]) + M[:3, 3]
            c = _stk.carrier(insts, flat_of, col, k, keyf=keyf, bx=bx, bend=bend)
            if c is None:
                nothing.append(owners[k])
                continue
            hits = _stk.covering(insts, flat_of, col, M, w, h, {k}, keyf=keyf, bx=bx, carrier=c, bend=bend)
            if hits:
                # (a row each, the part it is on named: by the sticker's id alone a tram stop's designer took it for
                # the part's and stuck a new one on the wrong brick - round 30)
                row = dict(sticker=owners[k], on=owners[c], covered_by=sorted({owners[j] for j in hits})[:4])
                if not bend:
                    # how much of it: a tile along a blade sign's edge hides a sliver of its margin - nothing said -,
                    # a ledge at a wall's foot the lower third of a sign (round 33's cinema: both "cannot be seen")
                    share, reach, d = _stk.covered_share(insts, flat_of, col, M, w, h, hits, carrier=c, keyf=keyf)
                    if reach <= _stk.EDGE_ONLY:
                        continue
                    if share < 0.6:
                        partly[owners[k]] = dict(row, hidden_share=round(share, 2), hidden=_stk.where_word(d),
                                                 reaches_in_ldu=round(reach, 1))
                        continue
                covered[owners[k]] = row
        if not covered and not nothing and not partly:
            return None
        out = {}
        if covered:
            out["covered"] = list(covered.values())[:20]
            out["hint"] = ("a part stands on these stickers (`sticker`: the sticker's id, `on`: the part it is on, "
                           "`covered_by`: what stands on it): they cannot be seen (or the part does not fit over "
                           "them) - move the sticker (remove_part it, sticker() again on another face or at=), or "
                           "the part")
        if partly:
            out["partly_covered"] = list(partly.values())[:20]
            out["hint"] = ((out["hint"] + " " if out.get("hint") else "") +
                           "partly_covered: a part stands in front of part of these stickers (`hidden_share`: how "
                           "much of each, `hidden`: which part of it, `reaches_in_ldu`: how far in from its edge) - "
                           "what is printed there is hidden: a smaller sticker (size=) clear of it, at= further "
                           "from it, or the part moved")
        if nothing:
            out["on_nothing"] = nothing[:20]
            out.setdefault("hint", "")
            out["hint"] = (out["hint"] + " " if out["hint"] else "") + \
                "on_nothing: no part right behind them - put them on a part with sticker(on=...)"
        return out

    def joints_between(self, a: str, b: str, model: str | None = None) -> list:
        mname = self._model_name(model) if model else self.main
        insts, owners = self._instances_of(mname)
        from .connect import find_joints
        js, _ = find_joints(insts, self.an.cdb, self.doc().scope,
                            skip=lambda i: i.role not in ("part", "chain"))
        top = lambda k: owners[k].split(".")[0]
        # a dotted id ("p30.p29", a part inside a placed submodel) names that part; a plain one a whole instance
        is_ = lambda k, x: owners[k] == x if "." in x else top(k) == x
        return [j for j in js if (is_(j.a, a) and is_(j.b, b)) or (is_(j.a, b) and is_(j.b, a))], js, insts, owners

    def turn(self, rid: str, about: str, angle: float, model: str | None = None, until_contact: bool = False,
             step_deg: float = 2.0, toward=None) -> dict:
        if "." in rid:
            # a part inside a placed submodel, like "p40.p8": turn it in that submodel
            inst, inner = rid.split(".", 1)
            ref = self.find(inst, model)
            sub = self._model_name(ref.name)
            about = about.split(".", 1)[1] if about.startswith(inst + ".") else about
            Mi = ref.m.copy()
            # toward is a world direction: into the submodel's own frame; the axis and point reported back in
            # world terms (they were the submodel's)
            tw = None if toward is None else (Mi[:3, :3].T @ np.asarray(toward, float))
            out = self.turn(inner, about, angle, sub, until_contact, step_deg, tw)
            if "axis" in out:
                out["axis"] = [round(float(x), 3) for x in Mi[:3, :3] @ np.asarray(out["axis"], float)]
            if "point" in out:
                out["point"] = [round(float(x), 2) for x in Mi[:3, :3] @ np.asarray(out["point"], float) + Mi[:3, 3]]
            out["moved"] = [f"{inst}.{x}" for x in out.get("moved", [])]
            return out
        """Turn part `rid` - and everything joined to it on its side - about its joint with `about`.
        Positive angles turn counter-clockwise about the joint axis, which is reported; give `toward`
        (a world direction, e.g. [0, -1, 0]) to make positive angles turn about that direction instead.
        until_contact: turn in small steps toward `angle` and stop just before the first collision."""
        mname = self._model_name(model) if model else self.main
        axis, point, side = self._turn_side(rid, about, model)
        if toward is not None and getattr(self, "_turn_is_ball", False) and float(np.linalg.norm(toward)) > 1e-9:
            axis = np.asarray(toward, float) / float(np.linalg.norm(toward))      # a ball: about the axis asked for
        elif toward is not None and float(np.dot(axis, toward)) < 0:
            axis = -axis
        refs = [r for r in self.models[mname].refs if r.id in side]

        def apply(deg):
            R = _rot_axis(axis, np.radians(deg))
            for r in refs:
                m = r.m.copy()
                m[:3, :3] = R @ m[:3, :3]
                m[:3, 3] = R @ (m[:3, 3] - point) + point
                r.m = m
            self._doc_cache = None

        self._snapshot()
        unplanted = list(getattr(self, "_unplanted", []) or [])
        foot0 = None
        if unplanted:
            r0_ = next(r for r in refs if r.id == rid)
            foot0 = r0_.m[:3, :3] @ np.array([0.0, 28.0, 0.0]) + r0_.m[:3, 3]

        def legs_said(out_):
            # which way the leg swung, by the figure's front (its hips' -z), and the studs its foot left
            if unplanted:
                r1_ = next(r for r in refs if r.id == rid)
                hip_ = self.find(about, model)
                d_ = (r1_.m[:3, :3] @ np.array([0.0, 28.0, 0.0]) + r1_.m[:3, 3]) - foot0
                front_ = np.asarray(hip_.m, float)[:3, :3] @ np.array([0.0, 0.0, -1.0])
                out_["off_its_stud"] = dict(
                    left=unplanted, swung="forward" if float(d_ @ front_) > 0 else "back",
                    what="its foot stood on these: it came off them as the leg swung - the figure stands on its "
                         "other foot (a leg standing on a stud turned with the ground, and the ground round it)")
            return out_
        if not until_contact:
            apply(angle)
            v = self.verdict(sorted(side), model, scene=True)
            return legs_said(dict(turned=float(angle), axis=[round(float(x), 3) for x in axis],
                                  point=[round(float(x), 2) for x in point], moved=sorted(side), verdict=v))
        done = 0.0
        sgn = 1 if angle >= 0 else -1
        touched = []
        # (only a part outside what turns stops it, and not one it is in already: as a move until_contact)
        before_ = self._hits_across(sorted(side), model)
        while abs(done) < abs(angle) - 1e-9:
            d = sgn * min(step_deg, abs(angle) - abs(done))
            apply(d)
            v = dict(collisions=[dict(a=a_, b=b_) for a_, b_ in sorted(self._hits_across(sorted(side), model) - before_)])
            if v["collisions"]:
                # what it ran into (a turn that stopped after a degree without saying why cost a repair run a
                # check() to find out)
                for c_ in v["collisions"][:4]:
                    o_ = c_["b"] if (c_["a"] in side or c_["a"].split(".")[0] in side) else c_["a"]
                    if o_ not in touched:
                        touched.append(o_)
                apply(-d)
                # close in on the contact within this last step (to 0.1 degree)
                lo, hi = 0.0, abs(d)
                while hi - lo > 0.1:
                    mid = (lo + hi) / 2
                    apply(sgn * mid)
                    hit = bool(self._hits_across(sorted(side), model) - before_)
                    apply(-sgn * mid)
                    lo, hi = (lo, mid) if hit else (mid, hi)
                apply(sgn * lo)
                done += sgn * lo
                break
            done += d
        return legs_said(dict(turned=round(done, 2), axis=[round(float(x), 3) for x in axis], moved=sorted(side),
                              stopped_by_contact=abs(done) < abs(angle) - 1e-9,
                              **({"touched": touched} if touched else {})))

    def swing_to(self, rid, about, target, model: str | None = None, solution: int = 0,
                 distance: float | None = None) -> dict:
        """Turn `rid` (with what is on its side) about its joint with `about` until one of the connectors on that
        side lines up with connector `target` (like "p5:c1"): closing a loop, e.g. a strut on a pivot whose far pin
        must reach a hole. rid may be a part inside a placed submodel, like "p40.p8" (p8 of the submodel placed as
        p40; about is then a part of that submodel too); the turn is made in the submodel itself."""
        outer = self._model_name(model) if model else self.main
        Minst = np.eye(4)
        sub = outer
        if "." in rid:
            inst, rid = rid.split(".", 1)
            ref = self.find(inst, outer)
            sub = self._model_name(ref.name)
            if sub not in self.models:
                raise KeyError(f"{inst} is not a submodel")
            Minst = ref.m
            about = about.split(".", 1)[1] if about.startswith(inst + ".") else about
        tid, tk = target.rsplit(":", 1)
        tc = self.connectors(tid, outer)
        trow = next((c for c in tc if str(c["i"]) == tk.lstrip("c")), None)
        if trow is None:
            raise KeyError(f"no connector {target}")
        to, ta = np.asarray(trow["at"], float), np.asarray(trow["axis"], float)
        tconn = self.an.cdb.of(self.find(tid.split(".")[0], outer).name if "." not in tid else
                               self._instances_of(outer)[0][self._instances_of(outer)[1].index(tid)].part,
                               self.doc().scope)[int(tk.lstrip("c"))]
        axis, point, side = self._turn_side(rid, about, sub)
        # the placed submodel itself may hang on one free pin: then both turns are solved together
        outer_turn = None
        if sub != outer:
            for other in self.verdict(inst, outer)["joined"]:
                try:
                    oa, op, oside = self._turn_side(inst, other.split(".")[0], outer)
                except ValueError:
                    continue
                outer_turn = (other.split(".")[0], oa, op)
                break
        scope = self.doc().scope
        from .place import compatible
        mates0 = distance is None and any(compatible(c, tconn) for r in self.models[sub].refs if r.id in side
                                          for c in self.an.cdb.of(r.name, scope) if c.kind == "cyl")
        # first what could join the target (a pin for a hole); if nothing of that kind reaches it, holes lined up
        # with it too (a shaft goes through both later: a beam's hole brought onto another beam's hole)
        hole_to_hole = False
        for mates in ([True, False] if mates0 else [False]):
            pts, axs, labels = [], [], []
            for r in self.models[sub].refs:
                if r.id not in side:
                    continue
                for k, c in enumerate(self.an.cdb.of(r.name, scope)):
                    if distance is not None:
                        if c.kind != tconn.kind:     # distance mode: a ball for a ball (a link to span them)
                            continue
                    elif c.kind != "cyl" or (mates and not compatible(c, tconn)):
                        continue                     # only what could join the target (a pin for a hole)
                    mid = c.origin + c.axis * (c.s0 + c.total / 2)
                    pts.append(r.m[:3, :3] @ mid + r.m[:3, 3])
                    axs.append(r.m[:3, :3] @ c.axis)
                    labels.append((r.id, k))
            if not pts:
                raise ValueError(f"nothing on {rid}'s side has a pin, axle or hole to line up")
            P, A = np.array(pts), np.array(axs)
            RI, tI = Minst[:3, :3], Minst[:3, 3]

            def err(deg, odeg=0.0):
                R = _rot_axis(axis, np.radians(deg))
                p = ((P - point) @ R.T + point) @ RI.T + tI
                a = (A @ R.T) @ RI.T
                if outer_turn is not None and odeg:
                    Ro = _rot_axis(outer_turn[1], np.radians(odeg))
                    p = (p - outer_turn[2]) @ Ro.T + outer_turn[2]
                    a = a @ Ro.T
                d = p - to
                if distance is not None:
                    dist = np.linalg.norm(d, axis=1)
                    lat = np.abs(dist - distance)
                    k = int(np.argmin(lat))
                    return float(lat[k]), k, float(dist[k])
                par = np.abs(a @ ta) / np.maximum(np.linalg.norm(a, axis=1), 1e-9)
                lat = np.linalg.norm(d - np.outer(d @ ta, ta), axis=1)
                lat = np.where(par > 0.999, lat, np.inf)
                k = int(np.argmin(lat))
                return float(lat[k]), k, float(d[k] @ ta)
            # the inner turn alone first; if it cannot reach, the submodel's own turn on its pin as well
            cand = [err(t) + (t, 0.0) for t in np.arange(-180, 180, 0.5)]
            two = False
            if min(cand, key=lambda x: x[0])[0] > 1.5 and outer_turn is not None:
                two = True
                cand = [err(t, o) + (t, o) for o in np.arange(-180, 180, 1.0) for t in np.arange(-180, 180, 1.0)]
            # distinct solutions (branches): grid minima under 3 LDU, at least 15 degrees apart; polished exactly
            good = sorted([c for c in cand if c[0] <= 3.0], key=lambda c: c[0])
            seeds = []
            for c in good:
                if all(abs((c[3] - s[3] + 180) % 360 - 180) > 15 or abs((c[4] - s[4] + 180) % 360 - 180) > 15
                       for s in seeds):
                    seeds.append(c)
            if not seeds:
                seeds = [min(cand, key=lambda c: c[0])]
            from scipy.optimize import minimize

            def polish(c):
                k0 = c[1]
                def f(x):
                    t, o = (x[0], x[1]) if two else (x[0], 0.0)
                    R = _rot_axis(axis, np.radians(t))
                    p = ((P[k0] - point) @ R.T + point) @ RI.T + tI
                    a = (A[k0] @ R.T) @ RI.T
                    if two:
                        Ro = _rot_axis(outer_turn[1], np.radians(o))
                        p, a = (p - outer_turn[2]) @ Ro.T + outer_turn[2], a @ Ro.T
                    d = p - to
                    if distance is not None:
                        return float((np.linalg.norm(d) - distance) ** 2)
                    return float(np.linalg.norm(d - ta * (d @ ta)) ** 2 + 400 * (1 - abs(a @ ta) / np.linalg.norm(a)))
                x0 = [c[3], c[4]] if two else [c[3]]
                x = minimize(f, x0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-8, maxiter=4000)).x
                t, o = (float(x[0]), float(x[1])) if two else (float(x[0]), 0.0)
                e = err(t, o)
                return e + (t, o)
            sols = [polish(c) for c in seeds[:4]]
            # nearest the present angles first (the agent placed things about right)
            sols.sort(key=lambda s_: (s_[0] > 1.5, abs((s_[4] + 180) % 360 - 180) + abs((s_[3] + 180) % 360 - 180)))

            if sols and sols[0][0] <= 1.5:
                hole_to_hole = mates0 and not mates
                break
        if solution >= len(sols):
            raise IndexError(f"only {len(sols)} solutions")
        lat, k, gap, deg, odeg = sols[solution]
        if not np.isfinite(lat) or lat > 1.5:
            if distance is not None:
                raise ValueError(f"no turn of {rid} about {about} puts a {tconn.kind} connector on its side "
                                 f"{distance} LDU from {target} (closest {lat:.1f} off)")
            raise ValueError(f"no turn of {rid} about {about} brings a connector on its side onto {target}"
                             + (f" (closest {lat:.1f} LDU off the axis)" if np.isfinite(lat) else
                                " (none parallel to it)"))
        if odeg:
            self.turn(inst, outer_turn[0], round(odeg, 2), outer)
        res = self.turn(rid, about, round(deg, 2), sub)
        pid, ci = labels[k]
        out = dict(turned=round(deg, 2), aligned=f"{pid}:c{ci}", off_axis=round(lat, 2),
                   along_axis=round(gap, 1), moved=res["moved"])
        if hole_to_hole:
            out["note"] = (f"nothing that fits {target} reaches it: {pid}:c{ci} is lined up with it instead (a "
                           f"shaft through both goes in next)")
        if odeg:
            out["submodel_turned"] = dict(id=inst, about=outer_turn[0], degrees=round(odeg, 2))
        if len(sols) > 1:
            out["other_solutions"] = [dict(solution=i, turned=round(s_[3], 2),
                                           **({"submodel_turned": round(s_[4], 2)} if two else {}),
                                           off_axis=round(s_[0], 2)) for i, s_ in enumerate(sols) if i != solution]
        if distance is not None:
            out = dict(turned=round(deg, 2), connector=f"{pid}:c{ci}", distance=round(gap, 2), moved=res["moved"],
                       hint=f"{pid}:c{ci} is now {gap:.1f} LDU from {target}: attach the link between them "
                            f"(seats(link, to=[...both...], to_all=True))",
                       note="if the other ball's arm can turn too, this is one pose of a family (two arms, one "
                            "distance): set the other arm's angle from the book first (turn_joint), then close "
                            "with this one - check() is clean at every member, and in a test compare_step "
                            "could not tell a 7-degree closure from the book's 67 degrees")
            if odeg:
                out["submodel_turned"] = dict(id=inst, about=outer_turn[0], degrees=round(odeg, 2))
            if len(sols) > 1:
                out["other_solutions"] = [dict(solution=i, turned=round(s_[3], 2), off=round(s_[0], 2))
                                          for i, s_ in enumerate(sols) if i != solution]
            return out
        inst_id = inst if sub != outer else None
        joined = self.verdict(inst_id, outer)["joined"] if inst_id else self.verdict(sorted(res["moved"]), sub)["joined"]
        out["joined_target"] = tid in joined
        if not out["joined_target"] and abs(gap) > 1.0:
            out["hint"] = (f"{pid}:c{ci} is on {target}'s axis but {abs(gap):.1f} LDU from its centre: slide the pin "
                           f"that should go in along it (move_part in {sub})")
        return out

    def _turn_side(self, rid, about, model=None):
        """The axis and point of the joint rid turns on against `about`, and the parts that turn with rid."""
        mine, js, insts, owners = self.joints_between(rid, about, model)
        scope_ = self.doc().scope
        if "." not in rid and "." not in about:
            # two parts that are one rigid piece (pinned to each other twice, or through a second part) do not turn
            # against each other: said before anything is turned
            try:
                from . import motion
                mech_, _, owners_m, _, _ = motion.build(self, model)
                body_ = lambda x: next((mech_.body_of(k) for k, o in enumerate(owners_m) if o.split(".")[0] == x
                                        and not mech_.is_pin(k) and mech_.body_of(k) is not None), None)
                same = body_(rid) is not None and body_(rid) == body_(about)
            except Exception:
                same = False
            if same:
                raise ValueError(f"{rid} and {about} are rigid with each other (more than one joint line holds them): they "
                                 f"turn together. Turn the piece they are part of about what it turns on - "
                                 f"drive('{rid}', by=<degrees>, apply=True), or turn_joint with a part beyond its pivot")
        if not mine and "." not in rid and "." not in about:
            # not joined to each other, but both on one pin or axle (a leg hung on a pin through the body, as
            # mechanism() reports it: "p30 about p4"): it turns on that pin
            top_ = lambda k: owners[k].split(".")[0]
            nb = lambda x: {top_(q.b) if top_(q.a) == x else top_(q.a) for q in js if x in (top_(q.a), top_(q.b))} - {x}
            for mid in sorted(nb(rid) & nb(about)):
                try:
                    return self._turn_side(rid, mid, model)
                except ValueError:
                    continue

        def figure(j):
            # a minifig's arm in its shoulder, its hand in the wrist: short pegs that read as studs, but turn - and
            # what is held on the hand's peg (a tray), as the hand in the wrist
            from .kinematics import held_on_the_hand
            ta, tb = (self.an.title_of(insts[k], scope_) for k in (j.a, j.b))
            pair = {next((w for w in ("Arm", "Hand", "Torso") if f"Minifig {w}" in t_), "") for t_ in (ta, tb)}
            return j.axis is not None and j.kind != "fixed" and (pair in ({"Arm", "Torso"}, {"Arm", "Hand"}) or
                                                                 held_on_the_hand(j, ta, tb))
        movable = [j for j in mine if j.exact and (j.dof() in ("revolute", "ball") or figure(j))]
        if not movable:
            kinds = sorted({f"{j.kind}:{j.dof()}" for j in mine})
            locked = any(j.dof() == "slide" for j in mine)
            raise ValueError(f"{rid} and {about} share no joint that turns ({kinds or 'not joined'})" +
                             (": an axle in an axle hole is locked - turn the axle (with what is on it) about the "
                              "part whose round hole it turns in" if locked else ""))
        j = movable[0]
        axis, point = j.axis / np.linalg.norm(j.axis), j.point
        self._turn_is_ball = j.dof() == "ball"       # (a ball turns about any axis through its centre)
        top = lambda k: owners[k].split(".")[0]
        # parts on rid's side: walk joints without crossing the rid-about joints
        def on_hinge(q):
            # a joint on the same axis, free to turn: it holds while the side turns about that axis, so the part
            # beyond it need not turn (a second upright on the same axle; the beam a spinning pin also sits in)
            if q.axis is None or not q.exact or q.dof() not in ("revolute", "ball"):
                return False                     # an axle in an axle hole ("slide") turns with it
            qa = q.axis / np.linalg.norm(q.axis)
            d = q.point - point
            return abs(abs(qa @ axis) - 1) < 1e-3 and np.linalg.norm(d - axis * (d @ axis)) < 0.6
        # a minifig's leg turned in its hips: its foot comes off the studs it stands on, the figure stands on the
        # other - turned with the ground, the leg carried 893 parts of a sports day round its hip (round 34)
        title_ = lambda k: self.an.title_of(insts[k], scope_) or ""
        k_rid = next((k for k, o in enumerate(owners) if o == rid), None)
        k_ab = next((k for k, o in enumerate(owners) if o == about), None)
        leg_ = k_rid is not None and k_ab is not None and "Minifig Leg" in title_(k_rid) \
            and "Minifig Hips" in title_(k_ab)
        planted = set()
        adj: dict = {}
        for q in js:
            ta, tb = top(q.a), top(q.b)
            if ta == tb or {ta, tb} == {rid, about}:
                continue
            if on_hinge(q):
                continue
            if leg_ and rid in (ta, tb) and q.kind == "stud":
                o_ = q.a if tb == rid else q.b
                if not title_(o_).startswith("Minifig"):
                    planted.add(top(o_))
                    continue
            adj.setdefault(ta, set()).add(tb)
            adj.setdefault(tb, set()).add(ta)
        self._unplanted = sorted(planted)
        # what is rigid with rid turns with it: two beams joined by two axles are one piece, though each axle
        # alone would let them turn against each other (close_loop turned one beam of a boom and left the other)
        rigid = {rid}
        if "." not in rid and "." not in about:
            try:
                from . import motion
                mech_, _, owners_m, _, _ = motion.build(self, model)
                body = lambda x: next((mech_.body_of(k) for k, o in enumerate(owners_m)
                                       if o.split(".")[0] == x and not mech_.is_pin(k) and mech_.body_of(k) is not None), None)
                br = body(rid)
                if br is not None and br not in mech_.grounds:
                    rigid |= {owners_m[k].split(".")[0] for k in mech_.body_parts.get(br, [])} - {about}
            except Exception:
                rigid = {rid}
        side, todo = set(rigid), list(rigid)
        while todo:
            x = todo.pop()
            for y in adj.get(x, ()):
                if y not in side:
                    side.add(y)
                    todo.append(y)
        if about in side:
            raise ValueError(f"{rid} is also joined to {about} through other parts; turning would break the loop "
                             f"- drive('{rid}', by=<degrees>, about='{about}') moves a closed linkage as a whole "
                             f"(apply=True to keep the pose)")
        return axis, point, side

    def _turn_options(self, rid: str) -> list:
        """The ways part `rid` (or a part inside a placed submodel, "p53.p39") can turn with what is fixed to it:
        each a dict(rid, about, axis, point, side) in world terms. A part locked on an axle turns with the axle
        about the part whose round hole the axle sits in."""
        out = []
        if "." in rid:
            inst, inner = rid.split(".", 1)
            ref = self.find(inst)
            sub = self._model_name(ref.name)
            Mi = ref.m
            for o in self._turn_options_in(inner, sub):
                o["axis"] = Mi[:3, :3] @ o["axis"]
                o["point"] = Mi[:3, :3] @ o["point"] + Mi[:3, 3]
                o["rid"] = f"{inst}.{o['rid']}"
                o["about"] = f"{inst}.{o['about']}"
                o["side"] = {f"{inst}.{x}" for x in o["side"]}
                out.append(o)
            return out
        return self._turn_options_in(rid, self.main)

    def _turn_options_in(self, rid: str, mname: str, max_group: int = 8) -> list:
        """Walk the parts rigidly held with rid (an axle locked in its cross hole, a beam locked on that axle, ...)
        and collect each joint of that group that turns, with rid on the turning side."""
        out, seen = [], set()
        joined_memo = {}
        def joined(x):
            if x not in joined_memo:
                joined_memo[x] = [k.split(".")[0] for k in self.verdict(x, mname).get("joined", {})]
            return joined_memo[x]
        n_parts = len(self.models[mname].refs)
        group, todo = {rid}, [rid]
        while todo and len(group) <= max_group:
            x = todo.pop(0)
            for q in joined(x):
                if q in group or (x, q) in seen:
                    continue
                seen.add((x, q))
                try:
                    axis, point, side = self._turn_side(x, q, mname)
                except ValueError:
                    group.add(q)                  # held without turning: part of the rigid group
                    todo.append(q)
                    continue
                # a "turn" that carries most of the model about a small part is that small part turning: not
                # this way round (the rest of the model would leave its place)
                if rid in side and q not in side and len(side) <= max(4, n_parts // 2):
                    out.append(dict(rid=x, about=q, axis=np.asarray(axis, float), point=np.asarray(point, float),
                                    side=set(side)))
        return out

    def shaft_closures(self, rid: str, within: float = 60.0, max_holes: int = 4, budget: float = 6.0) -> list:
        """For a shaft held by one part only and sticking out: free parallel holes nearby that turning parts
        could bring onto its line (a linkage the book closes with this shaft). Each as close_loop would list it."""
        import time as _t
        t0 = _t.time()
        rows = [c for c in self.connectors(rid) if c["what"] in ("axle", "pin", "axle (round)")
                or c["what"].endswith("axle")]
        if not rows:
            return []
        c = max(rows, key=lambda r_: r_["length"])
        n = np.asarray(c["axis"], float); n /= np.linalg.norm(n)
        at = np.asarray(c["at"], float)
        spec_a = f"{rid}:c{c['i']}"
        try:
            group = {rid} | {o["rid"] for o in self._turn_options(rid)}
        except Exception:
            group = {rid}
        holes = []
        for h in self.open_connectors(near=at.tolist(), within=within, axis=n.tolist()):
            if "hole" not in h["what"]:
                continue
            owner = h["id"].rsplit(":", 1)[0]
            if owner.split(".")[0] in group or owner in group:
                continue
            d = np.asarray(h["at"], float) - at
            off = float(np.linalg.norm(d - n * (d @ n)))
            if off <= 1.0:
                continue
            holes.append((off, h["id"]))
        # geometry first (no turning), all holes; then the physical check for the smallest turns
        memo, geo = {}, []
        for off, hid in sorted(holes):
            if _t.time() - t0 > budget:
                break
            try:
                cl = self.close_loop(spec_a, hid, apply=False, validate=False, _opts=memo)
            except (ValueError, KeyError, IndexError):
                continue
            sols = [s_ for s_ in cl["solutions"] if all(abs(x["degrees"]) <= 90 for x in s_)]
            if sols:
                geo.append((min(sum(abs(x["degrees"]) for x in s_) for s_ in sols), off, hid))
        out = []
        for _, off, hid in sorted(geo)[:max_holes]:
            if _t.time() - t0 > 2 * budget:
                break
            try:
                cl = self.close_loop(spec_a, hid, apply=False, _opts=memo)
            except (ValueError, KeyError, IndexError):
                continue
            sols = [s_ for s_ in cl["solutions"] if all(abs(x["degrees"]) <= 90 for x in s_)]
            if sols:
                out.append(dict(hole=hid, off=round(off, 1), solutions=sols[:2]))
        return out

    def _closure_hint(self, specs) -> str:
        """For targets a shaft should pass through: the first pair not on one line that turning parts could line up,
        as a sentence naming close_loop and its branches ("" if none)."""
        def line_off(x, y):
            rx, ry = self.conn_row(x), self.conn_row(y)
            n = np.asarray(rx["axis"], float); n /= np.linalg.norm(n)
            d = np.asarray(ry["at"], float) - np.asarray(rx["at"], float)
            return float(np.linalg.norm(d - n * (d @ n)))
        for i in range(len(specs)):
            for j in range(i + 1, len(specs)):
                try:
                    if line_off(specs[i], specs[j]) <= 1.0:
                        continue
                    cl = self.close_loop(specs[i], specs[j], apply=False)
                except (ValueError, KeyError, IndexError):
                    continue
                br = "; ".join(f"solution {k}: " + " and ".join(f"{x['turn']} by {x['degrees']} about {x['about']}"
                                                                 for x in s_) for k, s_ in enumerate(cl["solutions"][:2]))
                return (f"{specs[i]} and {specs[j]} are not on one line, but turning parts lines them up ({br}): "
                        f"close_loop('{specs[i]}', '{specs[j]}', solution=k) with the branch the book's picture "
                        f"shows, then list seats again")
        return ""

    def close_loop(self, a: str, b: str, apply: bool = True, solution: int | None = None,
                   validate: bool = True, _opts: dict | None = None) -> dict:
        """Bring connector a (like "p55:c2") and connector b ("p53.p39:c0") onto one line by turning the parts
        they are on about their joints - one side or both (a four-bar linkage: a strut hanging from one pivot and
        an upright on another, closed by an axle through both). Solutions are ordered by the total turn."""
        ra, rb = self.conn_row(a), self.conn_row(b)
        pa_, pb_ = np.asarray(ra["at"], float), np.asarray(rb["at"], float)
        na, nb = np.asarray(ra["axis"], float), np.asarray(rb["axis"], float)
        na, nb = na / np.linalg.norm(na), nb / np.linalg.norm(nb)
        if abs(abs(na @ nb) - 1) > 1e-3:
            raise ValueError(f"{a} and {b} are not parallel: no turn about parallel axes lines them up")
        n = na
        u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 0, 1.0]); u /= np.linalg.norm(u)
        v = np.cross(n, u)
        P = lambda x: np.array([x @ u, x @ v])
        A2, B2 = P(pa_), P(pb_)
        part_a, part_b = a.rsplit(":", 1)[0], b.rsplit(":", 1)[0]
        memo = _opts if _opts is not None else {}
        def opts(p):
            if p not in memo:
                memo[p] = self._turn_options(p)
            return memo[p]
        opts_a = [o for o in opts(part_a) if abs(abs(o["axis"] @ n) - 1) < 1e-3
                  and part_b not in o["side"]] + [None]
        opts_b = [o for o in opts(part_b) if abs(abs(o["axis"] @ n) - 1) < 1e-3
                  and part_a not in o["side"]] + [None]
        def ang(o, frm, to):
            c = P(o["point"])
            p, q = frm - c, to - c
            t = np.degrees(np.arctan2(p[0] * q[1] - p[1] * q[0], p @ q))
            return float(t if o["axis"] @ n > 0 else -t)
        sols = []
        for oa in opts_a:
            for ob in opts_b:
                if oa is None and ob is None:
                    continue
                if oa is not None and ob is not None and (oa["side"] & ob["side"]):
                    continue
                if oa is not None and ob is not None:
                    ca, cb = P(oa["point"]), P(ob["point"])
                    r1, r2 = np.linalg.norm(A2 - ca), np.linalg.norm(B2 - cb)
                    d = np.linalg.norm(cb - ca)
                    if d < 1e-6 or d > r1 + r2 + 0.3 or d < abs(r1 - r2) - 0.3:
                        continue
                    x = (d * d + r1 * r1 - r2 * r2) / (2 * d)
                    h = np.sqrt(max(r1 * r1 - x * x, 0.0))
                    e = (cb - ca) / d
                    for sg in ((1.0, -1.0) if h > 1e-6 else (1.0,)):
                        X = ca + e * x + sg * h * np.array([-e[1], e[0]])
                        turns = [(oa, ang(oa, A2, X)), (ob, ang(ob, B2, X))]
                        sols.append(turns)
                else:
                    o, fixed, mov = (oa, B2, A2) if oa is not None else (ob, A2, B2)
                    c = P(o["point"])
                    if abs(np.linalg.norm(mov - c) - np.linalg.norm(fixed - c)) <= 0.5:
                        sols.append([(o, ang(o, mov, fixed))])
        if not sols:
            raise ValueError(f"no turn of the parts {a} and {b} are on brings them onto one line (checked "
                             f"{len(opts_a) - 1} and {len(opts_b) - 1} ways to turn)")
        sols.sort(key=lambda t: sum(abs(x) for _, x in t))

        # the other cheek of an arm: a part that turns on the same pivot line and has a hole on the line of the
        # connector that is moved goes along - a boom of two beams, closed by one axle through both (one beam
        # was turned and the other left standing)
        def cheeks(o, at, other, taken):
            got = []
            for r_ in self.models[self.main].refs:
                X = r_.id
                if X in taken or X == other or float(np.linalg.norm(np.asarray(r_.m[:3, 3], float) - at)) > 400.0:
                    continue
                try:
                    rows_ = self.connectors(X)
                except Exception:
                    continue
                hole = False
                for c_ in rows_:
                    if c_["what"] not in ("pin hole", "axle hole"):
                        continue
                    ax_, p_ = np.asarray(c_["axis"], float), np.asarray(c_["at"], float) - at
                    if abs(abs(float(ax_ @ n)) - 1) < 1e-3 and float(np.linalg.norm(p_ - n * float(p_ @ n))) < 1.0:
                        hole = True
                        break
                if not hole:
                    continue
                try:
                    opts_x = opts(X)
                except Exception:
                    continue
                for ox in opts_x:
                    dl = ox["point"] - o["point"]
                    if abs(abs(float(ox["axis"] @ o["axis"])) - 1) < 1e-3 and other not in ox["side"] and \
                            not (ox["side"] & taken) and float(np.linalg.norm(dl - o["axis"] * float(dl @ o["axis"]))) < 1.0:
                        got.append(ox)
                        taken = taken | ox["side"]
                        break
            return got
        with_cheeks = []
        for t in sols[:8]:
            taken = set().union(*[o["side"] for o, _ in t])
            more = []
            for o, dg in t:
                a_side = part_a in o["side"]
                at_, other_ = (pa_, part_b) if a_side else (pb_, part_a)
                about_n = dg if float(o["axis"] @ n) > 0 else -dg
                for ox in cheeks(o, at_, other_, taken):
                    taken = taken | ox["side"]
                    more.append((dict(ox, goes_along=o["rid"]), about_n if float(ox["axis"] @ n) > 0 else -about_n))
            with_cheeks.append(list(t) + more)
        sols = with_cheeks + sols[8:]
        if not validate:
            return dict(solutions=[[dict(turn=o["rid"], about=o["about"], degrees=round(dg, 2)) for o, dg in t]
                                   for t in sols[:4]])
        # physically: each solution tried (turned, checked, undone) - one that collides or pulls the model apart
        # (a turn about the wrong joint drags an axle out of its holes) is dropped
        base_pieces = self.verdict([part_a])["pieces"]
        pair = lambda c_: (min(c_["a"], c_["b"]), max(c_["a"], c_["b"]))
        valid = []
        for t in sols[:8]:
            n0 = len(self._undo)
            try:
                moved = sorted(set().union(*[o["side"] for o, _ in t]))
                before = {pair(c_) for c_ in self.verdict(moved)["collisions"]}   # what the file had already
                for o, dg in t:
                    self.turn(o["rid"], o["about"], round(dg, 3))
                v_ = self.verdict(moved)
                ok = not any(pair(c_) not in before for c_ in v_["collisions"]) and v_["pieces"] <= base_pieces
            except (ValueError, KeyError):
                ok = False
            while len(self._undo) > n0:
                self.undo()
            if ok:
                valid.append(t)
        if not valid:
            raise ValueError(f"turning the parts {a} and {b} are on can line them up, but every way collides or "
                             f"pulls the model apart ({len(sols)} tried)")
        # one pose found twice (the same parts turned about the same joints, a few hundredths of a degree apart)
        # is one solution, not two branches: "solutions 0 and 1 turn about as far ... mirror images" held a
        # loop open that had a single way to close (4.63 and 4.65 degrees)
        same = lambda t1, t2: len(t1) == len(t2) and all(
            o1["rid"] == o2["rid"] and str(o1["about"]) == str(o2["about"]) and abs(d1 - d2) < 0.5
            for (o1, d1), (o2, d2) in zip(sorted(t1, key=lambda x: (x[0]["rid"], str(x[0]["about"]))),
                                          sorted(t2, key=lambda x: (x[0]["rid"], str(x[0]["about"])))))
        uniq = []
        for t in valid:
            if not any(same(t, t2) for t2 in uniq):
                uniq.append(t)
        sols = uniq
        rows = [[dict(turn=o["rid"], about=o["about"], degrees=round(dg, 2),
                      **({"goes_along_with": o["goes_along"], "why": "it turns on the same pivot and has a hole on the same "
                                                                      "line: the other cheek of the arm"}
                         if o.get("goes_along") else {})) for o, dg in t] for t in sols]
        out = dict(solutions=rows[:4])
        tot = [sum(abs(x) for _, x in t) for t in sols]
        tie = len(sols) > 1 and abs(tot[0] - tot[1]) < 1.0
        if tie:
            out["note"] = ("solutions 0 and 1 turn about as far (two branches of the linkage, mirror images): which "
                           "one the book shows is for its picture to decide - pass solution=0 or 1")
        if not apply or (solution is None and tie):
            return out
        solution = solution or 0
        if solution >= len(sols):
            raise IndexError(f"only {len(sols)} solutions")
        done = []
        n_undo = len(self._undo)
        for o, dg in sols[solution]:
            self.turn(o["rid"], o["about"], round(dg, 3))
            done.append(dict(turn=o["rid"], about=o["about"], degrees=round(dg, 2)))
        del self._undo[n_undo + 1:]            # one undo step for the whole closure (it was one per turn)
        ra, rb = self.conn_row(a), self.conn_row(b)
        d = np.asarray(rb["at"], float) - np.asarray(ra["at"], float)
        off = float(np.linalg.norm(d - n * (d @ n)))
        moved = sorted(set().union(*[o["side"] for o, _ in sols[solution]]))
        v_ = self.verdict(moved)
        out.update(turned=done, off_axis=round(off, 2), verdict=dict(collisions=v_["collisions"][:6],
                                                                     misaligned=v_["misaligned"][:6]))
        if len(rows) > 1:
            out["other_solutions"] = [dict(solution=i, turns=r) for i, r in enumerate(rows) if i != solution][:3]
        return out

    def inspect(self, rid: str, model: str | None = None) -> dict:
        """One placed part in full: part, colour, step, position and rotation, and for each of its connectors what
        it joins (which connector of which part) or that it is free; plus its verdict."""
        from .connect import test_pair, STRICT
        mname = self._model_name(model) if model else self.main
        assembly, owners = self._parts(mname)
        ks = [k for k, o in enumerate(owners) if o == rid]
        if not ks:
            pre = rid + "."
            inner = [k for k, o in enumerate(owners) if o.startswith(pre)]
            if inner:
                # a placed submodel - or one placed inside another ("p13.p22633"): where it stands in the model,
                # its parts (inspect_part("p30.p29") for one) and what it joins. (Said before the whole model's
                # connectors are worked out, which it does not need: a block of a campus of 375,000 parts was
                # 15 seconds of them first - and then "this works on the parts of one model"; round 36)
                _sub, r, F = self.locate(rid, mname)
                M = F @ np.asarray(r.m, float)
                return dict(id=rid, submodel=r.name, step=r.step, at=[round(float(v), 2) for v in M[:3, 3]],
                            rot=[[round(float(v), 4) for v in row] for row in M[:3, :3]],
                            parts=[f"{owners[k]} {assembly[k].part}" for k in inner[:60]],
                            **({"n_parts": len(inner)} if len(inner) > 60 else {}),
                            verdict=self.verdict(rid, mname, scene=True),
                            note=f'a placed submodel: inspect_part("{owners[inner[0]]}") shows one of its parts')
            raise KeyError(self._now_in_pieces(rid) or f"no part {rid!r} in {mname}")
        assembly, owners, W, pairs = self._world(mname)
        ins = assembly[ks[0]]
        mine = [k for k in range(len(W.conns)) if int(W.inst[k]) == ks[0]]
        joins = {k: [] for k in mine}
        for i, j in pairs:
            if (i in joins) == (j in joins):
                continue
            jt = test_pair(W, i, j, tol=STRICT)
            if jt is None:
                continue
            a, b = (i, j) if i in joins else (j, i)
            joins[a].append(f"{owners[int(W.inst[b])]}:c{int(W.idx[b])} ({_what(W.conns[b])}, {jt.kind})")
        conns = []
        for k in mine:
            c = W.conns[k]
            conns.append(dict(c=f"c{int(W.idx[k])}", what=_what(c),
                              at=[round(float(v), 1) for v in W.O[k] + W.A[k] * (c.s0 + c.total / 2)],
                              axis=[round(float(v), 3) + 0.0 for v in W.A[k]], joins=joins[k] or "free"))
        ref = next((r for r in self.models[mname].refs if r.id == rid), None)
        if ref is None and "." in rid:
            # a part inside a placed submodel: its own line in the submodel
            try:
                sub = self._model_name(self.find(rid.split(".")[0], model).name)
                ref = next((r for r in self.models[sub].refs if r.id == rid.split(".")[-1]), None)
            except KeyError:
                ref = None
        return dict(id=rid, part=ins.part, color=self.lib.colours.name(ins.color),
                    step=ref.step if ref is not None else None,
                    at=[round(float(v), 2) for v in ins.m[:3, 3]],
                    rot=[[round(float(v), 4) + 0.0 for v in row] for row in ins.m[:3, :3]],
                    connectors=conns, verdict=self.verdict(rid, model, scene=True))

    def open_connectors(self, near, within: float = 40.0, kind: str = "", model: str | None = None,
                        axis=None, limit: int | None = 60) -> list[dict]:
        """Connectors of placed parts near a point that still have room: a hole with no pin (or a pin only part
        way in), a pin end sticking out free. `free` is the length not taken by a joint."""
        from .connect import world_connectors, candidate_pairs, test_pair, STRICT
        from .place import near_distance
        mname = self._model_name(model) if model else self.main
        assembly, owners = self._instances_of(mname)
        W = world_connectors(assembly, self.an.cdb, self.doc().scope)
        if not len(W.O):
            return []
        if near is None:                          # the whole model
            d = np.zeros(len(W.conns))
        else:
            d = near_distance(W, near)
        close = set(np.where(d <= within)[0].tolist())
        eng = np.zeros(len(W.conns))
        for i, j in candidate_pairs(W):
            if int(i) not in close and int(j) not in close:
                continue
            jt = test_pair(W, int(i), int(j), tol=STRICT)
            if jt is not None:
                eng[i] += jt.engage
                eng[j] += jt.engage
        out = []
        for k in sorted(close, key=lambda k: d[k]):
            c = W.conns[k]
            what = _what(c)
            if kind and kind not in what:
                continue
            if axis is not None:
                av = np.asarray(axis, float)
                if abs(abs(float(W.A[k] @ av)) / max(np.linalg.norm(av), 1e-9) - 1) > 0.02:
                    continue                      # only connectors along that direction (either sense)
            if c.kind == "cyl":
                free = float(c.total - eng[k])
                # a joint leaves a little at the collar or the hole's lips (two 2-LDU counterbores: exactly 4 left
                # by a shaft right through; S3 Opus read such holes as open)
                if free < 4.0 or (eng[k] > 0 and free < 4.5):
                    continue
            elif eng[k] > 0:
                continue
            else:
                free = 0.0
            row = dict(id=f"{owners[int(W.inst[k])]}:c{int(W.idx[k])}", what=what,
                       at=[round(float(v), 1) for v in W.O[k] + W.A[k] * (c.s0 + c.total / 2)],
                       axis=[round(float(v), 3) + 0.0 for v in W.A[k]], distance=round(float(d[k]), 1))
            if c.kind == "cyl":
                row["free"] = round(free, 1)
                row["length"] = round(float(c.total), 1)
            out.append(row)
        return out[:limit] if limit else out

    def turn_to_fit(self, rid: str, model: str | None = None, apply: bool = True) -> dict | None:
        """An axle whose cross stands at the wrong turn for the cross holes of what sits on it: turned about
        its own line until it fits, together with what rides on it alone (bushes, gears, a crank: parts that
        nothing else holds). None when the part has no joint of that kind; an error when two things that
        are held elsewhere ask for turns that are not a quarter turn apart - on one cross axle they cannot
        stand so."""
        mname = self._model_name(model) if model else self.main
        r = self.find(rid, model)
        insts, owners = self._instances_of(mname)
        top = lambda k: owners[k].split(".")[0]
        mine = {k for k, o in enumerate(owners) if top(k) == rid}
        if not mine:
            return None
        scope = self.doc().scope
        rep = self.an.check(insts, scope, depth=False)
        tol = 1.5
        off = [j for j in rep.joints if j.lock and j.axis is not None and ((j.a in mine) != (j.b in mine)) and tol < j.spin < 90.0 - tol]
        if not off:
            return None
        u = np.asarray(off[0].axis, float)
        u = u / float(np.linalg.norm(u))
        p0 = np.asarray(off[0].point, float)
        on_line = lambda j: abs(abs(float(np.asarray(j.axis, float) @ u)) - 1.0) < 1e-3 and \
            float(np.linalg.norm((np.asarray(j.point, float) - p0) - u * float((np.asarray(j.point, float) - p0) @ u))) < 1.0
        # what sits on this axle, and of that what nothing else holds: it goes round with the axle
        partners = {}
        for j in rep.joints:
            if j.kind == "align" or j.axis is None or ((j.a in mine) == (j.b in mine)) or not on_line(j):
                continue
            partners.setdefault(top(j.b if j.a in mine else j.a), []).append(j)
        riders = set()
        for o in partners:
            ks = {k for k in range(len(insts)) if top(k) == o}
            elsewhere = [j for j in rep.joints if j.kind != "align" and ((j.a in ks) != (j.b in ks))
                         and top(j.b if j.a in ks else j.a) != rid]
            # (held to the axle by a locked joint, and to nothing else but other things on the same axle)
            if any(j.lock for j in partners[o]) and all(top(j.b if j.a in ks else j.a) in partners for j in elsewhere):
                riders.add(o)
        from .connect import find_joints
        def spins(theta, also):
            """The spins left between the turned set and the parts that stay, with the set turned by theta."""
            K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
            Rm = np.eye(3) + math.sin(theta) * K + (1 - math.cos(theta)) * K @ K
            T = np.eye(4)
            T[:3, :3] = Rm
            T[:3, 3] = p0 - Rm @ p0
            moved = {k for k in range(len(insts)) if top(k) == rid or top(k) in also}
            out = []
            import copy as _copy
            for j in off_all:
                ka, kb = j.a, j.b
                ia, ib = insts[ka], insts[kb]
                if ka in moved:
                    ia = _copy.copy(ia); ia.m = T @ insts[ka].m
                if kb in moved:
                    ib = _copy.copy(ib); ib.m = T @ insts[kb].m
                js, _ = find_joints([ia, ib], self.an.cdb, scope)
                out.append(max((x.spin for x in js if x.lock), default=0.0))
            return T, moved, out
        anchored = [o for o in partners if o not in riders and any(j.lock for j in partners[o])]
        off_all = [j for o in anchored for j in partners[o] if j.lock]
        if not off_all:
            # nothing held elsewhere asks for a turn: what stands askew on the axle was put so on purpose (an
            # arm at 200 degrees) and stays; what sits true on it (a bush, a gear) goes round with it
            anchored = [o for o in partners if any(tol < j.spin < 90.0 - tol for j in partners[o])]
            riders = {o for o in riders if o not in anchored}
            off_all = [j for o in anchored for j in partners[o] if j.lock]
        best = None
        for j in off_all:
            for sg in (1.0, -1.0):
                th = math.radians(sg * min(j.spin, 90.0 - j.spin) if j.spin <= 45.0 else -sg * (90.0 - j.spin))
                T, moved, left = spins(th, riders)
                worst = max((min(s_, 90.0 - s_) for s_ in left), default=0.0)
                if best is None or worst < best[0]:
                    best = (worst, th, T, moved)
        if best is None:
            return None
        worst, th, T, moved = best
        ids = sorted({top(k) for k in moved}, key=lambda x: (len(x), x))
        if worst > tol:
            return dict(error=f"{', '.join(sorted(anchored))} sit on the axle {rid} at turns that are not a quarter "
                              f"turn apart: on one cross axle they cannot stand so, whichever way it is turned - "
                              f"turn one of them (by a multiple of 90 degrees from the other)",
                        id=rid, on_it=sorted(partners))
        if apply:
            self._snapshot()
            mdl = self.models[mname]
            for ref in mdl.refs:
                if ref.id in ids:
                    ref.m = T @ ref.m
            self._doc_cache = None
            self._mech_cache = self._mech_cache_road = self._mech_cache_slide = self._parts_cache = None
        return dict(id=rid, turned=ids, by_deg=round(math.degrees(th), 2), about=[round(float(v), 3) for v in u],
                    so_that=f"its cross stands as the cross holes of {', '.join(sorted(anchored))} ask",
                    **({"with_it": sorted(riders)} if riders else {}))

    def snap(self, rid: str, within: float = 30.0, model: str | None = None) -> dict:
        """Move a roughly placed part to the nearest pose where it joins the model without collisions."""
        try:
            fit = self.turn_to_fit(rid, model)
        except Exception:
            fit = None
        if fit is not None:
            if "error" not in fit:
                fit["verdict"] = self.verdict([rid], model, scene=True)
            return fit
        # (a part inside a placed submodel, "p94.p12": taken out of that submodel, a seat looked for in the whole
        # model where it stood, and put back there - in the submodel, so in every copy of it)
        mname, r, F = self.locate(rid, model)
        M0 = F @ np.asarray(r.m, float)
        mdl = self.models[mname]
        idx = mdl.refs.index(r)
        mdl.refs.pop(idx)
        self._doc_cache = None
        try:
            item = self._item(r.name, r.color)
            pts = []
            for ins in item:
                for c in self.an.cdb.of(ins.part, self.doc().scope):
                    mm = M0 @ ins.m
                    pts.append(mm[:3, :3] @ c.origin + mm[:3, 3])
            centre = np.mean(pts, 0) if pts else M0[:3, 3]
            rad = within + (max(np.linalg.norm(np.array(pts) - centre, axis=1)) if pts else 0)
            ss = self.seats(r.name, near=centre, within=rad, color=r.color, model=model, limit=60)
        finally:
            # (into the model as it is now: seats() tries a blocked seat and undoes it, which puts back a copy of
            # the models as they were while this part was out of them - put into the list it was taken from, it
            # was lost; a hat on a figure, round 32)
            mdl = self.models[mname]
            if not any(x is r for x in mdl.refs):
                mdl.refs.insert(min(idx, len(mdl.refs)), r)
            self._doc_cache = None
        if not ss:
            info = getattr(self, "seats_info", {}) or {}
            out = dict(error="no seat near the part", id=rid)
            for k in ("why", "blocked", "next"):
                if info.get(k):
                    out[k] = info[k]
            return out
        from .place import item_points, pose_distance
        pts = item_points(item, self.an, self.doc().scope)
        best = min((q.closest_to(M0, pts) for q in ss), key=lambda q: pose_distance(pts, q.m, M0))
        self.move(rid, m=best.m, model=model)
        shifted = M0.copy()
        shifted[:3, 3] = best.m[:3, 3]
        return dict(id=rid, moved_by=round(float(np.linalg.norm(best.m[:3, 3] - M0[:3, 3])), 2),
                    turned=pose_distance(pts, best.m, shifted) > 0.5, verdict=self.verdict(rid, model, scene=True))

    def conn_row(self, spec: str, model: str | None = None) -> dict:
        """The connector named "p3:c2" / "p3:2" / "p94.p87:c4" (a part inside a placed submodel), as connectors()
        lists it - matched by its number, not by its place in the list."""
        if ":" not in str(spec):
            raise KeyError(f"{spec!r} names a part, not a connector: give one of its connectors as "
                           f"\"{spec}:c0\" (connectors('{spec}') lists them)")
        rid, ci = spec.rsplit(":", 1)
        try:
            k = int(ci.lstrip("c"))
        except ValueError:
            raise KeyError(f"{spec!r}: a connector is named by its number, \"{rid}:c0\" "
                           f"(connectors('{rid}') lists them)") from None
        rows = self.connectors(rid, model)
        if rows and isinstance(rows[0]["i"], str):
            # a placed submodel lists its parts' connectors as "p94.p87:c4": a bare number is ambiguous
            raise KeyError(f"{rid} is a placed submodel: name the connector by its part, e.g. "
                           f"{rows[0]['i']} (connectors('{rid}') lists them)")
        row = next((r for r in rows if r["i"] == k), None)
        if row is None:
            raise KeyError(f"{rid} has no connector c{k} (it has c0-c{len(rows) - 1})")
        return row

    def _end(self, spec, model):
        """A hose end: "p3:2" (a connector's outer end, pointing out of it) or (point, direction)."""
        if isinstance(spec, str):
            rid, ci = spec.rsplit(":", 1)
            c = self.conn_row(spec, model)
            a = np.asarray(c["axis"], float)
            p = np.asarray(c["at"], float) + a * c["length"] / 2
            return p, a
        p, d = spec
        return np.asarray(p, float), np.asarray(d, float)

    def flex(self, kind: str, start, end, color=None, model: str | None = None) -> dict:
        """Lay a flexible hose or cable between two ends. start/end: "p3:2" (connector 2 of part p3) or
        ([x,y,z], [dx,dy,dz]) with the direction pointing out of that end. Made as a generated submodel,
        so it is drawn and listed but does not take part in collision checks."""
        from .flex import KINDS, BENDABLE, RIGID_HOSE, lay
        if kind in BENDABLE:
            return self._bend_flex(kind, start, end, color, model)
        if kind.startswith("rigid_hose_"):
            return self._bend_hose(kind, start, end, color, model)
        if kind not in KINDS:
            raise KeyError(f"unknown flexible kind {kind!r}; known: {sorted(KINDS) + sorted(BENDABLE)} and "
                           f"rigid_hose_<N> for N in {sorted(RIGID_HOSE)}")
        fk = KINDS[kind]
        p0, t0 = self._end(start, model)
        p3, t3 = self._end(end, model)
        segs, L = lay(fk, p0, t0, p3, t3)
        k = 1
        while self._model_name(f"{kind}_{k}") in self.models:
            k += 1
        self._snapshot()                                   # the whole hose is one undo step
        name = self.new_model(f"{kind}_{k}", snapshot=False)
        sub = self.models[name]
        sub.loaded = True
        sub.header = [f"0 {kind} {k}", f"0 Name: {name}", "0 Author: brickcad",
                      "0 !LDRAW_ORG Unofficial_Model", "0 !LDCAD GENERATED [generator=brickcad flex]"]
        col = self._color(color if color is not None else 0)
        for part, m in segs:
            self._n += 1
            sub.refs.append(Ref(f"p{self._n}", part, col, m, 1))
        rid = self._add_raw(name, MAIN, np.eye(4), model)
        return dict(id=rid, submodel=name, segments=len(segs), length_ldu=round(L, 1),
                    length_studs=round(L / fk.stud_length, 1), kind=fk.title)

    def bunting(self, a, b, length: int = 0, flags: int | None = None, flag: str = "44676a",
                colors=("Red", "Yellow", "Blue", "White"), color=None, model: str | None = None) -> dict:
        """A braided string hung between two free studs, flags on it by their clips (bunting.py). a, b: a stud,
        "p3:c0", or a part - its free stud nearest the other end. length: the string's, 11, 21, 31 or 41 studs
        (0: the shortest that reaches). flags: how many (None: as many as hang a stud apart). One undo step."""
        from . import bunting as _bt
        mname = self._model_name(model) if model else self.main

        def stud_mid(r):
            # the middle of a stud facing up: a stud's own, or the stud on top of a round plate or tile's body
            # (4073, 6141: "pin" for the R10 body under it - R10x3 R6x4 -, and poles topped with them took no
            # string - round 34's sports day)
            ax = np.asarray(r["axis"], float)
            if float(ax[1]) >= -0.9:
                return None
            if r["what"] == "stud":
                return np.asarray(r["at"], float)
            sp_ = str(r.get("spec") or "")
            m_ = re.search(r"R([\d.]+)x([\d.]+)$", sp_)
            if r["what"] == "pin" and sp_.startswith("cyl:M") and m_ and 5.5 <= float(m_.group(1)) <= 6.5 \
                    and 3.5 <= float(m_.group(2)) <= 5.0:
                top_ = np.asarray(r["at"], float) + ax * float(r["length"]) / 2
                return top_ - ax * float(m_.group(2)) / 2
            return None

        def studs(spec):
            if ":" in str(spec):
                rows = [self.conn_row(spec, model)]
            else:
                rows = self.connectors(spec, model)
                if rows and isinstance(rows[0]["i"], str):
                    raise KeyError(f"{spec} is a placed submodel: name a stud of a part in it (\"p94.p87:c4\")")
            rows = [r for r in rows if stud_mid(r) is not None]
            if not rows:
                raise ValueError(f"{spec}: no stud that faces up - the string's ends sit on studs")
            return [stud_mid(r) for r in rows], rows

        pa_all, ra_ = studs(a)
        pb_all, rb_ = studs(b)
        best = None
        for i, p_ in enumerate(pa_all):
            for j, q_ in enumerate(pb_all):
                d_ = float(np.linalg.norm((p_ - q_)[[0, 2]]))
                if best is None or d_ < best[0]:
                    best = (d_, i, j)
        _, ia, ib = best
        taken = []
        ends_ = [pa_all[ia], pb_all[ib]]
        sits_ = [ra_[ia]["i"] if ":" in str(ra_[ia]["i"]) else f"{a}:c{ra_[ia]['i']}",
                 rb_[ib]["i"] if ":" in str(rb_[ib]["i"]) else f"{b}:c{rb_[ib]['i']}"]
        stacked_ = []
        for e_, (spec, row) in enumerate(((a, ra_[ia]), (b, rb_[ib]))):
            hit = [r for r in self.open_connectors(row["at"], within=3.0, kind="", model=model)
                   if float(np.linalg.norm(np.asarray(r["at"], float) - np.asarray(row["at"], float))) < 1.0
                   and r.get("what") == row["what"]]
            if hit:
                continue
            # (the end of a string already on it - two strings from one post: this one's end goes on the stud on
            # top of that one's end, as the sets tie them; a sports day's designer put a 1 x 2 plate on two poles
            # to take two strings - round 34)
            mid_ = ends_[e_]
            above = []
            for r in self.open_connectors((mid_ - np.array([0.0, 12.0, 0.0])).tolist(), within=16.0, kind="stud",
                                          model=model):
                q_ = np.asarray(r["at"], float)
                if float(np.asarray(r["axis"], float)[1]) < -0.9 and float(np.linalg.norm((q_ - mid_)[[0, 2]])) < 1.0 \
                        and -24.0 < float(q_[1] - mid_[1]) < -1.0:
                    above.append((-float(q_[1]), q_, r["id"]))
            if above:
                _, q_, rid_ = min(above, key=lambda t: t[0])           # (the nearest above it)
                ends_[e_] = q_
                sits_[e_] = rid_
                stacked_.append(rid_)
                continue
            taken.append(f"{spec} ({row['i']})")
        if taken:
            raise ValueError(f"the stud at {' and '.join(taken)} has something on it: an end of the string sits "
                             f"on a free stud")
        if len(stacked_) == 2:
            # a string whose two ends stand over these two: a second would hang right over it
            for r_ in self.models[mname].refs:
                if not (str(r_.name).startswith("bunting_") and not str(r_.name).endswith("_flags.ldr")):
                    continue
                sm_ = self.models.get(r_.name)
                if sm_ is None or len(sm_.refs) < 2:
                    continue
                e2 = [(np.asarray(r_.m, float) @ np.asarray(x_.m, float))[:3, 3] for x_ in (sm_.refs[0], sm_.refs[-1])]
                xz = lambda v: np.asarray(v, float)[[0, 2]]
                if any(all(float(np.linalg.norm(xz(e2[i_]) - xz(ends_[j_]))) < 1.0 for i_, j_ in pr)
                       for pr in (((0, 0), (1, 1)), ((0, 1), (1, 0)))):
                    raise ValueError(f"a string already hangs between these two ({r_.id}): a second would hang "
                                     f"right over it - undo() it, or hang this one to another post")
        pa = ends_[0] - np.array([0.0, _bt.END_UP, 0.0])
        pb = ends_[1] - np.array([0.0, _bt.END_UP, 0.0])
        lengths = [int(length)] if length else sorted(_bt.STRINGS)
        if any(n_ not in _bt.STRINGS for n_ in lengths):
            raise ValueError(f"length: {', '.join(map(str, sorted(_bt.STRINGS)))} studs (the braided strings with "
                             f"end studs that are made)")
        laid, err = None, None
        for n_ in lengths:
            try:
                laid = (n_,) + _bt.lay(pa, pb, n_)
                break
            except ValueError as e:
                err = e
        if laid is None:
            raise ValueError(str(err) + ("" if length else " - the longest string made is 41 studs: nearer studs"))
        n_, pieces, sag, arc = laid
        # (why a longer string than the ends' distance looked for: a planner's lamps 21 studs apart took the 31, as
        # the 21 reaches 20, and it sagged 188 LDU into the ground - round 34)
        why_len = None
        m_r = re.search(r"reaches ([\d.]+) studs from end to end and these end studs are ([\d.]+) apart", str(err or ""))
        if not length and m_r and float(m_r.group(2)) - float(m_r.group(1)) <= 3.0:
            # (only where the shorter string missed by a stud or two: ends 20 studs apart taking the 21 after the 11
            # is no news)
            why_len = (f"{err}: the {n_}-stud string hangs instead, {round(sag, 1)} LDU down at its middle (ends "
                       f"{float(m_r.group(2)) - float(m_r.group(1)):g} stud{'s' if float(m_r.group(2)) - float(m_r.group(1)) != 1 else ''} "
                       f"nearer take the shorter one taut)")
        part = _bt.STRINGS[n_][0]
        fname_ = self._part_name(flag)
        cs_ = [c for c in self.connectors(fname_) if c["what"] == "clip"]
        if not cs_:
            raise ValueError(f"{flag} has no clip to hang on the string by (44676a, 80324, 2335 have)")
        ax_ = np.asarray(cs_[0]["axis"], float)
        line_ = [c for c in cs_ if abs(abs(float(np.asarray(c["axis"], float) @ ax_)) - 1.0) < 1e-3]
        mids = np.array([np.asarray(c["at"], float) for c in line_])
        clip_mid = mids.mean(0)
        span_ = float(np.ptp(mids @ ax_)) + 8.0
        f_ = self.lib.file(fname_)
        lo_, hi_ = self.lib.flat(fname_).bbox() if f_ is not None else (np.zeros(3), np.zeros(3))
        body = (np.asarray(lo_, float) + np.asarray(hi_, float)) / 2 - clip_mid
        if isinstance(colors, str):
            colors = [c_.strip() for c_ in colors.split(",") if c_.strip()]
        cols = [self._color(c_) for c_ in (colors or ["Red"])]
        n_fl = int(flags) if flags is not None else max(0, int((arc["S"] - 12.0) // (span_ + 20.0)))
        poses = _bt.flag_poses(arc, n_fl, ax_, body, clip_mid, span_) if n_fl > 0 else []
        k = 1
        while self._model_name(f"bunting_{k}") in self.models:
            k += 1
        try:
            # (how high it hangs, said: a campus's planner read sag_ldu 0 and saw the strings head-high in a
            # picture - they were 26 plates up, found only by listing the flags' places; round 35)
            _, _, _, hi_t = self._boxes(mname)
            ok_t = np.isfinite(hi_t).all(1)
            table_ = float(hi_t[ok_t, 1].max()) if ok_t.any() else None
        except Exception:
            table_ = None
        self._snapshot()                                   # the string and its flags are one undo step
        name = self.new_model(f"bunting_{k}", snapshot=False)
        sub = self.models[name]
        sub.loaded = True
        sub.header = [f"0 {self.lib.file(part + '.dat').title if self.lib.file(part + '.dat') else part} (hung) {k}",
                      f"0 Name: {name}", "0 Author: brickcad", "0 !LDRAW_ORG Unofficial_Model",
                      f"0 !LDCAD GENERATED [generator=brickcad flex] [part={part}]"]
        col = self._color(color if color is not None else 0)
        for nm, M in pieces:
            self._n += 1
            sub.refs.append(Ref(f"p{self._n}", nm, col, M, 1))
        rid = self._add_raw(name, MAIN, np.eye(4), model)
        out = dict(id=rid, submodel=name, string=part, title=sub.header[0][2:], length_studs=n_,
                   ends_apart_studs=round(float(np.linalg.norm(pb - pa)) / 20.0, 1), sag_ldu=round(sag, 1),
                   sits_on=sits_)
        if table_ is not None and pieces:
            low_ = table_ - max(float(np.asarray(M, float)[1, 3]) for _, M in pieces)
            out["hangs_at"] = dict(lowest_ldu=round(low_, 1), plates=round(low_ / 8.0, 1),
                                   what="the string's lowest point above the model's lowest (its flags hang below it): "
                                        "a figure standing on a plate there reaches 13 plates up to the top of its head")
        if why_len:
            out["why_this_length"] = why_len
        if stacked_:
            out["on_a_string_end"] = dict(studs=stacked_, what="the stud there had another string's end on it: this "
                                          "one's end sits on the stud on top of that end, as two strings are tied "
                                          "to one post in the sets")
        if poses:
            fsub = self.new_model(f"bunting_{k}_flags", snapshot=False)
            fm = self.models[fsub]
            fm.loaded = True
            for j, M in enumerate(poses):
                self._n += 1
                fm.refs.append(Ref(f"p{self._n}", fname_, cols[j % len(cols)], M, 1))
            fid = self._add_raw(fsub, MAIN, np.eye(4), model)
            tm = self.models[mname]
            self._poses(tm)
            tm.loose_ok[fid] = f"flags hung by their clips on the string {rid}"
            out.update(flags_id=fid, flags_submodel=fsub, flags=len(poses), flag=fname_[:-4],
                       colours=[self.lib.colours.name(c_) for c_ in cols])
        out["note"] = ("the string is drawn as it hangs and counted in the parts list as its part; like a hose it "
                       "takes no part in the checks. The flags are parts like any other, hung by their clips "
                       "(noted as meant to hang loose: the checks do not see the string they hold on)")
        return out

    def tread(self, around, link: str = "57518", color=None, links: int | None = None,
              model: str | None = None, step: int | None = None) -> dict:
        """A tread or a chain laid round its wheels, link by link (tread.py): `around` the ids of the sprockets
        (for the wide tread links 57518 / 88323) or gears (for the chain link 3711 and the narrow tread link
        3873) it runs round, on parallel axles in one plane. Made as a submodel placed once - its links are
        parts like any other - with as many links as go round (links=: so many)."""
        from . import tread as _tr
        from .gears import Gears
        from .ldraw import base_name
        mname = self._model_name(model) if model else self.main
        insts, owners = self._instances_of(mname)
        scope = self.doc().scope
        an = self.an
        known = "57518 and 88323: the wide tread links, on the sprockets 57519, 57520, 42529; 3711: the chain " \
                "link, and 3873: the narrow tread link, on gears"
        try:
            lname = self._part_name(link)
        except KeyError:
            raise KeyError(f"unknown link {link!r} ({known})") from None
        lf = self.lib.file(lname)
        frame = _tr.link_frame(self.connectors(lname)) if lf is not None and role(lname, lf, self.lib) == "chain" \
            else None
        if frame is None:
            raise ValueError(f"{link} is no link of a tread or chain ({known})")
        b0, pitch, A = frame
        if isinstance(around, str):
            around = [around]
        around = list(dict.fromkeys(around))
        if len(around) < 2:
            raise ValueError("a tread goes round two wheels at least: around=[the ids of its sprockets or gears]")
        gears = Gears(an)
        wheels = []
        for rid in around:
            ks = [k for k, o in enumerate(owners) if o == rid]
            if len(ks) != 1:
                raise KeyError(f"no part {rid!r}" if not ks else
                               f"{rid} is a placed submodel: name the wheel in it (\"{owners[ks[0]]}\"...)")
            ins = insts[ks[0]]
            pk = an.kind_of(ins, scope)
            g = gears.of(ins, scope)
            Rm, t = ins.m[:3, :3], ins.m[:3, 3]
            stem = base_name(ins.part).removesuffix(".dat").lower()
            if pk.kind == "sprocket" and pk.axis is not None:
                if abs(pitch - _tr.WIDE_PITCH) > 1.0:
                    raise ValueError(f"{rid} ({stem}) is a sprocket for the wide tread links 57518 and 88323: "
                                     f"{lname[:-4]} runs on gears")
                teeth = _tr.SPROCKET_TEETH.get(stem) or max(3, round(2 * math.pi * (pk.r_out - 2.0) / pitch))
                wheels.append(dict(id=rid, c=Rm @ pk.center + t, u=Rm @ pk.axis, n=teeth, teeth=teeth))
            elif g is not None and g.kind == "gear":
                ring = max(g.rings, key=lambda r_: r_.r_pitch)
                if abs(pitch - _tr.CHAIN_PITCH) > 1.0:
                    raise ValueError(f"{rid} ({stem}) is a gear: the chain link 3711 and the narrow tread link "
                                     f"3873 run on gears - {lname[:-4]} wants the sprockets 57519, 57520 or 42529")
                if ring.n % 2 or ring.n < 8:
                    raise ValueError(f"{rid} ({stem}) has {ring.n} teeth: a link takes two of them, so a chain "
                                     f"wants a gear with an even number of teeth, 8 at least")
                wheels.append(dict(id=rid, c=Rm @ g.center + t, u=Rm @ g.axis, n=ring.n // 2, teeth=ring.n))
            else:
                raise ValueError(f"{rid} ({stem}: {an.title_of(ins, scope)}) has no teeth for a tread or a chain: "
                                 f"name sprockets (57519, 57520, 42529) for tread links, gears for chain links")
        for w in wheels:
            w["u"] = w["u"] / np.linalg.norm(w["u"])
            w["r"] = pitch / (2.0 * math.sin(math.pi / w["n"]))
        u = wheels[0]["u"]
        if u[int(np.argmax(np.abs(u)))] < 0:
            u = -u
        for w in wheels[1:]:
            if abs(float(w["u"] @ u)) < 0.999:
                raise ValueError(f"{w['id']} turns about another line than {wheels[0]['id']}: the wheels of one "
                                 f"tread stand on parallel axles")
        off = [float((w["c"] - wheels[0]["c"]) @ u) for w in wheels]
        if max(off) - min(off) > 4.0:
            far = int(np.argmax(np.abs(off)))
            raise ValueError(f"the wheels are not in one plane: {wheels[far]['id']} stands {abs(off[far]):.1f} LDU "
                             f"along the axles from {wheels[0]['id']} (the two sides of a vehicle are two treads)")
        e1 = np.cross(u, [0.0, 1.0, 0.0])
        if np.linalg.norm(e1) < 0.3:
            e1 = np.cross(u, [1.0, 0.0, 0.0])
        e1 = e1 / np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        o = wheels[0]["c"] + u * float(np.mean(off))
        C = [np.array([float((w["c"] - o) @ e1), float((w["c"] - o) @ e2)]) for w in wheels]
        R = [w["r"] for w in wheels]
        N = [w["n"] for w in wheels]
        laid = _tr.lay(C, R, N, pitch, links or None)
        if laid is None:
            raise ValueError("there is no way round these wheels: two of them stand on one line of axles, or one "
                             "lies inside another")
        n, total = laid["n"], laid["total"]
        if n < laid["least"]:
            raise ValueError(f"{n} links are {(total - n) * pitch:.1f} LDU short of the way round "
                             f"({total * pitch:.1f} LDU: {laid['least']} links at least)")
        H = [o + e1 * p[0] + e2 * p[1] for p in laid["points"]]
        k = 1
        stem_ = "chain" if pitch < 20 else "tread"
        while self._model_name(f"{stem_}_{k}") in self.models:
            k += 1
        self._snapshot()                                   # the whole loop is one undo step
        name = self.new_model(f"{stem_}_{k}", snapshot=False)
        sub = self.models[name]
        sub.loaded = True
        sub.header = [f"0 {stem_} {k}: {n} links of {lname[:-4]}", f"0 Name: {name}", "0 Author: brickcad",
                      "0 !LDRAW_ORG Unofficial_Model",
                      f"0 !BRICKCAD TREAD [link={lname[:-4]}] [round={','.join(w['id'] for w in wheels)}]"]
        col = self._color(color if color is not None else 0)
        for i in range(n):
            h0, h1 = H[i], H[(i + 1) % n]
            t = (h1 - h0) / np.linalg.norm(h1 - h0)
            Rm = np.column_stack([t, u, np.cross(t, u)]) @ A.T
            m = np.eye(4)
            m[:3, :3] = Rm
            m[:3, 3] = h0 - Rm @ b0
            self._n += 1
            sub.refs.append(Ref(f"p{self._n}", lname, col, m, 1))
        rid = self._add_raw(name, MAIN, np.eye(4), mname, step)
        slack = (n - total) * pitch
        out = dict(id=rid, submodel=name, links=n, link=lname[:-4], pitch_ldu=round(pitch, 2),
                   way_round_ldu=round(total * pitch, 1), slack_ldu=round(slack, 1),
                   wheels=[dict(id=wheels[i]["id"], teeth=wheels[i]["teeth"], links_on_it=round(laid["on"][i], 1))
                           for i in sorted(laid["on"])])
        # a wheel the loop is not wrapped round: a straight run lies on it (a roller under a track), or it
        # stands inside the way
        over = [wheels[i]["id"] for i, gap in laid["beside"].items() if gap is not None and gap <= 1.0]
        if over:
            out["runs_over"] = over
        if len(laid["on"]) + len(over) < len(wheels):
            out["not_touched"] = [w["id"] for i, w in enumerate(wheels) if i not in laid["on"] and w["id"] not in over]
        if slack > _tr.TIGHT:
            fit = _tr.tight_fit(C, R, N, pitch, n)
            out["hangs_loose"] = f"the loop is {slack:.1f} LDU longer than its way round: it hangs that loose on " \
                                 f"its upper run (the links are drawn evenly along the way)"
            if fit:
                a_, b_ = wheels[0]["id"], wheels[1]["id"]
                says = []
                for key in ("with", "or_with"):
                    f_ = fit.get(key)
                    if f_:
                        says.append(f"{f_['links']} links with the axles of {a_} and {b_} "
                                    f"{abs(f_['that_is']):.1f} LDU {'further apart' if f_['that_is'] > 0 else 'nearer'} "
                                    f"({f_['axles_apart_ldu']:.1f})")
                out["tight"] = "tight: " + ", or ".join(says)
            else:
                out["tight"] = f"tight: {n} links when the way round is {slack:.1f} LDU longer (a wheel moved " \
                               f"outward), {n - 1} when it is {pitch - slack:.1f} LDU shorter"
        elif slack < -1e-6:
            out["stretched"] = f"the way round is {-slack:.1f} LDU longer than {n} links: within the play of the hinges"
        return out

    def _bend_hose(self, kind, start, end, color, model):
        """A rigid 3 mm hose (Flex-System hose, 75cNN in parts lists) bent between two ends: each tip goes
        into its end connector (an axle hole, a pin hole, a hose clip) and the rest follows a smooth path exactly
        as long as the part. Counted in the BOM as the straight LDraw part of that length."""
        from .flex import RIGID_HOSE, bend_tube
        try:
            n = int(kind.rsplit("_", 1)[1])
            part = RIGID_HOSE[n] + ".dat"
        except (ValueError, KeyError):
            raise KeyError(f"unknown rigid hose {kind!r}: lengths {sorted(RIGID_HOSE)} (rigid_hose_9 is 75c09)")
        f = self.lib.file(part)
        length = 20.0 * n

        def centre(spec):
            return np.asarray(self.conn_row(spec, model)["at"], float) if isinstance(spec, str) else \
                np.asarray(spec[0], float)

        def tip(spec, other):
            if not isinstance(spec, str):
                return np.asarray(spec[0], float), np.asarray(spec[1], float)
            c = self.conn_row(spec, model)
            a = np.asarray(c["axis"], float)
            a = a / max(np.linalg.norm(a), 1e-9)
            if float((other - np.asarray(c["at"], float)) @ a) < 0:
                a = -a                                # a through hole: leave by the mouth that faces the other end
            mouth = np.asarray(c["at"], float) + a * float(c["length"]) / 2
            return mouth - a * min(float(c["length"]), 10.0), a      # half a stud into the hole
        p0, t0 = tip(start, centre(end))
        p3, t3 = tip(end, centre(start))
        segs, L = bend_tube(length, p0, t0, p3, t3)
        k = 1
        while self._model_name(f"{kind}_{k}") in self.models:
            k += 1
        self._snapshot()
        name = self.new_model(f"{kind}_{k}", snapshot=False)
        sub = self.models[name]
        sub.loaded = True
        sub.header = [f"0 {f.title} (bent) {k}", f"0 Name: {name}", "0 Author: brickcad",
                      "0 !LDRAW_ORG Unofficial_Model",
                      f"0 !LDCAD GENERATED [generator=brickcad flex] [part={part[:-4]}]"]
        col = self._color(color if color is not None else 0)
        for nm, c, m in segs:
            self._n += 1
            sub.refs.append(Ref(f"p{self._n}", nm, col if c == 16 else c, m, 1))
        rid = self._add_raw(name, MAIN, np.eye(4), model)
        return dict(id=rid, submodel=name, part=part[:-4], title=f.title, segments=len(segs), length_ldu=round(L, 1),
                    ends_apart=round(float(np.linalg.norm(p3 - p0)), 1),
                    note="drawn bent; counted in the BOM as its straight part; it takes no part in collision "
                         "checks")

    def _bend_flex(self, kind, start, end, color, model):
        """A flexible axle bent between two ends: its tips go into the end connectors (a pin's or a beam's
        hole) and the rest follows a smooth path exactly as long as the part."""
        from .flex import BENDABLE, bend
        part = BENDABLE[kind]
        f = self.lib.file(part)
        lo, hi = self.doc().scope.flat(part).bbox()
        x0, x1 = float(lo[0]), float(hi[0])

        def tip(spec):
            p, a = self._end(spec, model)          # the connector's outer end, pointing out of it
            if isinstance(spec, str):
                c = self.conn_row(spec, model)
                depth = min(float(c["length"]), 20.0)    # the tip goes in (a skinny tip is 20 long)
                p = p - a * depth
            return p, a
        p0, t0 = tip(start)
        p3, t3 = tip(end)
        segs, L = bend([(r.color, r.m, r.name) for r in f.refs], x0, x1, p0, t0, p3, t3)
        k = 1
        while self._model_name(f"{kind}_{k}") in self.models:
            k += 1
        self._snapshot()
        name = self.new_model(f"{kind}_{k}", snapshot=False)
        sub = self.models[name]
        sub.loaded = True
        # (the holes its tips are in, by name: a part that hangs on a flexible axle alone is held by it, and no
        # connector of the drawn run says so - motion._on_a_flexible_axle reads this)
        ends_ = f" [ends={start} {end}]" if isinstance(start, str) and isinstance(end, str) else ""
        sub.header = [f"0 {f.title} (bent) {k}", f"0 Name: {name}", "0 Author: brickcad",
                      "0 !LDRAW_ORG Unofficial_Model",
                      f"0 !LDCAD GENERATED [generator=brickcad flex] [part={part[:-4]}]{ends_}"]
        col = self._color(color if color is not None else 0)
        for nm, c, m in segs:
            self._n += 1
            sub.refs.append(Ref(f"p{self._n}", nm, col if c == 16 else c, m, 1))
        rid = self._add_raw(name, MAIN, np.eye(4), model)
        return dict(id=rid, submodel=name, part=part, title=f.title, segments=len(segs), length_ldu=round(L, 1),
                    ends_apart=round(float(np.linalg.norm(p3 - p0)), 1),
                    note="drawn bent, as LDraw's flexible axles are; it takes no part in collision checks. A part "
                         "that hangs on its end alone is held by it: check() still lists that part as joined to "
                         "nothing, mechanism() and drive() take it to stay where it is")

    def mosaic(self, image, width: int = 32, tiles: bool = False, model: str | None = None,
               base: bool = True) -> dict:
        """A picture as a mosaic of 1xN plates (or tiles) `width` studs wide, on baseplate-sized plates."""
        from .generate import mosaic
        parts, grid = mosaic(image, self.lib.colours, width, tiles=tiles)
        h, w = grid.shape
        self._snapshot()
        name = self.new_model(f"mosaic_{self._n + 1}", snapshot=False)
        sub = self.models[name]
        sub.loaded = True
        sub.header = [f"0 Mosaic {w} x {h}", f"0 Name: {name}", "0 Author: brickcad", "0 !LDRAW_ORG Unofficial_Model"]
        if base:
            # 16 x 16 plates under the picture (91405 is Plate 16 x 16)
            for bz in range(0, h, 16):
                for bx in range(0, w, 16):
                    m = np.eye(4)
                    m[:3, 3] = [bx * 20 + 160, 8.0, bz * 20 + 160]
                    self._n += 1
                    sub.refs.append(Ref(f"p{self._n}", "91405.dat", 0, m, 1))
        for part, col, m in parts:
            m = m.copy()
            m[1, 3] = 0.0 if base else m[1, 3]
            self._n += 1
            sub.refs.append(Ref(f"p{self._n}", part, col, m, 2))
        rid = self._add_raw(name, MAIN, np.eye(4), model)
        counts = {}
        for part, col, _ in parts:
            counts[part] = counts.get(part, 0) + 1
        return dict(id=rid, submodel=name, size=[w, h], plates=len(parts), by_part=counts,
                    colours=len(set(grid.ravel().tolist())))

    def sculpture(self, mesh_path, width: int = 16, hollow: int = 0, color=71, up: str = "y",
                  model: str | None = None) -> dict:
        """A 3D mesh (OBJ/STL) built from plates, `width` studs across; hollow=N keeps an N-stud shell."""
        from .generate import load_mesh, plates_for, shell, voxelize
        occ = voxelize(load_mesh(mesh_path), width, up)
        if hollow:
            occ = shell(occ, hollow)
        parts = plates_for(occ, self._color(color))
        self._snapshot()
        name = self.new_model(f"sculpture_{self._n + 1}", snapshot=False)
        sub = self.models[name]
        sub.loaded = True
        sub.header = ["0 Sculpture", f"0 Name: {name}", "0 Author: brickcad", "0 !LDRAW_ORG Unofficial_Model"]
        for part, col, m in parts:
            self._n += 1
            layer = int(round(-m[1, 3] / 8))
            sub.refs.append(Ref(f"p{self._n}", part, col, m, layer))
        rid = self._add_raw(name, MAIN, np.eye(4), model)
        st = self.physics(model)["stability"]
        return dict(id=rid, submodel=name, size=list(occ.shape[::-1]), plates=len(parts),
                    stands=st["stands"], floating=len(st["floating"]), pieces=st["pieces"])

    def duplicate(self, ids, by, times: int = 1, model: str | None = None, skip_colliding: bool = True) -> dict:
        """Copy parts `times` times, each copy shifted by `by` (LDU) from the last; colliding copies are
        dropped (skip_colliding) or kept and reported."""
        ids = [ids] if isinstance(ids, str) else list(ids)
        if ids and all("." in str(i) for i in ids):
            # parts inside one placed submodel: copied in that submodel (every copy of it gets them), the shift
            # given in the shown model's axes
            where = {str(i).rsplit(".", 1)[0] for i in ids}
            if len(where) == 1:
                sub, _, F = self.locate(ids[0], model)
                r_ = self.duplicate([str(i).rsplit(".", 1)[1] for i in ids],
                                    (F[:3, :3].T @ np.asarray(by, float)).tolist(), times, sub, skip_colliding)
                top = next(iter(where))
                r_["made"] = [f"{top}.{i}" for i in r_["made"]]
                return r_
        mdl = self.model(model)
        src = [self.find(i, model) for i in ids]
        # (the stickers on the parts copied go with the copies)
        st_ = self.stuck(model)
        src += [self.find(sid, model) for sid, cid in st_.items() if cid in {r.id for r in src} and
                sid not in {r.id for r in src}]
        made, dropped = [], []
        self._snapshot()                                   # all copies are one undo step
        for k in range(1, times + 1):
            new = []
            for r in src:
                m = r.m.copy()
                m[:3, 3] += np.asarray(by, float) * k
                new.append(self._add_raw(r.name, r.color, m, model, r.step))
            twin = {r.id: n_ for r, n_ in zip(src, new)}
            for r in src:
                if r.id in st_ and st_[r.id] in twin:
                    mdl.stuck[twin[r.id]] = twin[st_[r.id]]
            v = self.verdict(new, model)
            if skip_colliding and v["collisions"]:
                mdl.refs = [x for x in mdl.refs if x.id not in set(new)]
                self._doc_cache = None
                dropped.append(k)
            else:
                made += new
        return dict(made=made, dropped_copies=dropped)

    def make_submodel(self, ids, name: str, model: str | None = None) -> dict:
        """Move parts into a new submodel (same frame) and put one reference to it in their place."""
        ids = set([ids] if isinstance(ids, str) else ids)
        mdl = self.model(model)
        st_ = self.stuck(model)
        ids |= {sid for sid, cid in st_.items() if cid in ids}         # (a part's stickers go with it)
        n = self._model_name(name)
        if n in self.models:
            raise ValueError(f"{n} exists")
        unknown = sorted(ids - {r.id for r in mdl.refs})
        if unknown or not ids:
            raise KeyError(f"no parts {unknown} in {mdl.name}" if unknown else "no ids given")
        self._snapshot()
        moved = [r for r in mdl.refs if r.id in ids]
        mdl.refs = [r for r in mdl.refs if r.id not in ids]
        sub = Model(n, refs=moved)
        self.models[n] = sub
        if st_:
            self._poses(sub)
            for sid, cid in st_.items():
                if sid in ids:
                    # (a sticker taken in without its part: stuck to what is behind it in the submodel, if any)
                    if cid in ids:
                        sub.stuck[sid] = cid
                    mdl.stuck.pop(sid, None)
        self._n += 1
        rid = f"p{self._n}"
        mdl.refs.append(Ref(rid, n, MAIN, np.eye(4), min((r.step for r in moved), default=1)))
        self._doc_cache = None
        return dict(submodel=n, id=rid, parts=len(moved),
                    inside={r.id: f"{rid}.{r.id}" for r in moved})   # how check()/seats name them now

    def move_into(self, ids, into: str, model: str | None = None) -> dict:
        """Move parts of a model into a submodel placed in it (a storey, a building of a street) where they stand:
        each keeps its place in the scene and its id (seen from the model: "<into>.<id>" now); a part's stickers
        go with it. Their steps go after the submodel's own, in the order they had. The submodel must stand once.
        (An observatory's builder moved a porch from the main model into its storey by editing the saved file's
        text - round 35.)"""
        ids = set([ids] if isinstance(ids, str) else ids)
        mdl = self.model(model)
        tgt = next((x for x in mdl.refs if x.id == into), None)
        if tgt is None:
            raise KeyError(f"no placed submodel {into!r} in {mdl.name}" + self._inner_hint(into, model))
        sub = self._model_name(tgt.name)
        if sub not in self.models:
            raise ValueError(f"{into} is a part ({tgt.name}), not a placed submodel")
        if into in ids:
            raise ValueError(f"{into} is the submodel the parts go into: it cannot go into itself")
        uses = sum(1 for m_ in self.models.values() for x in m_.refs if self._model_name(x.name) == sub)
        if uses > 1:
            raise ValueError(f"{sub} stands {uses} times: parts put in it would stand in each - own_copy({into!r}) "
                             f"gives this placement a submodel of its own first")
        st_ = self.stuck(model)
        ids |= {sid for sid, cid in st_.items() if cid in ids}         # (a part's stickers go with it)
        unknown = sorted(ids - {x.id for x in mdl.refs})
        if unknown or not ids:
            raise KeyError(f"no parts {unknown[:12]} in {mdl.name} (parts of the model the call works in: "
                           f"model=)" if unknown else "no ids given")

        def places(a_: str, seen: set) -> bool:
            # (whether model a_ places `sub`, at any depth: moved into it, it would hold itself)
            if a_ == sub:
                return True
            if a_ in seen or a_ not in self.models:
                return False
            seen.add(a_)
            return any(places(self._model_name(x.name), seen) for x in self.models[a_].refs)
        for x in mdl.refs:
            if x.id in ids and self._model_name(x.name) in self.models and places(self._model_name(x.name), set()):
                raise ValueError(f"{x.id} places {sub} (at some depth): moved into it, it would hold itself")
        dest = self.models[sub]
        self._snapshot()
        inv = np.linalg.inv(np.asarray(tgt.m, float))
        moved = [x for x in mdl.refs if x.id in ids]
        mdl.refs = [x for x in mdl.refs if x.id not in ids]
        last = max((x.step for x in dest.refs), default=0)
        step_of = {st: last + 1 + k for k, st in enumerate(sorted({x.step for x in moved}))}
        for x in moved:
            x.m = inv @ np.asarray(x.m, float)
            x.step = step_of[x.step]
            x.raw, x.orig = "", None
            dest.refs.append(x)
        if st_:
            self._poses(dest)
            for sid, cid in st_.items():
                if sid in ids:
                    if cid in ids:
                        dest.stuck[sid] = cid
                    mdl.stuck.pop(sid, None)
        self._doc_cache = None
        return dict(into=into, submodel=sub, parts=len(moved),
                    inside={x.id: f"{into}.{x.id}" for x in moved},
                    steps=dict(first=min(step_of.values()), last=max(step_of.values()),
                               what=f"their steps in {sub}'s own building: after its own {last}, in the order "
                                    f"they had"))

    def own_copy(self, rid: str, model: str | None = None, name: str | None = None) -> dict:
        """The placed submodel `rid` takes a submodel of its own: a copy of the one it places, under a new name
        (bay_door_2.ldr), its parts under the same ids - so "p432.p49" still names the same hand wheel. What is
        done in it after (a door driven open with apply=True, a recolour, a part added with model=) is done to
        this placement alone. A submodel that stands once is its own already."""
        mdl = self.model(model)
        r = next((x for x in mdl.refs if x.id == rid), None)
        if r is None:
            raise KeyError(f"no placed submodel {rid!r} in {mdl.name}" + self._inner_hint(rid, model))
        sub = self._model_name(r.name)
        if sub not in self.models:
            raise ValueError(f"{rid} is a part ({r.name}), not a placed submodel")
        uses = sum(1 for m_ in self.models.values() for x in m_.refs if self._model_name(x.name) == sub)
        if uses <= 1:
            return dict(id=rid, submodel=sub, already_its_own=f"{sub} stands once: what is done in it is done to "
                                                              f"this placement alone")
        if name:
            new = self._model_name(name)
            if new in self.models:
                raise ValueError(f"{new} exists")
        else:
            base = sub[:-4] if sub.endswith((".ldr", ".mpd", ".dat")) else sub
            k = 2
            while f"{base}_{k}.ldr" in self.models:
                k += 1
            new = f"{base}_{k}.ldr"
        self._snapshot()
        cp = copy.deepcopy(self.models[sub])
        cp.name, cp.display = new, ""
        cp.header = [f"0 Name: {new}" if h.strip().lower().startswith("0 name:") else h for h in (cp.header or [])]
        self.models[new] = cp
        r.name = new
        self._doc_cache = None
        return dict(id=rid, was=sub, now=new, others_still_place=dict(submodel=sub, times=uses - 1),
                    ids="its parts keep their ids: " + (f"{rid}.{cp.refs[0].id} is still {rid}.{cp.refs[0].id}"
                                                        if cp.refs else "(it has none)"))

    def flatten(self, rid: str, model: str | None = None, step: int | None = None) -> dict:
        """Dissolve a placed submodel into its parent: its parts take its place (same world poses) as the
        parent's own parts, with new ids; the submodel's definition stays (other copies of it are untouched).
        step: the step to give them (default: the placed submodel's step). One undo step."""
        mdl = self.model(model)
        ref = self.find(rid, model)
        sub = self._model_name(ref.name)
        if sub not in self.models:
            raise KeyError(f"{rid} is a part ({ref.name}), not a placed submodel")
        self._snapshot()
        M = np.asarray(ref.m, float)
        st = step if step is not None else ref.step
        mdl.refs = [r for r in mdl.refs if r.id != rid]
        new = {}
        for r in self.models[sub].refs:
            col = ref.color if r.color == MAIN and ref.color != MAIN else r.color
            new[r.id] = self._add_raw(r.name, col, M @ np.asarray(r.m, float), model=mdl.name, step=st)
        for sid, cid in self.stuck(sub).items():
            if sid in new and cid in new:
                self._poses(mdl)
                mdl.stuck[new[sid]] = new[cid]
        self._doc_cache = None
        return dict(flattened=rid, submodel=sub, parts=len(new), ids=new, step=st)

    def mirror(self, ids, axis: str = "x", at: float = 0.0, model: str | None = None, into: str | None = None,
               step=None) -> dict:
        """Mirrored copies of parts across the plane axis=at (e.g. x=0 for the other side of a car).
        Each copy is the same part turned to match the mirror image, or its left/right counterpart.
        step: the step of the copies - a number for all, or {source step: new step}; default the sources'."""
        ids = [ids] if isinstance(ids, str) else list(ids)
        ax = "xyz".index(axis)
        F = np.eye(3); F[ax, ax] = -1
        made, unmatched = [], []
        st_ = self.stuck(model)
        stickers_ = [sid for sid in st_ if st_[sid] in set(ids) or sid in set(ids)]
        # (and one on no part: a sticker all the same - its picture the right way round)
        own_ = {r.id: r.name for r in self.model(model).refs}
        stickers_ += [i for i in ids if i not in set(stickers_) and i in own_ and self._is_sticker(own_[i])]
        ids = [i for i in ids if i not in set(stickers_)]
        twin = {}
        self._snapshot()                                   # one undo step for the whole mirror
        for rid in ids:
            r = self.find(rid, model)
            want = self._mirror_points(r.name, r.m, F, ax, at)
            got = None
            for name in [r.name] + self._counterparts(r.name):
                sig, samp = self._part_points(name, n=5000)       # dense: the image is compared against it
                # how near the part's own surface lies to these samples: what a perfect match looks like. (One
                # limit of 1.2 LDU for every part: a rim and its tyre came back "unmatched" - parts so large that
                # their own samples lie 1.7 from each other - and so did every panel above some 35,000 LDU^2)
                floor_ = _cloud_near(self._part_points(name, n=300)[1], samp) if len(samp) else 0.0
                best = None
                for flip in range(3):
                    B = np.eye(3); B[flip, flip] = -1
                    R = F @ r.m[:3, :3] @ B
                    t = r.m[:3, 3].copy(); t[ax] = 2 * at - t[ax]
                    if not _cloud_match(sig @ R.T + t, want[0], tol=1.0):
                        continue
                    # the turn that fits the image best, not the first that passes: an axle pin turned end for
                    # end passes too (its two ends differ by less than the threshold on average) and was taken -
                    # pin end in the axle hole, no warning (stages J and K)
                    d = _cloud_near(want[1], samp @ R.T + t)
                    if d < max(1.2, floor_ + 0.45) and (best is None or d < best[0] - 1e-6):
                        best = (d, name, R, t)
                if best:
                    got = best[1:]
                    break
            if got is None:
                got = self._mirror_another_way(r, F, ax, at)
            if got is None:
                unmatched.append(rid)
                continue
            m = np.eye(4); m[:3, :3], m[:3, 3] = got[1], got[2]
            stp = step.get(r.step, r.step) if isinstance(step, dict) else (step if step is not None else r.step)
            made.append(self._add_raw(got[0], r.color, m, into or model, stp))
            twin[rid] = made[-1]
        for sid in stickers_:
            # a sticker: on the mirror image of its face, its picture the right way round (not a mirror image)
            r = self.find(sid, model)
            R0 = np.asarray(r.m, float)[:3, :3]
            n_, u_ = F @ -R0[:, 1], F @ R0[:, 2]
            m = np.eye(4)
            m[:3, 0], m[:3, 1], m[:3, 2] = np.cross(u_, n_), -n_, u_
            m[:3, 3] = r.m[:3, 3]
            m[ax, 3] = 2 * at - m[ax, 3]
            # (its x runs the other way now: a sticker whose picture lies off its origin - some of LDraw's -
            # is put back over the mirror image of where it was)
            fl_ = self.doc().scope.flat(r.name)
            if fl_ is not None and len(fl_.tris):
                lo_, hi_ = fl_.bbox()
                m[:3, 3] -= 2 * float(lo_[0] + hi_[0]) / 2 * m[:3, 0]
            stp = step.get(r.step, r.step) if isinstance(step, dict) else (step if step is not None else r.step)
            new_ = self._add_raw(r.name, r.color, m, into or model, stp)
            made.append(new_)
            cid = st_.get(sid)
            if cid in twin:
                tgt = self.model(into or model)
                self._poses(tgt)
                tgt.stuck[new_] = twin[cid]
        return dict(made=made, unmatched=unmatched, **({"stickers": len(stickers_)} if stickers_ else {}))

    def _gears_off(self, insts, ka, kb, na, nb, scope):
        """Two toothed parts that run into each other, taken as gears: what is off between them - too close
        for their teeth, a bevel too near the other one's axle (gears.find_meshes' near miss, with the parts'
        ids) - or None: not two gears, in mesh, or nothing that a gear's place would explain."""
        from .gears import Gears, find_meshes
        try:
            gears = getattr(self.an, "_gears", None)
            if gears is None:
                gears = self.an._gears = Gears(self.an)
            if gears.of(insts[ka], scope) is None or gears.of(insts[kb], scope) is None:
                return None
            meshes, near = find_meshes([insts[ka], insts[kb]], scope, gears)
        except Exception:
            return None
        if meshes or not near:
            return None
        a_, b_, w = near[0]
        return w.replace("{a}", (na, nb)[a_]).replace("{b}", (na, nb)[b_])

    def _mirror_another_way(self, r, F, ax, at):
        """The mirror image of a part that is its own mirror image in a way the three turns above do not
        find - (name, R, t), or None:
        a hole open at both ends that the part data writes from one of its faces (the axle hole of an L-shaped
        or a bent beam, an actuator's eye) is the same hole seen from the other - by the points of its one end
        the beam was "not its own mirror image", and half a car body came back without its bent beams;
        a part that lies off its own origin, mirrored in the middle of its box, not in its origin;
        and a corner (a plate, a brick, a slope that goes round a corner), mirrored across its diagonal.
        A part whose own corners are the same after the reflection, every one of them to half an LDU, is taken
        at once (the middles of its triangles are not asked: a four-sided face is cut along one diagonal, its
        image along the other) - plates of sixteen studs and more were "not their own mirror images" by half
        an LDU of sampling. In its middle or across a diagonal nothing less is taken: a corner panel with a
        print on one wall is like its image on average, with the print on the other wall. Through its origin
        a part may also pass what the turns above have to pass, with its open holes counted from both ends,
        no less: a tractor's tyre, whose lugs are half a pitch round in its mirror image, is still left to
        the designer."""
        f = self.doc().scope.flat(r.name)
        if f is None or not len(f.tris):
            return None
        lo, hi = f.bbox()
        c = (np.asarray(lo, float) + np.asarray(hi, float)) / 2.0
        flips = []
        for i in range(3):
            B = np.eye(3); B[i, i] = -1
            flips.append(B)
        ways = [(B, np.zeros(3), False) for B in flips]                             # ... through its origin
        ways += [(B, c - B @ c, True) for B in flips if float(np.abs(c - B @ c).max()) > 0.01]   # ... its middle
        for i, j in ((0, 1), (0, 2), (1, 2)):                                       # ... across a diagonal
            for sg in (1.0, -1.0):
                B = np.eye(3); B[i, i] = B[j, j] = 0.0; B[i, j] = B[j, i] = sg
                ways.append((B, c - B @ c, True))
        want = self._mirror_points(r.name, r.m, F, ax, at, both_ends=True)
        sig, samp = self._part_points(r.name, n=5000, both_ends=True)
        floor_ = _cloud_near(self._part_points(r.name, n=300)[1], samp) if len(samp) else 0.0
        verts = np.unique(np.round(f.tris.reshape(-1, 3), 3), axis=0)
        best = None
        for B, d, corners_only in ways:
            R = F @ r.m[:3, :3] @ B
            t = r.m[:3, 3] + r.m[:3, :3] @ d
            t[ax] = 2 * at - t[ax]
            if _cloud_into(verts @ B.T + d, verts, 0.5):
                return r.name, R, t                           # its own corners, every one
            if corners_only or not _cloud_match(sig @ R.T + t, want[0], tol=1.0):
                continue
            dd = _cloud_near(want[1], samp @ R.T + t)
            if dd < max(1.2, floor_ + 0.45) and (best is None or dd < best[0] - 1e-6):
                best = (dd, r.name, R, t)
        return best[1:] if best else None

    def _part_points(self, name, n=600, both_ends=False):
        """Box corners and connector origins/tips (must match exactly), then area-weighted surface samples
        (must match on average): enough to tell a part from its mirror image. both_ends: a hole open at both
        ends counts from either."""
        scope = self.doc().scope
        f = scope.flat(name)
        if f is None or not len(f.tris):
            return np.zeros((0, 3)), np.zeros((0, 3))
        lo, hi = f.bbox()
        pts = [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        for i, c in enumerate(self.an.cdb.of(name, scope)):
            pts.append(c.origin)
            if not c.center:                      # a centred connector looks the same both ways round
                pts.append(c.origin + c.axis * 3)
                if (both_ends and c.kind == "cyl" and not c.male and c.total > 6.0
                        and not any(self.an.hole_closed(name, scope, i))):
                    pts.append(c.origin + c.axis * c.total)
                    pts.append(c.origin + c.axis * (c.total - 3))
        t = f.tris
        area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        rng = np.random.default_rng(0)
        k = rng.choice(len(t), size=n, p=area / area.sum())
        u, v = rng.random(len(k)), rng.random(len(k))
        sw = u + v > 1
        u[sw], v[sw] = 1 - u[sw], 1 - v[sw]
        samp = t[k, 0] + (t[k, 1] - t[k, 0]) * u[:, None] + (t[k, 2] - t[k, 0]) * v[:, None]
        return np.array(pts), samp

    def _mirror_points(self, name, m, F, ax, at, both_ends=False):
        out = []
        for pts in self._part_points(name, n=300, both_ends=both_ends):
            w = pts @ m[:3, :3].T + m[:3, 3]
            w[:, ax] = 2 * at - w[:, ax]
            out.append(w)
        return out

    def _mirror_pairs(self) -> dict:
        """Counterparts declared in the shadow library (MIRROR_INFO counterPart=...), both ways."""
        if getattr(self.lib, "_mirror_pairs", None) is None:
            import re as _re
            pairs = {}
            for key, path in self.lib.shadow_index.items():
                try:
                    txt = path.read_text(errors="replace")
                except OSError:
                    continue
                m_ = _re.search(r"MIRROR_INFO[^\n]*counterPart=([^\]\s]+)", txt)
                if m_ and m_.group(1) not in ("self", "auto", "static"):
                    other = norm_name(m_.group(1))
                    pairs.setdefault(key, set()).add(other)
                    pairs.setdefault(other, set()).add(key)
            self.lib._mirror_pairs = pairs
        return self.lib._mirror_pairs

    def _counterparts(self, name):
        f = self.doc().scope.file(name)
        if f is None:
            return []
        declared = sorted(self._mirror_pairs().get(norm_name(name), ()))
        if f.alias_of and self.lib.file(f.alias_of) is not None:
            return declared + [f.alias_of] + self._counterparts(f.alias_of)
        if declared:
            return declared
        t = f.title
        for a, b in (("Left", "Right"), ("Right", "Left")):
            if a in t:
                want = t.replace(a, b)
                from .catalog import Catalog
                cat = getattr(self, "_cat", None) or Catalog(self.lib)
                self._cat = cat
                return [e["part"] + ".dat" for e in cat.entries if e["title"] == want][:3]
        return []

    def changes(self, since: int, model: str | None = None) -> dict:
        """What changed since revision `since`: added, removed, moved, recoloured parts."""
        old_models = self._hist.get(since)
        if old_models is None:
            if since == self.rev:
                old_models = self.models
            else:
                return dict(error=f"revision {since} is too old (kept: {sorted(self._hist)[:3]}...)", rev=self.rev)
        mname = self._model_name(model) if model else self.main
        old = {r.id: r for r in old_models.get(mname, Model(mname)).refs}
        new = {r.id: r for r in self.models[mname].refs}
        moved = [i for i in new if i in old and not np.allclose(new[i].m, old[i].m, atol=1e-3)]
        recol = [i for i in new if i in old and new[i].color != old[i].color]
        return dict(rev=self.rev, since=since,
                    added=[dict(id=i, part=new[i].name, at=[round(float(v), 1) for v in new[i].m[:3, 3]])
                           for i in new if i not in old],
                    removed=[dict(id=i, part=old[i].name) for i in old if i not in new],
                    moved=[dict(id=i, by=[round(float(v), 1) for v in new[i].m[:3, 3] - old[i].m[:3, 3]],
                                turned=not np.allclose(new[i].m[:3, :3], old[i].m[:3, :3], atol=1e-3)) for i in moved],
                    recoloured=[dict(id=i, colour=self.lib.colours.name(new[i].color)) for i in recol])

    def _nearest_made(self, code: int, made) -> int | None:
        """Of the colours `made` (codes), the one that looks nearest the colour `code` (CIE Lab), clear with clear
        and solid with solid; None when there is none such or the colour is not in the table."""
        try:
            from .generate import _lab
            by = self.lib.colours.by_code
            me = by.get(int(code))
            if me is None:
                return None
            cand = [int(c) for c in made if int(c) in by and int(c) != int(code)
                    and (by[int(c)].alpha < 255) == (me.alpha < 255)]
            if not cand:
                return None
            l0 = _lab(me.rgb)
            return min(cand, key=lambda c: (round(float(np.sum((_lab(by[c].rgb) - l0) ** 2)), 6), c))
        except Exception:
            return None

    def _never_made_in(self, insts) -> dict | None:
        """The parts among these that no set inventory has in the colour they are placed in. (Said by review()
        alone, a body was built of panels in a colour they never came in before its designer read it; the
        placing call says it now, while the part is in hand.)"""
        try:
            cat = self.__dict__.get("_cat")
            if cat is None:
                from .catalog import Catalog
                cat = self.__dict__["_cat"] = Catalog(self.lib)
            rows, seen = [], set()
            for ins in insts:
                nm = ins.part[:-4] if ins.part.lower().endswith(".dat") else ins.part
                if (nm, ins.color) in seen or ins.color in (16, 24):
                    continue
                seen.add((nm, ins.color))
                made = cat.colours_of(nm)
                if made and ins.color not in made:
                    best = sorted(made.items(), key=lambda kv: -kv[1])[:5]
                    row = dict(part=nm, colour=self.lib.colours.name(ins.color),
                               comes_in=[self.lib.colours.name(c) for c, _ in best])
                    near_ = self._nearest_made(ins.color, made)
                    if near_ is not None:
                        row["nearest"] = self.lib.colours.name(near_)
                    rows.append(row)
            if not rows:
                return None
            # (placed all the same, and said so: a bus depot's designer read a figure's torso in Medium_Azure as
            # refused and listed it so; the colour nearest it among those made was not said - round 35)
            return dict(parts=rows[:8], what="no set had this part in this colour - it cannot be bought so (placed "
                                            "all the same). `comes_in`: its commonest colours (colours(part=...) "
                                            "lists all), `nearest`: the one made nearest the colour asked; "
                                            "recolour(ids, color) changes it where it stands")
        except Exception:
            return None

    def _hits_only(self, ids, model: str | None = None) -> list[dict]:
        """verdict(ids, model)["collisions"] alone ({a, b} of each): the same list in the same order, without the
        rest a verdict works out (the holes in line of a part that joins nothing, gears in mesh, a motion's room).
        What a part or a group lowered until it touches (until_contact) asks at each step of its way: a loco of
        106 parts lowered 145 LDU onto its rails asked 164 verdicts, 0.3 s each, two thirds of it on holes in
        line (a station, round 31)."""
        mname = self._model_name(model) if model else self.main
        ids = [ids] if isinstance(ids, str) else list(ids)
        insts, owners = self._parts(mname)
        sub = {k for k, o in enumerate(owners) if o in ids or o.split(".")[0] in ids}
        if not sub:
            raise KeyError("collisions")                 # (a verdict on no parts is an error, with no collisions)
        rep = self._report_about(mname, insts, sub)
        return [dict(a=owners[c.a], b=owners[c.b]) for c in rep.collisions
                if ((c.a in sub) or (c.b in sub)) and c.kind == "collision"][:20]

    def _hits_across(self, ids, model: str | None = None) -> set:
        """The collisions (a, b sorted) between parts `ids` (a submodel placed: all of its parts) and parts
        outside them - what a part or a group that moves until it touches is to stop at. Not those among its own
        parts: a car placed as a submodel whose tyre ran 2 LDU into its arch was lowered 0 LDU onto the road,
        the tyre found at the first step (round 32's street block)."""
        ids = [ids] if isinstance(ids, str) else list(ids)
        mine = set(ids)
        return {tuple(sorted((c_["a"], c_["b"]))) for c_ in self._hits_only(ids, model)
                if (c_["a"] in mine or c_["a"].split(".")[0] in mine) !=
                (c_["b"] in mine or c_["b"].split(".")[0] in mine)}

    def _clear_way(self, ids, u, L: float, model: str | None = None, margin: float = 0.5):
        """For parts `ids` about to slide along u, at most L LDU: a test of how far they have gone (LDU) -> False
        where none of their boxes, shifted that far, reaches a box of a part outside them. There no collision
        with a part outside them can be found: check() only tests pairs whose boxes overlap (Collider.aabbs: the
        corners of a part's bounding box, turned as it lies, 0.1 LDU in), and these are those boxes, unshrunk and
        `margin` LDU bigger - so a step there need not be checked. True wherever one might."""
        mname = self._model_name(model) if model else self.main
        ids = [ids] if isinstance(ids, str) else list(ids)
        insts, owners = self._parts(mname)
        scope = self.doc().scope
        lo = np.full((len(insts), 3), np.inf)
        hi = np.full((len(insts), 3), -np.inf)
        for k, ins in enumerate(insts):
            if ins.role not in ("part", "chain"):
                continue
            f = scope.flat(ins.part)
            if f is None or not len(f.tris):
                continue
            b0, b1 = f.bbox()
            cn = np.array([[x, y, z] for x in (b0[0], b1[0]) for y in (b0[1], b1[1]) for z in (b0[2], b1[2])])
            w = cn @ ins.m[:3, :3].T + ins.m[:3, 3]
            lo[k], hi[k] = w.min(0) - margin, w.max(0) + margin
        ok = np.isfinite(lo).all(1)
        mine = np.array([o in ids or o.split(".")[0] in ids for o in owners], bool)
        M_lo, M_hi = lo[mine & ok], hi[mine & ok]
        S_lo, S_hi = lo[~mine & ok], hi[~mine & ok]
        u = np.asarray(u, float)
        if not len(M_lo) or not len(S_lo):
            return lambda went: False
        U_lo, U_hi = M_lo.min(0), M_hi.max(0)
        W_lo, W_hi = np.minimum(U_lo, U_lo + u * L) - 1.0, np.maximum(U_hi, U_hi + u * L) + 1.0
        near = ((S_lo <= W_hi) & (S_hi >= W_lo)).all(1)
        S_lo, S_hi = S_lo[near], S_hi[near]
        if not len(S_lo):
            return lambda went: False

        def could(went):
            t = u * float(went)
            a_lo, a_hi = M_lo + t, M_hi + t
            c_ = ((S_lo <= a_hi.max(0) + 1.0) & (S_hi >= a_lo.min(0) - 1.0)).all(1)
            if not c_.any():
                return False
            s_lo, s_hi = S_lo[c_], S_hi[c_]
            return bool(((a_lo[:, None, :] <= s_hi[None, :, :]) & (a_hi[:, None, :] >= s_lo[None, :, :])).all(2).any())
        return could

    def verdict(self, ids, model: str | None = None, scene: bool = False) -> dict:
        """What the given parts do in their model now: joints, collisions, whether they join the rest.
        scene=True: and where the model stands in the main model (`in_the_scene`) - for a tool's reply; the
        trials inside a tool (a turn tried, a seat looked for, a dry run) go without it, as before."""
        mname = self._model_name(model) if model else self.main
        ids = [ids] if isinstance(ids, str) else list(ids)
        insts, owners = self._parts(mname)
        # (a placed submodel's parts by its id - "p13", and "p13.p22633", one placed inside it)
        ids_, pre_ = set(ids), tuple(str(i) + "." for i in ids)
        sub = {k for k, o in enumerate(owners) if o in ids_ or o.startswith(pre_)}
        if not sub:
            # (a submodel placed as soon as it is made has no parts yet: nothing to say of it - "error: no parts
            # ['p3']" read as a failure to the designer who placed it as lift_off's help says to; round 32)
            mdl_ = self.models[mname]
            empty = [i for i in ids if any(r_.id == i and self._model_name(r_.name) in self.models
                                           and not self.models[self._model_name(r_.name)].refs for r_ in mdl_.refs)]
            if empty and len(empty) == len(ids):
                return dict(empty_submodel=empty, what="no parts in it yet: what it joins is said once it has some")
            return dict(error=f"no parts {ids}")
        rep = self._report_about(mname, insts, sub)
        own = lambda k: owners[k]
        js = {}
        for j in rep.joints:
            if (j.a in sub) == (j.b in sub):
                continue
            other = own(j.b) if j.a in sub else own(j.a)
            k = j.kind if j.exact else f"{j.kind}~{round(j.err, 1)}"
            js.setdefault(other, {}).setdefault(k, 0)
            js[other][k] += 1
        cols = [dict(a=own(c.a), b=own(c.b), kind=c.kind, depth=c.depth, at=[round(float(v), 1) for v in c.point],
                     **({"why": "stop or collar pushed into the hole"} if c.note == "blocked" else
                        {"why": c.note} if c.note.startswith(("axle turned", "a shaft through", "a shaft drawn off")) else {}))
                for c in rep.collisions if (c.a in sub) or (c.b in sub)]
        for c_, c in list(zip(cols, [c for c in rep.collisions if (c.a in sub) or (c.b in sub)]))[:8]:
            if c_["kind"] == "collision" and "why" not in c_:
                try:
                    w_ = _stud_without_hole(self.an, self.doc().scope, insts[c.a], insts[c.b], c_["a"], c_["b"], c.point)
                except Exception:
                    w_ = ""
                if w_:
                    c_["why"] = w_
        main_piece = rep.pieces[0] if rep.pieces else []
        joined = bool(sub & set(main_piece)) and len(rep.pieces) > 0
        warn = [f"{own(j.a)}-{own(j.b)}: a stop or collar is {j.clash_depth:.1f} LDU inside the hole"
                for j in rep.joints if ((j.a in sub) != (j.b in sub)) and j.exact and j.clash_depth > 0.5]
        # not joined to anything yet: say whether that is a part waiting for its pins (holes in line with
        # another part's) or a part touching nothing - a designer lays beams first and pins after
        holds = {o for o, ks in js.items() if any(not k_.startswith("align") for k_ in ks)}
        waiting = {}
        if not holds and len(insts) > len(sub):
            inline = sorted(self._holes_in_line(insts, owners, sub))
            waiting = dict(not_joined_yet="its holes are in line with those of " + ", ".join(inline[:6]) +
                           ": a pin or axle through both joins it" if inline else
                           "it touches no connector of another part")
            if not inline and len(sub) == 1:
                # a part with studs and no hole under it - an inverted slope (24201, 3665): nothing below holds it,
                # it hangs from what goes on its studs (a modular's cornice: 13 inverted curved slopes stood
                # loose on a course of bricks, each 0.9 LDU into the stud under its curve - round 29)
                try:
                    whats = {str(r_.get("what")) for r_ in self.connectors(insts[next(iter(sub))].part)}
                except Exception:
                    whats = set()
                if "stud" in whats and not any("hole" in w or "anti" in w for w in whats):
                    waiting["not_joined_yet"] += (": it has no hole under it to go on a stud - an inverted slope is "
                                                  "held from above, by a part put on its studs (attach(onto=[its "
                                                  "id]) from that part, or lay the course over it next)")
        # a gear, a worm or a rack: what it is in mesh with as placed (by the same test mechanism() uses - the
        # joints above only know a mesh when the teeth happen to touch)
        meshes = {}
        try:
            from .gears import Gears, _pair, _unit
            gears = getattr(self.an, "_gears", None)
            if gears is None:
                gears = self.an._gears = Gears(self.an)
            scope = self.doc().scope

            def item(k):
                g = gears.of(insts[k], scope)
                if g is None or insts[k].role != "part":
                    return None
                R, t = insts[k].m[:3, :3], insts[k].m[:3, 3]
                it = dict(k=k, g=g, o=R @ g.center + t, u=_unit(R @ g.axis))
                if g.kind == "rack":
                    it["n"] = _unit(R @ g.normal)
                return it
            mine = [it for it in (item(k) for k in sub) if it is not None]
            if mine:
                rest = [it for it in (item(k) for k in range(len(insts)) if k not in sub) if it is not None]
                for A in mine:
                    for B in rest:
                        if np.linalg.norm(A["o"] - B["o"]) > 160.0:
                            continue
                        m_, near_ = _pair(A, B)
                        if m_ is not None:
                            na, nb = (m_.na, m_.nb) if m_.a == A["k"] else (m_.nb, m_.na)
                            meshes[own(B["k"])] = (f"worm on a rack: {abs(m_.lead):.3g} LDU a turn"
                                                   if m_.how == "worm" and m_.nb_dir is not None else
                                                   f"worm, {max(na, nb)} teeth" if m_.how == "worm" else
                                                   f"rack, {max(na, nb)} teeth" if m_.how == "rack" else f"{m_.how} {na}:{nb}")
                        elif near_:
                            meshes[own(B["k"])] = "not in mesh: " + near_
        except Exception:
            meshes = {}
        # in the room of a motion noted with its travel (room(keep=True)): a part that stands where a wheel
        # comes at full lock, a door on its way open - not a collision as the model stands, one a turn later.
        # And a part put on what such a motion moves: it goes with it from now on, and what it meets on the
        # way is said here
        in_room = {}
        mdl_ = self.model(model)
        self._poses(mdl_)
        if getattr(mdl_, "rooms", None) and len(sub) <= 60:
            try:
                from . import room as _room
                tst = self.__dict__.get("_room_tester")
                if tst is None or tst[0] != (self.rev, mname):
                    tst = ((self.rev, mname), _room.tester(self, model, budget=25.0))
                    self.__dict__["_room_tester"] = tst
                if tst[1] is not None:
                    holds_ = lambda ks: any(not k_.startswith(("align", "contact", "mesh")) for k_ in ks)
                    partners = {o for o, ks in js.items() if holds_(ks)}
                    if waiting:
                        partners |= self._holes_in_line(insts, owners, sub)     # (what it is to be pinned to)
                    mine = set(ids) | {own(k) for k in sub}
                    into = {x for c in cols for x in (c["a"], c["b"])}
                    rows_ = []
                    for k in sorted(sub):
                        if insts[k].role != "part":
                            continue
                        for h_ in tst[1].hits(insts[k].part, insts[k].m, carried_by=partners | mine):
                            if h_.get("as_it_stands") and h_["meets"] in into:
                                continue                    # (said as a collision already)
                            rows_.append(dict(part=own(k), **{k_: v_ for k_, v_ in h_.items() if k_ != "travel"}))
                    got = tst[1].carry([(own(k), insts[k]) for k in sorted(sub)], partners, insts, owners,
                                       skip=partners | mine)
                    says = []
                    if rows_:
                        in_room["in_the_room_of"] = rows_[:8]
                        says.append("in_the_room_of: where this stands a noted motion comes on its way - the "
                                    "moving part it meets and the driver's value there. Not a collision as the "
                                    "model stands: one when it moves")
                    if got["goes_with"]:
                        in_room["goes_with"] = got["goes_with"]
                        says.append("goes_with: it is on what that motion moves, and is taken to go with it as "
                                    "one with what it is on")
                    if got["meets"]:
                        in_room["on_its_way_meets"] = got["meets"]
                        says.append("on_its_way_meets: gone along with the motion it is into these standing parts "
                                    "(the driver's value where it first is)")
                    if got["ties"]:
                        in_room["ties"] = got["ties"]
                        says.append("ties: it is joined both to what a noted motion moves and to what stands - "
                                    "it holds that motion, unless it is a link meant to go with it")
                    if got["links"]:
                        in_room["links"] = got["links"]
                        says.append("links: it joins parts a noted motion moves differently - a link of it, or "
                                    "what locks it")
                    if says:
                        in_room["room_says"] = ". ".join(says) + ". room() takes every noted motion through its travel"
            except Exception as e:
                in_room = dict(room_not_asked=f"{type(e).__name__}: {e}"[:200])
        never = self._never_made_in([insts[k] for k in sorted(sub) if insts[k].role == "part"])
        # a submodel built in its own frame (a storey, a wing, a lamp): what its new parts do where it is placed in
        # the scene - what they run into there and what they join outside it (the floor below, the building next
        # door). Built alone, a storey's walls did not see the walls they stand on (the modular's designer's
        # wish, round 30)
        scene_ = scene
        scene = {}
        if scene_ and mname != self.main and len(sub) <= 300:
            try:
                scene = self._in_the_scene(mname, {own(k) for k in sub})
            except Exception:
                scene = {}
        # (a joined part inside a placed submodel - a storey, a block brought in - by the submodel it is in: the
        # campus's merge read "p24822.p21531.p21535" as a part of the concert hall's ground floor by hand, from
        # bring_in's ids_anew; round 35. For a tool's reply only, as in_the_scene)
        inside_: dict = {}
        if scene_:
            for o_ in list(js)[:30]:
                if "." in str(o_):
                    try:
                        inside_.setdefault(self.locate(str(o_), mname)[0], []).append(o_)
                    except (KeyError, ValueError, IndexError):
                        pass
        return dict(joined=dict(list(js.items())[:30]), collisions=[c for c in cols if c["kind"] == "collision"][:20],
                    misaligned=[c for c in cols if c["kind"] == "misaligned"][:10],
                    joined_to_main=joined, pieces=len(rep.pieces), **({"warnings": warn[:5]} if warn else {}),
                    **({"joined_inside": inside_} if inside_ else {}),
                    **waiting, **({"in_mesh_with": meshes} if meshes else {}), **in_room,
                    **({"never_made_in": never} if never else {}), **({"in_the_scene": scene} if scene else {}),
                    ok=not any(c["kind"] in ("collision", "misaligned") for c in cols) and not warn
                    and not scene.get("collisions") and bool(js or len(insts) == len(sub)))

    def near_asker(self, ids, model: str | None = None, margin: float = 12.0):
        """For a tool that poses a few parts of a model over and over, nothing else of the model changing meanwhile
        (a figure's arms tried at one angle after another): a function ask(some of those ids) that gives what
        verdict() gives of them under `joined` and `collisions` (the rows' `why` aside, in an order of their own),
        worked out from the parts near them alone - the parts whose box comes within `margin` of theirs as they
        stand when asked. What a pair of parts does is decided by the two and by what joins either (a third part
        on a connector of one, its studs into the other), all of which touch them: the same answer as the whole
        model's analysis. Where verdict() would cut its lists short (more than 30 joined, 20 collisions) and the
        order would decide what is left, verdict() itself answers. A figure on an 8,600-part square asked it a
        dozen times, each a check of the whole model's joints: 1.5 to 4 s a figure (round 33). None when one of
        the parts is a placed submodel."""
        mname = self._model_name(model) if model else self.main
        mine = set(ids)
        mdl = self.models[mname]
        if any(r.id in mine and not self.doc().is_part(r.name) for r in mdl.refs):
            return None
        insts, owners, lo, hi = self._boxes(mname)
        rest = np.array([k for k, o in enumerate(owners) if o.split(".")[0] not in mine], int)
        if len(rest):
            r_lo, r_hi = lo[rest].copy(), hi[rest].copy()
            bad = ~(np.isfinite(r_lo).all(1) & np.isfinite(r_hi).all(1))
            for j in np.nonzero(bad)[0]:                 # (a part with no faces: its origin)
                r_lo[j] = r_hi[j] = insts[int(rest[j])].m[:3, 3]
        else:
            r_lo = r_hi = np.zeros((0, 3))

        def ask(sub_ids) -> dict:
            sub_ids = [sub_ids] if isinstance(sub_ids, str) else list(sub_ids)
            mine_i, mine_o = [], []
            for r in self.models[mname].refs:            # (as it is now: seats() may have put another in its place)
                if r.id in mine:
                    for ins in self._item(r.name, r.color):
                        c = copy.copy(ins)
                        c.m = r.m @ ins.m
                        mine_i.append(c)
                        mine_o.append(r.id)
            f_lo, f_hi = np.full(3, np.inf), np.full(3, -np.inf)
            for c in mine_i:
                p_ = self._hull(c.part)
                if len(p_):
                    w = p_ @ c.m[:3, :3].T + c.m[:3, 3]
                    f_lo, f_hi = np.minimum(f_lo, w.min(0)), np.maximum(f_hi, w.max(0))
                else:
                    f_lo, f_hi = np.minimum(f_lo, c.m[:3, 3]), np.maximum(f_hi, c.m[:3, 3])
            near = rest[((r_lo <= f_hi + margin) & (r_hi >= f_lo - margin)).all(1)] if len(rest) else rest
            l_insts = [insts[int(k)] for k in near] + mine_i
            l_own = [owners[int(k)] for k in near] + mine_o
            sub = {k for k, o in enumerate(l_own) if o in sub_ids or o.split(".")[0] in sub_ids}
            if not sub:
                return dict(error=f"no parts {sub_ids}")
            rep = self.an.check(l_insts, self.doc().scope, depth=True, subset=sub)
            own = lambda k: l_own[k]
            js = {}
            for j in rep.joints:
                if (j.a in sub) == (j.b in sub):
                    continue
                other = own(j.b) if j.a in sub else own(j.a)
                k = j.kind if j.exact else f"{j.kind}~{round(j.err, 1)}"
                js.setdefault(other, {}).setdefault(k, 0)
                js[other][k] += 1
            cols = [dict(a=own(c.a), b=own(c.b), kind=c.kind, depth=c.depth, at=[round(float(v), 1) for v in c.point])
                    for c in rep.collisions if ((c.a in sub) or (c.b in sub)) and c.kind == "collision"]
            if len(js) > 30 or len(cols) > 20:
                v_ = self.verdict(sub_ids, model)
                return dict(joined=v_.get("joined") or {}, collisions=v_.get("collisions") or [])
            return dict(joined=js, collisions=cols)
        return ask

    def _in_the_scene(self, mname: str, local: set, joined_mine: set | None = None, every: bool = False) -> dict:
        """The parts `local` (ids as model `mname` has them) where `mname` stands in the main model, each time it
        is placed there: the collisions they have with parts outside that placing, and the parts outside it they
        are joined to. {} where `mname` is placed nowhere in the main model. joined_mine: a set to take the ids of
        those of `local` joined to something outside it (tiles paved in a new storey, on the baseplate under it:
        "joined to nothing" by the storey alone - round 32)."""
        main = self.main
        insts, owners = self._parts(main)
        # which placings of mname: a dotted id with one of the parts' own ids (in mname: a part, or a submodel
        # placed in it - a lamp put in a storey) after a head that places mname
        tops = {str(x).split(".")[0] for x in local}
        heads, subm, head_of = {}, [], {}
        for k, o in enumerate(owners):
            if "." not in o:
                continue
            ps = o.split(".")
            for i in range(1, len(ps)):
                if ps[i] not in tops:
                    continue
                head = ".".join(ps[:i])
                if head not in heads:
                    try:
                        _, r_, _ = self.locate(head)
                        heads[head] = self._model_name(r_.name) == mname
                    except KeyError:
                        heads[head] = False
                if heads[head]:
                    subm.append(k)
                    head_of[k] = head
                    break
        if not subm:
            return {}
        placed = sorted({head_of[k] for k in subm})
        # (inside the same placing: said above, in the submodel's own frame - another copy of it is the scene's)
        within = lambda a, b: owners[b].startswith(head_of[a] + ".")
        mine = set(subm)
        # the joints and collisions of these parts alone (local: not the whole scene's joints - a part put in a
        # storey of a 7,800-part street took half a second more for them). A collision found so is looked at
        # again with what it is into and what these parts are joined to in the check too: two parts on one
        # connector of a third (two plates on one stud's shaft) are excused by both their joints with it
        scope = self.doc().scope
        # ... among the parts within reach of them only (30 LDU past their boxes: what they join or run into, and
        # the third part two of them share a connector of, is within that) - the joint search went through all
        # 7,800 parts of a street for the few put in a storey
        near = self._near_boxes(insts, scope, mine, 30.0)
        loc = {int(g): k for k, g in enumerate(near)}
        sub_i = [insts[int(g)] for g in near]
        mine_l = {loc[k] for k in mine}
        rep = self.an.check(sub_i, scope, depth=True, subset=mine_l, local=True)
        out_cols = {(c.a if c.a not in mine_l else c.b) for c in rep.collisions
                    if c.kind == "collision" and (c.a in mine_l) != (c.b in mine_l)}
        if out_cols:
            more = mine_l | out_cols | {(j.a if j.a not in mine_l else j.b) for j in rep.joints}
            rep = self.an.check(sub_i, scope, depth=True, subset=more, local=True)
        from dataclasses import replace as _re
        g_ = lambda k: int(near[k])
        rep.collisions = [_re(c, a=g_(c.a), b=g_(c.b)) for c in rep.collisions]
        rep.joints = [_re(j, a=g_(j.a), b=g_(j.b)) for j in rep.joints]
        cols, joined = [], {}
        for c in rep.collisions:
            if c.kind != "collision" or not (c.a in mine or c.b in mine):
                continue
            a, b = (c.a, c.b) if c.a in mine else (c.b, c.a)
            if within(a, b):
                continue
            cols.append(dict(part=owners[a], into=owners[b], into_part=insts[b].part.replace(".dat", ""),
                             depth=round(float(c.depth), 1), at=[round(float(v), 1) for v in c.point]))
        for j in rep.joints:
            if not (j.a in mine or j.b in mine) or j.kind == "align":
                continue
            a, b = (j.a, j.b) if j.a in mine else (j.b, j.a)
            if within(a, b):
                continue
            if joined_mine is not None:
                joined_mine.add(owners[a][len(head_of[a]) + 1:].split(".")[0])
            k_ = j.kind if j.exact else f"{j.kind}~{round(j.err, 1)}"
            joined.setdefault(owners[b], {}).setdefault(k_, 0)
            joined[owners[b]][k_] += 1
        # (in an order of their own - the deepest first - not the order the boxes were swept in, which hangs on
        # which other parts were looked at)
        num = lambda x: tuple((0, int(q[1:]), "") if q[1:].isdigit() else (1, 0, q) for q in str(x).split("."))
        cols.sort(key=lambda c: (-c["depth"], num(c["part"]), num(c["into"])))
        joined = {k: joined[k] for k in sorted(joined, key=num)}
        out = dict(placed_as=placed[:6], **({"more_placings": len(placed) - 6} if len(placed) > 6 else {}))
        if cols:
            out["collisions"] = cols if every else cols[:12]
            n_ = len({c["part"] for c in cols})
            out["says"] = (f"where {mname} stands in {main}, {n_} of these parts collide{'s' if n_ == 1 else ''} "
                           f"with what is outside it (`into`: the part as {main} names it)")
        out["joined_outside"] = dict(list(joined.items())[:12]) if joined else {}
        if not joined and not cols:
            out["says"] = f"where {mname} stands in {main} its new parts touch nothing outside it"
        return out

    def _near_boxes(self, insts, scope, idx, reach: float):
        """The indices (sorted, `idx` among them) of the parts whose world boxes come within `reach` LDU of the
        box of a part in `idx`. All at once: a few parts among 8,000."""
        boxes = self.__dict__.setdefault("_local_boxes", {})
        lh = np.empty((len(insts), 2, 3))
        for k, i in enumerate(insts):
            key = scope.key(i.part)
            b = boxes.get(key)
            if b is None:
                b = np.zeros((2, 3))
                try:
                    f = scope.flat(i.part)
                    if f is not None and len(f.tris):
                        lo, hi = f.bbox()
                        b = np.array([lo, hi], float)
                except Exception:
                    pass
                boxes[key] = b
            lh[k] = b
        M = np.stack([np.asarray(i.m, float) for i in insts]) if insts else np.zeros((0, 4, 4))
        c, h = (lh[:, 0] + lh[:, 1]) / 2, (lh[:, 1] - lh[:, 0]) / 2
        wc = np.einsum("nij,nj->ni", M[:, :3, :3], c) + M[:, :3, 3]
        wh = np.einsum("nij,nj->ni", np.abs(M[:, :3, :3]), h)
        lo, hi = wc - wh, wc + wh
        keep = np.zeros(len(insts), bool)
        for k in idx:
            keep |= ((lo <= hi[k] + reach) & (hi >= lo[k] - reach)).all(1)
        keep[list(idx)] = True
        return np.nonzero(keep)[0]

    def _holes_in_line(self, insts, owners, sub) -> set:
        """Parts (not in `sub`) with a hole on one axis with a hole of `sub` and meeting it: a pin or axle
        through both would join them."""
        from .connect import test_pair
        w = self.an.world(insts, self.doc().scope, lambda i: i.role not in ("part", "chain"))
        # (bool, also when there is none: two parts without a connector between them - two tyres - made these
        # empty arrays of floats, and the verdict of the second part an error)
        fem = np.array([c.kind == "cyl" and not c.male for c in w.conns], bool)
        mine = np.array([int(k) in sub for k in w.inst], bool)
        a_idx, b_idx = np.where(fem & mine)[0], np.where(fem & ~mine)[0]
        out = set()
        if not len(a_idx) or not len(b_idx):
            return out
        An = w.A / np.maximum(np.linalg.norm(w.A, axis=1, keepdims=True), 1e-9)
        # (only the rest's holes within reach of each - under 90 LDU along its axis and 1 across, so within 91 of
        # it - looked at: found by a tree of their places. Each of a placed block's 100,000 holes against every
        # hole of the rest of a campus was hours; round 36)
        from scipy.spatial import cKDTree
        near = cKDTree(w.O[b_idx]).query_ball_point(w.O[a_idx], r=91.0)
        for i, cand in zip(a_idx, near):
            if not cand:
                continue
            cb = b_idx[np.sort(np.asarray(cand, int))]
            d = w.O[cb] - w.O[i]
            par = np.abs(An[cb] @ An[i]) > 0.999
            ax = d @ An[i]
            lat = np.linalg.norm(d - np.outer(ax, An[i]), axis=1)
            for j in cb[par & (lat < 1.0) & (np.abs(ax) < 90)]:
                try:
                    jt = test_pair(w, int(i), int(j), align=True)
                except Exception:
                    jt = None
                if jt is not None and jt.kind == "align":
                    out.add(owners[int(w.inst[j])].split(".")[0])
        return out

    def _defining_ref(self, ins, owner, mname):
        """(model, Ref) that places this instance: the part's own line, inside whatever submodel it is in."""
        if ins.path:
            sub, idx = ins.path[-1]
            return sub, sorted(self.models[sub].refs, key=lambda r: r.step)[idx]
        return mname, self.find(owner, mname)

    def _turned_flagged(self, mname, rep=None):
        """Refs of moved-and-turned parts whose collisions vanish when read as the new number unturned."""
        insts, owners = self._instances_of(mname)
        scope = self.doc().scope
        rep = rep or self._report(mname)[2]
        found, n = {}, 0
        for c in rep.collisions:
            if c.note != "moved part turned":
                continue
            n += 1
            for k in (c.a, c.b):
                if self.an.turned_alias(scope, insts[k].part):
                    sub, r = self._defining_ref(insts[k], owners[k], mname)
                    found[(sub, r.id)] = r
        return found, n

    def fix_moved_parts(self, ids=None, model: str | None = None) -> dict:
        """Replace parts LDraw moved with a turn (e.g. 32531 -> 32531a) by the new number at the same pose, for
        files made before the move. ids=None: every such part whose collisions this fixes (see check)."""
        mname = self._model_name(model) if model else self.main
        scope = self.doc().scope
        if ids is None:
            refs = list(self._turned_flagged(mname)[0].items())
        else:
            ids = [ids] if isinstance(ids, str) else list(ids)
            refs = []
            for rid in ids:
                for sub, mdl in self.models.items():
                    for r in mdl.refs:
                        if r.id == rid:
                            refs.append(((sub, rid), r))
        done = []
        todo = [(key, r, self.an.turned_alias(scope, r.name)) for key, r in refs]
        todo = [t for t in todo if t[2] is not None]
        if todo:
            self._snapshot()
            for (sub, rid), r, ta in todo:
                done.append(dict(id=rid, model=sub, was=r.name, now=ta[0]))
                r.name = ta[0]
            self._doc_cache = None
        return dict(replaced=done)

    def set_step(self, ids, step: int, model: str | None = None, insert: bool = False) -> dict:
        """Put parts into building step `step` (instructions and render(step=) follow it). insert=True: a step of
        their own - every other part at that step or later, in the model each is in, goes one step on first."""
        ids = [ids] if isinstance(ids, str) else list(ids)
        where = [self.locate(rid, model) for rid in ids]          # (all found before anything is changed)
        refs = [w[1] for w in where]
        self._snapshot()
        moved_on = {}
        if insert:
            # (a cafe's builder split a step of 32 parts by renumbering every later step by hand - round 35)
            mine_ = {id(r) for r in refs}
            for sub in dict.fromkeys(w[0] for w in where):
                n_ = 0
                for x in self.models[sub].refs:
                    if id(x) not in mine_ and x.step >= int(step):
                        x.step += 1
                        n_ += 1
                moved_on[sub] = n_
        for r in refs:
            r.step = int(step)
        self._doc_cache = None
        out = dict(ids=ids, step=int(step))
        if insert:
            out["inserted"] = dict(models=moved_on, what=f"step {int(step)} is these parts alone: the parts that "
                                                         f"were at step {int(step)} or later went one step on")
        # a part inside a placed submodel takes a step of that submodel's own building, not of the model it
        # is placed in: said, with the step count it has (a tram's 27 steps were given step 116 of the scene)
        inner = {}
        for rid, (sub, r, _) in zip(ids, where):
            if "." in str(rid):
                inner.setdefault(sub, []).append(rid)
        if inner:
            notes = []
            for sub, ids_ in inner.items():
                steps_ = sorted({x.step for x in self.models[sub].refs if x.id not in {i.split(".")[-1] for i in ids_}})
                top_ = ids_[0].split(".")[0]
                notes.append(f"{', '.join(ids_[:4])}{'...' if len(ids_) > 4 else ''}: step {int(step)} of {sub}'s own "
                             f"building (its other parts are in steps {steps_[0] if steps_ else 1} to "
                             f"{steps_[-1] if steps_ else 1}); the step where {sub} goes into the model is that of "
                             f"{top_}: set_step(['{top_}'], n)")
            out["inside_a_submodel"] = notes
        try:
            mname = self._model_name(model) if model else self.main
            top_ids = [str(rid) for rid, (sub, _, _) in zip(ids, where) if "." not in str(rid) and sub == mname]
            air = self._built_before_what_holds(mname, top_ids) if top_ids else []
        except Exception:
            air = []
        if air:
            # (said only by assembly_check, much later: a cinema's balcony set a step before its wall)
            out["built_before_what_holds_them"] = dict(
                parts=air[:12], what=("each comes before every part it is joined to - drawn in the air on its "
                                      "page: set_step it to a step after one of those, or them before it "
                                      "(assembly_check() checks the whole order)"))
        return out

    def _holding(self, mname: str):
        """(adj, foot) of a model's own parts (top-level ids): which hold which by a joint, and how low each stands
        (the bottom of its lowest box, y) - kept while nothing in the model moves, a step moving nothing: the
        campus's merge paid the scene's whole check, 2.9 s of 29,788 parts, on each of 51 set_step calls (round
        35). Only to be read."""
        from .analysis import joint_holds
        key = (self._state(steps=False), mname)
        got = self.__dict__.get("_holding_kept")
        if got is not None and got[0] == key:
            return got[1]
        insts, owners, rep = self._report(mname)
        _, _, lo_, hi_ = self._boxes(mname)
        top = lambda o: str(o).split(".")[0]
        mine = {r.id for r in self.models[mname].refs}
        adj: dict = collections.defaultdict(set)
        for j in rep.joints:
            if not joint_holds(j):
                continue
            a, b = top(owners[j.a]), top(owners[j.b])
            if a != b and a in mine and b in mine:
                adj[a].add(b)
                adj[b].add(a)
        foot = {}
        for k, o in enumerate(owners):
            if np.isfinite(hi_[k][1]):
                foot[top(o)] = max(foot.get(top(o), -1e9), float(hi_[k][1]))
        self._holding_kept = (key, (dict(adj), foot))
        return self._holding_kept[1]

    def _built_before_what_holds(self, mname: str, ids) -> list[dict]:
        """Of the parts `ids` of a model and those joined to them: the ones that come (by step, then by their
        place in the file) before every part they are joined to - in the air when they are built - other than
        what stands at the foot of the model (the ground). Rows: id, step, joined_to (id: step)."""
        adj, foot = self._holding(mname)
        refs = self.models[mname].refs
        order = {r.id: (r.step, k) for k, r in enumerate(refs)}
        ground = max(foot.values()) if foot else 0.0
        look = set(ids)
        for x in ids:
            look |= adj.get(x, set())
        rows = []
        for x in sorted(look, key=lambda x: order.get(x, (0, 0))):
            if x not in order or not adj.get(x) or foot.get(x, -1e9) >= ground - 2.0:
                continue
            if any(order[y] < order[x] for y in adj[x]):
                continue
            rows.append(dict(id=x, step=order[x][0],
                             joined_to={y: order[y][0] for y in sorted(adj[x], key=lambda y: order[y])[:4]}))
        return rows

    def measure(self, a: str, b: str, model: str | None = None) -> dict:
        """Distance between two parts' centres, or two connectors ("p3:2"), in LDU and studs."""
        def point(x):
            if ":" in x:
                return np.asarray(self.conn_row(x, model)["at"], float)
            mname = self._model_name(model) if model else self.main
            insts, owners = self._instances_of(mname)
            pts = []
            for ins, o in zip(insts, owners):
                if o == x or o.split(".")[0] == x:
                    f = self.doc().scope.flat(ins.part)
                    lo, hi = f.bbox()
                    pts.append(ins.m[:3, :3] @ ((lo + hi) / 2) + ins.m[:3, 3])
            if not pts:
                raise KeyError(f"no part {x!r}")
            return np.mean(pts, 0)
        pa, pb = point(a), point(b)
        d = pb - pa
        return dict(ldu=round(float(np.linalg.norm(d)), 2), delta=[round(float(v), 2) for v in d],
                    studs=round(float(np.linalg.norm(d[[0, 2]])) / 20, 2), plates=round(float(-d[1]) / 8, 2))

    def extent(self, rid: str, model: str | None = None) -> dict:
        """Where a placed part (or a placed submodel, all its parts) reaches in world coordinates: its box
        (min/max per axis, the corners of the axis-aligned box around its mesh) and centre."""
        mname = self._model_name(model) if model else self.main
        insts, owners = self._instances_of(mname)
        corners = []
        for ins, o in zip(insts, owners):
            if o == rid or o.split(".")[0] == rid or o.startswith(rid + "."):
                f = self.doc().scope.flat(ins.part)
                if f is None or not len(f.tris):
                    continue
                pts = f.tris.reshape(-1, 3)
                corners.append(pts @ ins.m[:3, :3].T + ins.m[:3, 3])
        if not corners:
            raise KeyError(self._now_in_pieces(rid) or f"no part {rid!r} in {mname}")
        P = np.concatenate(corners)
        lo, hi = P.min(0), P.max(0)
        return dict(id=rid, min=[round(float(v), 1) for v in lo], max=[round(float(v), 1) for v in hi],
                    size=[round(float(v), 1) for v in hi - lo], centre=[round(float(v), 1) for v in (lo + hi) / 2])

    def _hull(self, part: str) -> np.ndarray:
        """The corners of a part's shape that can be outermost in some direction (its convex hull's), in the
        part's own frame: what its box is worked out from when it lies turned any way. Kept for each part."""
        scope = self.doc().scope
        key = self.an._key(scope, part)
        hulls = self.an.__dict__.setdefault("_hulls", {})
        hit = hulls.get(key)
        if hit is None:
            f = scope.flat(part)
            p = f.tris.reshape(-1, 3) if f is not None and len(f.tris) else np.zeros((0, 3))
            if len(p) > 16:
                p = np.unique(p, axis=0)
                try:
                    from scipy.spatial import ConvexHull
                    p = p[ConvexHull(p).vertices]
                except Exception:              # (a flat or needle-thin part: every point is kept)
                    pass
            hit = hulls[key] = p
        return hit

    def space_of(self, items, own=None) -> dict | None:
        """The room some parts take as they lie (items: [(part, 4 x 4)] - a part or a submodel by name): the cells
        their boxes cover, [[i0, k0], [i1, k1]] (a box edge on a cell's edge takes none of the next), the levels
        from their foot to their top (studs on top counted), their box in LDU - and, given the cells they stand
        on (own: [[i0, k0], [i1, k1]]), how far they reach past those on each side, in LDU."""
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for part, m in items:
            p = self._hull(part)
            if not len(p):
                continue
            m = np.asarray(m, float)
            w = p @ m[:3, :3].T + m[:3, 3]
            lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
        if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            return None
        out = dict(cells=[[int(np.floor((lo[0] + 0.5) / 20.0)), int(np.floor((lo[2] + 0.5) / 20.0))],
                          [int(np.floor((hi[0] - 0.5) / 20.0)), int(np.floor((hi[2] - 0.5) / 20.0))]],
                   levels=[round(float(-hi[1]) / 8.0 + 0.0, 2), round(float(-lo[1]) / 8.0 + 0.0, 2)],
                   box_ldu=[[round(float(v), 1) + 0.0 for v in lo], [round(float(v), 1) + 0.0 for v in hi]])
        if own is not None:
            (i0, k0), (i1, k1) = [[int(v) for v in c] for c in own]
            i0, i1 = min(i0, i1), max(i0, i1)
            k0, k1 = min(k0, k1), max(k0, k1)
            far = {"-x": 20.0 * i0 - lo[0], "+x": hi[0] - 20.0 * (i1 + 1), "-z": 20.0 * k0 - lo[2],
                   "+z": hi[2] - 20.0 * (k1 + 1)}
            out["reaches_past_its_cells"] = {sd: round(float(v), 1) for sd, v in far.items() if v > 0.5}
        return out

    def _meant_loose(self, ks, insts, owners, meant_) -> bool:
        """A loose piece (instance indices) is meant to lie loose when every part of it is marked - or when what
        is marked is the most of it, by bulk: a fire engine parked with its driver in the cab, a road plate with
        the tiles in its cut-outs (the driver and the tiles go where the marked part goes; reopened, a fire
        station's engine and road plates were "loose" for want of marks on what rides on them, round 37)."""
        if not ks:
            return False
        flags = [bool(meant_(owners[k] or f"#{k}")) for k in ks]
        if all(flags):
            return True
        if not any(flags):
            return False
        vol = self.__dict__.setdefault("_bulk_of", {})

        def bulk(k_):
            nm_ = insts[k_].part
            if nm_ not in vol:
                try:
                    lo_, hi_ = self.lib.flat(nm_).bbox()
                    vol[nm_] = float(np.prod(np.maximum(np.asarray(hi_) - np.asarray(lo_), 1.0)))
                except Exception:
                    vol[nm_] = 1.0
            return vol[nm_]
        tot = sum(bulk(k) for k in ks)
        return tot > 0 and sum(bulk(k) for k, f in zip(ks, flags) if f) >= 0.5 * tot

    def _loose_marks(self, mname: str, _seen=None) -> dict:
        """What is marked as meant to lie loose (loose_on_purpose) in a model - its own marks, and those of the
        submodels it places, by their dotted ids there ("p5970.p5932": a fire engine marked in its block, the block
        brought into a scene as p5970). The marks of a block came into the scene with it and named nothing there:
        a seaside town's merge marked its engine, trailer and hand truck again (round 34)."""
        _seen = set() if _seen is None else _seen
        mdl = self.models[mname]
        self._poses(mdl)
        out = dict(getattr(mdl, "loose_ok", {}) or {})
        if mname in _seen:
            return out
        _seen = _seen | {mname}
        subs = {}
        for r in mdl.refs:
            n_ = norm_name(r.name)
            if n_ in self.models and n_ != mname:
                if n_ not in subs:
                    subs[n_] = self._loose_marks(n_, _seen)
                for j_, why_ in subs[n_].items():
                    out.setdefault(f"{r.id}.{j_}", why_)
        return out

    def reserve_area(self, name: str, cells=None, model: str | None = None, free: bool = False,
                     mine: bool = False, levels=None, why=None) -> dict:
        """Keep the cells [[i0, k0], [i1, k1]] of a model (the main one) for a block that is to be brought in later,
        by name - or give the area of that name up (free=True). levels=[L0, L1]: kept between those levels only (a
        pavement a plan keeps bare up to the canopies). mine=True: the cells are the plot this model is
        built within (one per model; free=True gives it up): what reaches out of it is said by every call that
        puts parts in (bounds.py). One undo step."""
        mdl = self.model(model)
        self._poses(mdl)
        if mine:
            if free:
                if not getattr(mdl, "plot", None):
                    raise KeyError("no plot is kept for this model")
                self._snapshot()
                mdl = self.model(model)
                self._poses(mdl)
                mdl.plot = None
                return dict(freed="plot")
            try:
                (a0, b0), (a1, b1) = [[int(v) for v in c] for c in cells]
            except Exception:
                raise ValueError("cells=[[i0, k0], [i1, k1]]: the corners of the plot the model is built within")
            self._snapshot()
            mdl = self.model(model)
            self._poses(mdl)
            mdl.plot = [min(a0, a1), min(b0, b1), max(a0, a1), max(b0, b1)]
            return dict(plot=[[mdl.plot[0], mdl.plot[1]], [mdl.plot[2], mdl.plot[3]]],
                        studs=[mdl.plot[2] - mdl.plot[0] + 1, mdl.plot[3] - mdl.plot[1] + 1])
        if not hasattr(mdl, "reserved"):
            mdl.reserved = {}
        name = "_".join(str(name or "").split())
        if not name:
            raise ValueError("name: what the area is kept for (\"A\", \"cinema\")")
        if free:
            if name not in mdl.reserved:
                raise KeyError(f"no area {name!r} is kept" + (f" (kept: {', '.join(mdl.reserved)})" if mdl.reserved else ""))
            self._snapshot()
            mdl = self.model(model)
            self._poses(mdl)
            mdl.reserved.pop(name)
            (getattr(mdl, "reserved_why", None) or {}).pop(name, None)
            return dict(freed=name)
        try:
            (a0, b0), (a1, b1) = [[int(v) for v in c] for c in cells]
        except Exception:
            raise ValueError("cells=[[i0, k0], [i1, k1]]: the corners of the area kept")
        band = []
        if levels is not None:
            try:
                lv_ = [int(round(float(v))) for v in (levels if isinstance(levels, (list, tuple)) else [levels])]
                l0, l1 = lv_ if len(lv_) == 2 else (lv_[0], TOP_LEVEL) if len(lv_) == 1 else (None, None)
                if l0 is None:
                    raise ValueError
            except Exception:
                raise ValueError("levels=[L0, L1]: the levels the area is kept between (levels=[1, 24]: from the "
                                 "top of a tile on the base up to level 24); levels=[L]: from level L up (a height "
                                 "limit)")
            if l0 == l1:
                raise ValueError("levels=[L0, L1]: two different levels - the area is kept between them")
            band = [min(l0, l1), max(l0, l1)]
        self._snapshot()
        mdl = self.model(model)
        self._poses(mdl)
        if not hasattr(mdl, "reserved"):
            mdl.reserved = {}
        if getattr(mdl, "reserved_why", None) is None:
            mdl.reserved_why = {}
        mdl.reserved[name] = [min(a0, a1), min(b0, b1), max(a0, a1), max(b0, b1)] + band
        why = " ".join(str(why or "").split())
        if why:
            mdl.reserved_why[name] = why
        else:
            mdl.reserved_why.pop(name, None)
        return dict(kept=name, **_area_reply(mdl.reserved[name], why))

    def plan_rules(self, path, name=None) -> dict:
        """Take a plan's rules from the planner's file into this model (reserve(plan=)): the areas its main model
        keeps between levels - a pavement kept bare up to the canopies, the room in front of a facade line, a
        height limit - kept here too, with the plan's words for each (why=); with name=, the area the plan keeps
        for this model's block becomes its plot (reserve(mine=True)), and only the rules that reach over that plot
        come with it. The main model's; one undo step."""
        from pathlib import Path as _Path
        p = _Path(str(path)).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"no file {p}")
        areas, whys, files = {}, {}, 0
        for ln in p.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff").splitlines():
            t = ln.strip()
            if t.startswith("0 FILE "):
                files += 1
                if files > 1:
                    break                      # (the areas a plan keeps are its main model's: its first file)
            elif t.startswith(RESERVE_TAG):
                w = t[len(RESERVE_TAG):].split()
                try:
                    v = [int(x) for x in w[1:7 if len(w) >= 7 else 5]]
                except (ValueError, IndexError):
                    continue
                if w and len(v) in (4, 6):
                    areas[w[0]] = v
            elif t.startswith(RESERVE_WHY_TAG):
                w = t[len(RESERVE_WHY_TAG):].split(None, 1)
                if len(w) == 2:
                    whys[w[0]] = w[1]
        rules = {nm: v for nm, v in areas.items() if len(v) >= 6}
        plots = {nm: v for nm, v in areas.items() if len(v) < 6}
        plot = None
        if name:
            nm_ = "_".join(str(name).split())
            if nm_ not in plots:
                raise KeyError(f"{p.name} keeps no area {nm_!r} for a block" + (
                    f" - the areas it keeps for blocks: {', '.join(plots)}" if plots else
                    " - it keeps none (reserve(cells, name) in the planner's model keeps a plot for a block)"))
            plot = plots[nm_]
        took = {nm: v for nm, v in rules.items()
                if plot is None or (v[0] <= plot[2] and v[2] >= plot[0] and v[1] <= plot[3] and v[3] >= plot[1])}
        if not took and plot is None:
            raise KeyError(f"{p.name} keeps no area between levels - no rule to take (reserve(cells, name, "
                           f"levels=[L0, L1], why=...) in the planner's model keeps one)")
        self._snapshot()
        mdl = self.model(None)
        self._poses(mdl)
        if not hasattr(mdl, "reserved"):
            mdl.reserved = {}
        if getattr(mdl, "reserved_why", None) is None:
            mdl.reserved_why = {}
        if plot is not None:
            mdl.plot = list(plot[:4])
        for nm, v in took.items():
            mdl.reserved[nm] = list(v)
            if whys.get(nm):
                mdl.reserved_why[nm] = whys[nm]
            else:
                mdl.reserved_why.pop(nm, None)
        out = dict(taken_from=p.name)
        if plot is not None:
            out.update(plot=[[plot[0], plot[1]], [plot[2], plot[3]]], studs=[plot[2] - plot[0] + 1, plot[3] - plot[1] + 1])
        out["rules"] = [dict(name=nm, **_area_reply(v, whys.get(nm))) for nm, v in took.items()]
        if len(took) < len(rules):
            out["not_over_this_plot"] = [nm for nm in rules if nm not in took]
        return out

    def reserved_areas(self, model: str | None = None) -> list:
        """The areas kept (reserve), each with the parts that stand in it now (their box reaching into it: placed
        parts and submodels, by their ids in the model)."""
        mname = self._model_name(model) if model else self.main
        mdl = self.models[mname]
        self._poses(mdl)
        areas = getattr(mdl, "reserved", {}) or {}
        if not areas:
            return []
        insts, owners, lo, hi = self._boxes(mname)
        rows = []
        for nm, row_ in areas.items():
            x0, x1, z0, z1, y0, y1 = _area_space(row_)
            ins_ = (np.isfinite(lo).all(1) & (lo[:, 0] < x1 - 0.5) & (hi[:, 0] > x0 + 0.5) &
                    (lo[:, 2] < z1 - 0.5) & (hi[:, 2] > z0 + 0.5) & (lo[:, 1] < y1 - 0.5) & (hi[:, 1] > y0 + 0.5)
                    ) if len(insts) else np.zeros(0, bool)
            tops = sorted({owners[k].split(".")[0] for k in np.nonzero(ins_)[0]}, key=_id_key)
            rows.append(dict(name=nm, **_area_reply(row_, (getattr(mdl, "reserved_why", None) or {}).get(nm)),
                             placed_in_it=len(tops), first=tops[:8]))
        return rows

    def into_reserved(self, ids, model: str | None = None) -> dict:
        """Of these placed ids (parts or placed submodels - or the dotted ids of parts placed in a submodel, where
        they stand in the model: bounds.in_main), those whose single parts reach into an area kept (reserve; between
        its levels, where it names two): {area: {parts: [ids], within: whether those ids lie in it altogether}}.
        Their own boxes only - a few parts just placed, on a model of thousands."""
        mname = self._model_name(model) if model else self.main
        mdl = self.models[mname]
        self._poses(mdl)
        areas = getattr(mdl, "reserved", {}) or {}
        if not areas or not ids:
            return {}
        ids = {str(x) for x in ids}
        dotted = any("." in x for x in ids)
        insts, owners = self._parts(mname)
        out = {}
        for k, o in enumerate(owners):
            if dotted:
                # (a part placed in a storey: p40.p17, and what is in it, p40.p17.p3)
                ps_ = o.split(".")
                top = next((h_ for h_ in (".".join(ps_[:j]) for j in range(1, len(ps_) + 1)) if h_ in ids), None)
                if top is None:
                    continue
            else:
                top = o.split(".")[0]
                if top not in ids:
                    continue
            p = self._hull(insts[k].part)
            if not len(p):
                continue
            w = p @ insts[k].m[:3, :3].T + insts[k].m[:3, 3]
            lo, hi = w.min(0), w.max(0)
            for nm, row_ in areas.items():
                x0, x1, z0, z1, y0, y1 = _area_space(row_)
                row = out.get(nm)
                if lo[0] < x1 - 0.5 and hi[0] > x0 + 0.5 and lo[2] < z1 - 0.5 and hi[2] > z0 + 0.5 and \
                        lo[1] < y1 - 0.5 and hi[1] > y0 + 0.5:
                    row = out.setdefault(nm, dict(parts=[], within=True, _out=set(), _single=[]))
                    if top not in row["parts"]:
                        row["parts"].append(top)
                    row["_single"].append(o)
                    if not (lo[0] >= x0 - 0.5 and hi[0] <= x1 + 0.5 and lo[2] >= z0 - 0.5 and hi[2] <= z1 + 0.5):
                        row["_out"].add(top)
                else:
                    out.setdefault("_outside_of_" + nm, set()).add(top)
        res = {}
        for nm in areas:
            row = out.get(nm)
            if not row:
                continue
            # (within: every single part of those ids lies in the area - a block brought in on its own plot)
            row["within"] = not row.pop("_out") and not (out.get("_outside_of_" + nm, set()) & set(row["parts"]))
            row["parts"] = sorted(row["parts"], key=_id_key)
            # (the single parts of them that reach in, by their dotted ids where they are inside a submodel)
            row["single"] = sorted(set(row.pop("_single")), key=_id_key)
            res[nm] = row
        return res

    def rule_breaks(self, model: str | None = None, most: int = 8) -> list:
        """What breaks the areas a model keeps (reserve), for review(): each area kept between levels - a rule of
        the plan - with the single parts that reach into it; each area kept for a block with the parts in it that
        are not of a placed submodel lying within it (the block brought in to fill it).
        [{name, cells, levels?, why?, rule, n, parts: [{id, what}]}]"""
        mname = self._model_name(model) if model else self.main
        mdl = self.models[mname]
        self._poses(mdl)
        areas = getattr(mdl, "reserved", {}) or {}
        if not areas:
            return []
        insts, owners, lo, hi = self._boxes(mname)
        if not len(insts):
            return []
        whys = getattr(mdl, "reserved_why", None) or {}
        fin = np.isfinite(lo).all(1)
        scope = self.doc().scope
        titles = {}

        def title(nm):
            if nm not in titles:
                f = scope.file(nm)
                titles[nm] = " ".join((f.title if f else "").lstrip("~=_ ").split())[:48]
            return titles[nm]
        by_top = None
        rows = []
        for nm, row_ in areas.items():
            x0, x1, z0, z1, y0, y1 = _area_space(row_)
            ks = np.nonzero(fin & (lo[:, 0] < x1 - 0.5) & (hi[:, 0] > x0 + 0.5) & (lo[:, 2] < z1 - 0.5) &
                            (hi[:, 2] > z0 + 0.5) & (lo[:, 1] < y1 - 0.5) & (hi[:, 1] > y0 + 0.5))[0]
            rule = len(row_) >= 6
            if len(ks) and not rule:
                # (a placed submodel lying within the area - a block brought in - is what it is kept for)
                if by_top is None:
                    by_top = {}
                    for k, o in enumerate(owners):
                        by_top.setdefault(o.split(".")[0], []).append(k)
                fills = set()
                for t in {owners[k].split(".")[0] for k in ks}:
                    mine_ = by_top[t]
                    if any("." in owners[k] for k in mine_) and \
                            bool((lo[mine_, 0] >= x0 - 0.5).all() and (hi[mine_, 0] <= x1 + 0.5).all() and
                                 (lo[mine_, 2] >= z0 - 0.5).all() and (hi[mine_, 2] <= z1 + 0.5).all()):
                        fills.add(t)
                ks = [k for k in ks if owners[k].split(".")[0] not in fills]
            if not len(ks):
                continue
            ks = sorted(ks, key=lambda k: _id_key(owners[k]))
            rows.append(dict(name=nm, **_area_reply(row_, whys.get(nm)), rule=rule, n=len(ks),
                             parts=[dict(id=owners[k], what=title(insts[k].part)) for k in ks[:most]]))
        return rows

    def _boxes(self, mname: str):
        """(instances, owners, low corners, high corners): the box each single part of a model takes up as it lies
        there - the parts inside placed submodels too. Kept for the state of the model."""
        def make():
            insts, owners = self._parts(mname)
            lo = np.full((len(insts), 3), np.inf)
            hi = np.full((len(insts), 3), -np.inf)
            for k, ins in enumerate(insts):
                p = self._hull(ins.part)
                if len(p):
                    w = p @ ins.m[:3, :3].T + ins.m[:3, 3]
                    lo[k], hi[k] = w.min(0), w.max(0)
            return insts, owners, lo, hi
        return self._kept(("boxes", mname), make)

    def _figures_cut(self, mname, insts, owners, ks, title) -> list:
        """Of the figures some of whose parts are among `ks` (a figure: minifig parts joined to each other), the
        ids of their parts that are not."""
        fig_ = lambda k: title(insts[k].part).lower().startswith("minifig")
        start = [k for k in ks if fig_(k)]
        if not start:
            return []
        _, _, rep = self._report(mname)
        adj = collections.defaultdict(set)
        for j in rep.joints:
            if j.kind != "align":
                adj[j.a].add(j.b)
                adj[j.b].add(j.a)
        kset, seen, out = set(ks), set(), []
        for k in start:
            if k in seen:
                continue
            comp, todo = {k}, [k]
            while todo:
                x = todo.pop()
                for y in adj.get(x, ()):
                    if y not in comp and fig_(y):
                        comp.add(y)
                        todo.append(y)
            seen |= comp
            out += [owners[y] for y in sorted(comp) if y not in kset]
        return out

    def parts_in(self, box=None, near=None, within: float | None = None, part=None, color=None, inside=None,
                 joins: bool = False, model: str | None = None, limit: int = 200, offset: int = 0,
                 whole: bool = False) -> dict:
        """The single parts of a model that a filter leaves - those inside placed submodels too, by their dotted
        ids - each with what it is and the box it takes up; with joins=True what each is joined to.
        box: [[x0, y0, z0], [x1, y1, z1]] - parts whose box reaches into it (a row's `reaches_out`: only a
        part of it is in the box; whole=True: only the parts that lie in it altogether). near: an id or a point, within: LDU -
        parts whose box comes that close to the point or to that part's box (nearest first). part: a part number
        or several. color: a colour. inside: the id of a placed submodel - only its parts."""
        mname = self._model_name(model) if model else self.main
        insts, owners, lo, hi = self._boxes(mname)
        n = len(insts)
        keep = np.isfinite(lo).all(1) if n else np.zeros(0, bool)
        said, dist = {}, None
        if box is not None:
            b = np.asarray(box, float).reshape(2, 3)
            b0, b1 = b.min(0), b.max(0)
            keep &= ((hi > b0 + 0.05) & (lo < b1 - 0.05)).all(1)
            # (what only reaches into the box is said to: a designer cleared "the parts in this box" and took
            # out two seats that stood beside it, a stud of each inside)
            wholly = ((lo >= b0 - 0.05) & (hi <= b1 + 0.05)).all(1)
            # a part out of the box's top by its studs alone lies in it: a box drawn to a course's top face got
            # 2 of its 8 bricks - those with a stud-less part on top - for a seaside bookshop's designer (round
            # 34; "reach_out_of_it" had said why, and the box was padded by hand)
            by_studs = keep & ~wholly & (lo[:, 1] >= b0[1] - 4.05) & (hi <= b1 + 0.05).all(1) \
                & (lo[:, 0] >= b0[0] - 0.05) & (lo[:, 2] >= b0[2] - 0.05) if n else np.zeros(0, bool)
            for k in np.nonzero(by_studs)[0]:
                try:
                    R_, t_ = np.asarray(insts[k].m, float)[:3, :3], np.asarray(insts[k].m, float)[:3, 3]
                    top_ = [float((R_ @ np.asarray(c["at"], float) + t_)[1])
                            for c in self.connectors(insts[k].part)
                            if c.get("what") == "stud" and float((R_ @ np.asarray(c["axis"], float))[1]) < -0.99]
                    # (studs standing up from a face just under the box's top: each stud's middle 2 LDU under
                    # its tip - nothing but studs over that face)
                    by_studs[k] = bool(top_) and min(top_) - 2.0 <= float(lo[k, 1]) + 0.3 and \
                        min(top_) + 2.0 >= b0[1] - 0.3
                except Exception:
                    by_studs[k] = False
            wholly = wholly | by_studs
            if whole:
                part_in_ = int(keep.sum())
                keep &= wholly
                if part_in_ > int(keep.sum()):
                    # (a box drawn to a wall's top left out every brick of it - their studs stand above it - and
                    # a designer took the empty list for an empty box)
                    said["reach_out_of_it"] = dict(n=part_in_ - int(keep.sum()), why=(
                        "parts in the box but not wholly (out of its top by their studs alone counts as in): "
                        "whole=False lists them too (`reaches_out`)"))
            said["box"] = [[round(float(v), 1) for v in b0], [round(float(v), 1) for v in b1]]
        if near is not None:
            if isinstance(near, str):
                ks = [k for k, o in enumerate(owners) if o == near or o.startswith(near + ".")]
                if not ks:
                    raise KeyError(f"no part {near!r} in {mname}")
                n0, n1 = lo[ks].min(0), hi[ks].max(0)
                mine = set(ks)
            else:
                n0 = n1 = np.asarray(near, float).reshape(3)
                mine = set()
            # (how far apart two boxes are: 0 when they touch or overlap)
            gap = np.maximum(np.maximum(n0 - hi, lo - n1), 0.0)
            dist = np.linalg.norm(gap, axis=1) if n else np.zeros(0)
            w = 40.0 if within is None else float(within)
            keep &= dist <= w
            for k in mine:
                keep[k] = False
            said["near"] = near if isinstance(near, str) else [round(float(v), 1) for v in n0]
            said["within"] = w
        num = lambda nm: nm[:-4] if nm.lower().endswith(".dat") else nm
        if part:
            vals = [part] if isinstance(part, str) else list(part)
            # an id where a part number is asked for ("p519.p133.p161"): that part (a placed submodel: its parts)
            own_ = set(owners) | {o.rsplit(".", k_)[0] for o in owners for k_ in range(1, o.count(".") + 1)}
            ids_ = [p_ for p_ in vals if isinstance(p_, str) and p_ in own_]
            want = set()
            gone_ = []
            for p_ in vals:
                if p_ not in ids_:
                    try:
                        want.add(self._part_name(p_).lower())
                    except KeyError:
                        import re as _re
                        if _re.fullmatch(r"p\d+(\.p\d+)*", str(p_)):
                            # (of several asked, one not there: the others listed, that one named - one taken out
                            # of 21 ids failed the whole call; round 37)
                            if len(vals) > 1:
                                gone_.append(str(p_))
                                continue
                            raise KeyError(f"no part with the id {p_!r} in {mname} (`part` names a part number, "
                                           f"\"3024\"; an id is taken as that part when the model has it)" +
                                           self._id_elsewhere(p_, mname, owners))
                        if not ids_ and len(vals) == 1:
                            raise
            if gone_:
                said["not_in_the_model"] = gone_[:40]
            hit = np.array([ins.part.lower() in want for ins in insts], bool) if n else keep
            subs_ = {w_ for w_ in want if w_ in {m_.lower() for m_ in self.models}}
            if subs_ and n:
                # a submodel's name ("tram.ldr"): the single parts of each place it is put, and the ids of
                # those places (it answered n = 0 - no single part is called so)
                placed_ = {}
                for k_, ins in enumerate(insts):
                    d_ = next((d for d, (nm, _) in enumerate(ins.path) if nm.lower() in subs_), None)
                    if d_ is not None:
                        hit[k_] = True
                        placed_.setdefault(ins.path[d_][0], set()).add(".".join(owners[k_].split(".")[:d_ + 1]))
                said["placed_as"] = {nm: sorted(v_, key=lambda i_: [int(x_[1:]) if x_[1:].isdigit() else 0
                                                                   for x_ in i_.split(".")])
                                     for nm, v_ in placed_.items()}
                # ... and each place as a row of its own, before the parts inside: its id moves, turns or takes out
                # the whole of it (a designer took the first row - the tram's floor plate, "p875.p1" - for the
                # tram, and moved the plate inside it)
                rows_p = []
                refs_ = {r_.id: r_ for r_ in self.models[mname].refs}
                for nm, v_ in said["placed_as"].items():
                    for i_ in v_:
                        ks_ = [k_ for k_, o in enumerate(owners) if (o == i_ or o.startswith(i_ + ".")) and np.isfinite(lo[k_]).all()]
                        row_ = dict(id=i_, part=nm, parts=len(ks_))
                        if i_ in refs_:
                            row_["at"] = [round(float(v), 1) for v in refs_[i_].m[:3, 3]]
                            row_["step"] = refs_[i_].step
                        if ks_:
                            row_["low"] = [round(float(v), 1) for v in lo[ks_].min(0)]
                            row_["high"] = [round(float(v), 1) for v in hi[ks_].max(0)]
                        rows_p.append(row_)
                said["placements"] = dict(rows=rows_p[:40], what=(
                    "each place the submodel is put, by its own id: move_part, turn_part or remove_part on that id "
                    "takes the whole of it. They are the first rows of `parts` too (placed_submodel: true); the "
                    "rows after them are the single parts inside, by their dotted ids (one of those moves that "
                    "part inside the submodel)"))
            if ids_ and n:
                hit = hit | np.array([any(o == i_ or o.startswith(i_ + ".") for i_ in ids_) for o in owners], bool)
                said["taken_as_ids"] = ids_
            keep &= hit
        if color is not None and color != "":
            code = self._color(color)
            keep &= np.array([ins.color == code for ins in insts], bool) if n else keep
        if inside:
            keep &= np.array([o.startswith(str(inside) + ".") or o == inside for o in owners], bool) if n else keep
        ks = [int(k) for k in np.where(keep)[0]]
        if dist is not None:
            ks.sort(key=lambda k: (round(float(dist[k]), 2), k))
        joined = {}
        if joins and ks:
            sel = set(ks[max(0, int(offset)):max(0, int(offset)) + limit])
            _, _, rep = self._report(mname)
            for j in rep.joints:
                for a, b in ((j.a, j.b), (j.b, j.a)):
                    if a in sel:
                        kd = j.kind if j.exact else f"{j.kind}~{round(j.err, 1)}"
                        d_ = joined.setdefault(a, {}).setdefault(owners[b], {})
                        d_[kd] = d_.get(kd, 0) + 1
        scope = self.doc().scope
        titles = {}

        def title(nm):
            if nm not in titles:
                f = scope.file(nm)
                titles[nm] = " ".join((f.title if f else "").lstrip("~=_ ").split())[:48]
            return titles[nm]
        rows = []
        off_ = max(0, int(offset))
        step_of = {r.id: r.step for r in self.models[mname].refs}      # (the step it - or its submodel - comes in)
        for k in ks[off_:off_ + limit]:
            ins = insts[k]
            row = dict(id=owners[k], part=num(ins.part), what=title(ins.part), color=self.lib.colours.name(ins.color),
                       step=step_of.get(owners[k].split(".")[0]), at=[round(float(v), 1) + 0.0 for v in ins.m[:3, 3]],
                       low=[round(float(v), 1) for v in lo[k]], high=[round(float(v), 1) for v in hi[k]],
                       levels=[round(-float(hi[k][1]) / 8.0, 2) + 0.0, round(-float(lo[k][1]) / 8.0, 2) + 0.0])
            row.update(turn_of(ins.m))
            if box is not None and not whole and not bool(wholly[k]):
                row["reaches_out"] = True
            if dist is not None:
                row["away"] = round(float(dist[k]), 1)
            if joins:
                row["joined"] = joined.get(k, {})
            rows.append(row)
        if box is not None and not whole:
            said["wholly_in_the_box"] = int(sum(bool(wholly[k]) for k in ks))
        if box is not None and whole and ks:
            # (a figure partly in the box: whole=True left out the seated driver's arm and hand that reached out of
            # it, and moving "the driver" left them in the bus - a bus depot's designer, round 35)
            try:
                cut_ = self._figures_cut(mname, insts, owners, ks, title)
            except Exception:
                cut_ = []
            if cut_:
                said["figures_cut_by_the_box"] = dict(
                    left_out=cut_[:40], why="parts of figures listed here that are not wholly in the box - an arm or "
                                            "a hand reaching out of it: with them, the figures go whole")
        if said.get("placements") and not off_:
            # (the places come first in `parts` too: a designer took the first row of list_parts(part="rig.ldr")
            # for the vehicle and moved one brick inside it - with `placements` beside the rows, a round before)
            rows = [dict(r_, placed_submodel=True) for r_ in said["placements"]["rows"]] + rows
        out = dict(rev=self.rev, n=len(ks), **said, parts=rows)
        if off_:
            out["offset"] = off_
        if len(ks) > off_ + limit:
            out["more"] = len(ks) - off_ - limit
            out["next_offset"] = off_ + limit
        if ks:
            # (as a row's box is said: low, high, levels - a list of two corners was not what a station's designer
            # looked for; round 32)
            lo_a, hi_a = lo[ks].min(0), hi[ks].max(0)
            out["they_take_up"] = dict(low=[round(float(v), 1) for v in lo_a], high=[round(float(v), 1) for v in hi_a],
                                       levels=[round(-float(hi_a[1]) / 8.0, 2) + 0.0, round(-float(lo_a[1]) / 8.0, 2) + 0.0])
        return out

    def describe(self, model: str | None = None) -> dict:
        """A short overview: size, parts by kind, submodels and where they are used, steps."""
        mname = self._model_name(model) if model else self.main
        insts, owners = self._instances_of(mname)
        scope = self.doc().scope
        pts = []
        kinds = {}
        # a string, hose or cable laid by flex() or bunting() is the one part it stands for, as bom() counts it: its
        # sections were counted one by one (a seaside town's site, 3,024 parts said here, 2,690 in bom(); round 34)
        flex_of: dict = {}

        def flex_(nm):
            if nm not in flex_of:
                md_ = self.models.get(nm)
                flex_of[nm] = md_ is not None and any("GENERATED [generator=brickcad flex" in h for h in (md_.header or []))
            return flex_of[nm]
        seen_, n_parts = set(), 0
        for ins, own in zip(insts, owners):
            f = scope.flat(ins.part)
            if f is not None and len(f.tris):
                pts.extend(f.extent(ins.m))
            if ins.role == "decor":
                continue
            d_ = next((d for d, (nm, _) in enumerate(ins.path) if flex_(nm)), None)
            if d_ is not None:
                key_ = ".".join(str(own).split(".")[:d_ + 1])
                if key_ in seen_:
                    continue
                seen_.add(key_)
            n_parts += 1
            lf = scope.file(ins.part)
            if lf is not None and lf.alias_of and scope.file(lf.alias_of) is not None:
                lf = scope.file(lf.alias_of)
            t = (lf.title if lf else ins.part).lstrip("~=_")
            w = t.split()
            k = " ".join(w[:2]) if w and w[0] in ("Technic", "Minifig", "Train") else (w[0] if w else "?")
            kinds[k] = kinds.get(k, 0) + 1
        size = (np.vstack(pts).max(0) - np.vstack(pts).min(0)) if pts else np.zeros(3)
        uses = {}
        for m_, mdl in self.models.items():
            for r in mdl.refs:
                if r.name in self.models:
                    uses.setdefault(r.name, []).append(f"{m_}:{r.id}")
        mdl = self.models[mname]
        out = dict(model=mname, parts=n_parts, size_ldu=[round(float(v), 1) for v in size],
                   size_studs=[round(float(size[0]) / 20, 1), round(float(size[2]) / 20, 1)],
                   height_bricks=round(float(size[1]) / 24, 1),
                   kinds=dict(sorted(kinds.items(), key=lambda kv: -kv[1])[:15]),
                   submodels={n: dict(parts=1 if flex_(n) else len(self.models[n].refs), used_in=uses.get(n, []),
                                      **({"one_part": "a flexible part drawn in sections"} if flex_(n) else {}))
                              for n in self.models if n != self.main},
                   steps=len({r.step for r in mdl.refs}), rev=self.rev)
        props = self.properties(mname)
        if props:
            out["design_properties"] = props
        return out

    def physics(self, model: str | None = None, drive: str | None = None) -> dict:
        """Stability (centre of mass over the feet, weak stud joints) and mechanism (bodies, gear ratios;
        `drive`: id of the part that turns, to get every body's speed)."""
        from .physics import stability
        mname = self._model_name(model) if model else self.main
        insts, owners, rep = self._report(mname)
        scope = self.doc().scope
        ties = []
        try:
            mdl_ = self.models[mname]
            self._poses(mdl_)
            first = lambda pid: next((k for k, o in enumerate(owners) if o == pid or o.split(".")[0] == pid), None)
            for st_ in getattr(mdl_, "strings", {}).values():
                a_, b_ = first(st_["path"][-1].split(":")[0]), first(st_["path"][-2].split(":")[0])
                if a_ is not None and b_ is not None:
                    ties.append((a_, b_))
        except Exception:
            ties = []
        try:
            ok_ = self._loose_marks(mname)
        except Exception:
            ok_ = {}
        meant_ = lambda i_: any(i_ == j_ or i_.startswith(j_ + ".") for j_ in ok_)
        def told(st_):
            lowest_, floor_ = st_.pop("_lowest", {}), st_.pop("_floor", None)
            pieces_ = st_.pop("_pieces", None)
            try:
                wheels_ = self._wheels_on_floor(insts, owners, lowest_, floor_)
                if wheels_:
                    st_["wheels"] = wheels_
            except Exception:
                pass
            for w in st_.get("weak_joints", []):
                w["a"], w["b"] = owners[w["a"]], owners[w["b"]]
            st_["floating"] = [owners[k] for k in st_.get("floating", [])]
            st_["on_ground"] = sorted({owners[k] for k in st_.get("on_ground", [])})
            st_["tipping"] = [owners[k] for k in st_.get("tipping", [])]
            if ok_ and pieces_ and len(pieces_) > 1:
                # what the designer marked as meant to lie loose (loose_on_purpose: a car parked on the road, a tram
                # on its rails) is no loose piece, as check() says it: said apart. A street's parked car, which
                # rests on the road above the floor, was "floating" with "pieces": 2 (round 31). Tipping, it is
                # still said so
                marked = [ks for ks in pieces_ if self._meant_loose(ks, insts, owners, meant_)]
                rest = [ks for ks in pieces_ if not self._meant_loose(ks, insts, owners, meant_)]
                if marked and rest:
                    gone = {owners[k] for ks in marked for k in ks}
                    st_["floating"] = [x for x in st_["floating"] if x not in gone]
                    st_["pieces"] = len(rest)
                    st_["loose_on_purpose"] = [
                        dict(parts=[owners[k] for k in sorted(ks)][:12], n=len(ks),
                             why=next((ok_[j_] for j_ in ok_ if any(owners[k] == j_ or owners[k].startswith(j_ + ".")
                                                                     for k in ks)), ""))
                        for ks in marked][:20]
            return st_
        st = told(stability(insts, scope, rep.joints, ties=ties))
        if st.get("stands") is False and st.get("pieces", 1) <= 1 and not st.get("floating"):
            # drawn a hair off the table - a car on its springs, two tyres 1.4 LDU off the floor: set down it
            # rocks a fraction of a degree and stands on all four. Judged as it rests then, and said. (It was
            # "does not stand", a thing to fix before delivery, until settle(apply=True) had redrawn it.) Not
            # where a wheel still hangs in the air after that: a tyre of another size is a fault, not a drawing
            try:
                down = self._set_down(insts, scope, rep.joints, ties)
            except Exception:
                down = None
            if down is not None:
                st2 = told(down[0])
                if st2.get("stands") and not (st2.get("wheels") or {}).get("off_the_floor"):
                    n_ = len(st["on_ground"])
                    deg_ = f"{down[1]:g} degrees" if down[1] >= 0.1 else "less than a tenth of a degree"
                    st2["set_down"] = dict(
                        what=f"judged as it rests set down on the table: as drawn it lies on {n_} "
                             f"part{'s' if n_ != 1 else ''} with the others a hair off the floor, and rocks {deg_} "
                             f"onto its feet. Leave it as drawn: settle(apply=True) would turn the whole model "
                             f"that much off the grid it is drawn on",
                        rocks_deg=down[1],
                        as_drawn=dict(stands=False, tip_margin_ldu=st["tip_margin_ldu"], on_ground=st["on_ground"][:8]))
                    st = st2
        from . import motion
        mech = motion.mechanism(self, model)
        if drive is not None:
            mech["speeds"] = motion.speeds(self, drive, model)
        return dict(stability=st, mechanism=mech)

    def _set_down(self, insts, scope, joints, ties, most_deg: float = 1.0):
        """The model set down as it is drawn and let go, where that is a rock of at most `most_deg` degrees onto
        a stance that holds: -> (its stability there, the degrees it rocked), or None - it stands as drawn, or
        it tips further than that (it falls over, it comes to rest on its side)."""
        import dataclasses
        from .physics import settle, stability
        r = settle(insts, scope)
        if r.get("error") or not r.get("stands") or not r.get("tips") or float(r.get("turned_deg", 99.0)) > most_deg:
            return None
        T = np.asarray(r["T"], float)
        R, t = T[:3, :3], T[:3, 3]
        ins2 = [dataclasses.replace(i, m=T @ i.m) for i in insts]
        js2 = [j if j.point is None else
               dataclasses.replace(j, point=R @ np.asarray(j.point, float) + t,
                                   axis=None if j.axis is None else R @ np.asarray(j.axis, float))
               for j in joints]
        return stability(ins2, scope, js2, ties=ties), float(r["turned_deg"])

    def _wheels_on_floor(self, insts, owners, lowest, floor, tol: float = 1.0):
        """The model's tyres (wheels, where it has no tyres) one by one, as it lies: which touch the floor and how
        far off it the others are - and, when they are of several sizes, that. None for fewer than two."""
        if floor is None:
            return None
        scope = self.doc().scope
        kind = {}
        for k in lowest:
            t = " ".join((self.an.title_of(insts[k], scope) or "").lstrip("~=_ ").lower().split())
            if t.startswith(("tyre", "tire")) or " tyre " in f" {t} ":
                kind[k] = "tyre"
            elif (t.startswith("wheel ") or " wheel " in f" {t} ") and not any(
                    w_ in t for w_ in ("holder", "arch", "bearing", "cover", "steering wheel", "wheel hub", "axle",
                                       "mudguard", "fork", "suspension", "bracket", "spoked wheel centre")):
                kind[k] = "wheel"
        use = [k for k, v in kind.items() if v == "tyre"] or [k for k, v in kind.items() if v == "wheel"]
        if len(use) < 2:
            return None
        num = lambda nm: nm[:-4] if nm.lower().endswith(".dat") else nm

        def across(k):
            f = scope.flat(insts[k].part)
            lo_, hi_ = f.bbox()
            return round(float(max(hi_ - lo_)), 1)
        rows = sorted((round(floor - lowest[k], 1) + 0.0, owners[k], k) for k in use)
        on = [o for d, o, _ in rows if d <= tol]
        off = [dict(id=o, part=num(insts[k].part), off_the_floor_ldu=d) for d, o, k in rows if d > tol]
        out = dict(what="tyres" if kind[use[0]] == "tyre" else "wheels", n=len(use), on_the_floor=on[:24],
                   off_the_floor=off[:24])
        sizes = {}
        for k in use:
            sizes.setdefault((num(insts[k].part), across(k)), []).append(owners[k])
        if len({d_ for _, d_ in sizes}) > 1:
            out["sizes"] = [dict(part=p_, across_ldu=d_, n=len(ids_), ids=ids_[:8])
                            for (p_, d_), ids_ in sorted(sizes.items(), key=lambda kv: -kv[0][1])]
        if off:
            least = min(r_["off_the_floor_ldu"] for r_ in off)
            out["why"] = (f"as it lies, {len(on)} of {len(use)} {out['what']} touch the floor" if on else
                          f"none of the {len(use)} {out['what']} touches the floor: the model lies on something else") + \
                (f"; the others are {least:g} LDU or more off it" if on else f" (the nearest is {least:g} LDU off it)") + \
                (": they are of different sizes - the bigger ones touch first" if "sizes" in out and on else "")
        return out

    def take_out(self, part: str, model: str | None = None, without=None) -> dict:
        """Can this part be taken out of the model as it stands, and which way (assembly.take_out)? without:
        parts or placed submodels taken to be out already."""
        from . import assembly
        return assembly.take_out(self, part, model, without=without)

    def lift_off(self, sections, model: str | None = None) -> dict:
        """A building's floors and roof, top first: does each come off straight up once the ones above it are
        off, does it hold together as one piece, and what holds it to what is under it? A section that is a list
        is lifted as one: a train's coupled vehicles, ["loco", "coach1", "coach2"]."""
        from . import assembly
        mname = self._model_name(model) if model else self.main
        try:
            ids = self._lift_off_sections(sections, mname)
        except KeyError:
            # the floors of a building that stands in the scene, named in the scene: lifted in the building's
            # own model when they all stand in it and it is placed once (a harbour's designer was refused
            # lift_off(["wh_roof.ldr", "wh_f2.ldr", "wh_f1.ldr"]) and found model="warehouse.ldr" by trying)
            home = self._lift_off_home(sections, mname)
            if home is None:
                raise
            bm, secs, did = home
            out = self.lift_off(secs, bm)
            return dict(lifted_in=dict(model=bm, placed_as=did,
                                       what=f"the sections stand in {bm}, placed once in {mname} (as {did}): lifted "
                                            f"there - what stands round {did} in {mname} is not looked at "
                                            f"(lift_off([{did!r}]) for the whole of it)"), **out)
        # a section with no parts yet - a roof begun as a submodel and placed, nothing in it - is left out, and said
        # (a modular's builder heard "no part 'p4' in this model" for a roof saved before it was built, round 37)
        empty_ = []

        def n_parts_(rid):
            r_ = next((r for r in self.models[mname].refs if r.id == rid), None)
            if r_ is None or r_.name not in self.models:
                return 1
            try:
                return len(self._instances_of(r_.name)[0])
            except Exception:
                return 1
        kept_ = []
        for x_ in ids:
            xs_ = x_ if isinstance(x_, tuple) else (x_,)
            full_ = tuple(y_ for y_ in xs_ if n_parts_(y_) > 0)
            empty_ += [y_ for y_ in xs_ if y_ not in full_]
            if full_:
                kept_.append(full_ if len(full_) > 1 else full_[0])
        if empty_ and not kept_:
            raise KeyError(f"{', '.join(empty_)} ha{'s' if len(empty_) == 1 else 've'} no parts yet: nothing to lift")
        A = assembly.Assembly(self, model)
        out = self._lift_off(kept_, model, A)
        if empty_:
            names_ = [next((r.name for r in self.models[mname].refs if r.id == y_), y_) for y_ in empty_]
            out["left_out"] = dict(ids=empty_, what=f"{', '.join(f'{y_} ({n_})' for y_, n_ in zip(empty_, names_))} "
                                                    f"ha{'s' if len(empty_) == 1 else 've'} no parts yet: left out")
        return out

    def _lift_off_sections(self, sections, mname) -> list:
        ids = []
        for x in sections:
            if isinstance(x, (list, tuple)):
                # (a train coupled up: each vehicle alone is held by its couplings to the next - round 32's
                # station could lift only one at a time)
                one_ = []
                for y in x:
                    got_ = self.lift_off_ids([y], mname)
                    one_ += [g_ for g_ in got_ if g_ not in one_]
                ids.append(tuple(one_) if len(one_) > 1 else one_[0])
                continue
            ids += self.lift_off_ids([x], mname)
        return ids

    def _lift_off_home(self, sections, mname):
        """(model, the sections as named there, its dotted id) for the one submodel placed once in mname, at any
        depth, that all the sections stand in - or None."""
        placed = {}
        todo = [(mname, "")]
        while todo:
            m_, pre = todo.pop()
            for r in self.models[m_].refs:
                if r.name in self.models:
                    did = f"{pre}.{r.id}" if pre else r.id
                    placed.setdefault(r.name, []).append(did)
                    todo.append((r.name, did))
        for bm, dids in sorted(placed.items(), key=lambda kv: kv[1][0].count(".")):
            if len(dids) != 1:
                continue
            pre = dids[0] + "."

            def here(y):
                y = str(y)
                return y[len(pre):] if y.startswith(pre) else y
            secs = [[here(y) for y in x] if isinstance(x, (list, tuple)) else here(x) for x in sections]
            try:
                self._lift_off_sections(secs, bm)
            except KeyError:
                continue
            return bm, secs, dids[0]
        return None

    def lift_off_ids(self, sections, mname: str) -> list:
        """The ids lift_off() lifts, from what it is given: ids of placed parts or submodels, or the names of
        submodels placed once."""
        ids = []
        for x in sections:
            x = str(x)
            if x in {r.id for r in self.models[mname].refs}:
                ids.append(x)
                continue
            sub = self._model_name(x) if x.lower().endswith((".ldr", ".dat", ".mpd")) or self._model_name(x) in self.models else None
            hit = [r.id for r in self.models[mname].refs if sub is not None and self._model_name(r.name) == sub]
            if len(hit) != 1:
                inside = ""
                if "." in x:
                    # a floor of a building that stands in a street: the building's own model is where it is lifted
                    try:
                        head, last = x.rsplit(".", 1)
                        _, r_h, _ = self.locate(head, mname)
                        bm = self._model_name(r_h.name)
                        if bm in self.models:
                            inside = (f" - {x} is {last} inside {head} ({bm}): lift_off([..., {last!r}, ...], "
                                      f"model={bm!r}) lifts the sections of that building")
                    except Exception:
                        inside = ""
                raise KeyError(f"{x!r}: give the id of a placed part or submodel (or the name of a submodel placed "
                               f"once){' - it is placed ' + str(len(hit)) + ' times' if hit else ''}{inside}")
            ids.append(hit[0])
        return ids

    def _lift_off(self, ids, model, A) -> dict:
        from . import assembly
        mname = self._model_name(model) if model else self.main
        rows, ok = [], True
        for n_, sid in enumerate(ids):
            above = [a_ for x_ in ids[:n_] for a_ in (x_ if isinstance(x_, tuple) else (x_,))]
            if isinstance(sid, tuple):
                row = self._lift_group(sid, above, model, A)
                if not row["comes_off_up"] or row.get("pieces_by_itself", 1) > 1:
                    ok = False
                rows.append(row)
                continue
            r_ = assembly.take_out(self, sid, model, without=above, A=A, up_too=True)
            way = r_.get("way")
            up = r_.get("comes_out") and (way == "up" or (isinstance(way, list) and way and way[-1] == "up"))
            row = dict(section=sid, name=self.find(sid, model).name, with_off_first=above,
                       comes_off_up=bool(up))
            if not r_.get("comes_out"):
                # what stops it going up, and what bars it turning off on the way - not what it stands on, which
                # holds it every other way (a market's shop floor named the baseplate under it beside the lamp
                # head under its cornice that stopped it; round 33)
                u_ = r_.get("up_stopped_by") or {}
                # (what stops it straight up alone: what stands round it where it stops - a plate under it, plants
                # at its edge - sent a campus block's builder to take 24 garden parts out for nothing; round 35.
                # They stay in going_up_runs_into's `also`)
                way_ = [x_ for x_ in [u_.get("runs_into"), u_.get("held_by")] if x_]
                row["in_the_way"] = list(dict.fromkeys(way_)) or r_.get("in_the_way")
                row["tried"] = r_.get("tried")
            elif not up:
                row["comes_out_only"] = way
            if not up and r_.get("up_stopped_by"):
                # (what it runs into going straight up, named - with the model it is in: "up, then +x" alone left a
                # museum's designer to guess)
                st_ = dict(r_["up_stopped_by"])
                for k_ in ("runs_into", "held_by"):
                    if st_.get(k_):
                        try:
                            st_[k_ + "_what"] = self.find(st_[k_].split(".")[0], model).name.removesuffix(".dat")
                        except Exception:
                            pass
                row["going_up_runs_into"] = st_
                who_ = st_.get("runs_into") or st_.get("held_by")
                if who_:
                    row["says"] = (f"lifted straight up it {'runs into' if st_.get('runs_into') else 'is held by'} "
                                   f"{who_}{' (' + st_[('runs_into' if st_.get('runs_into') else 'held_by') + '_what'] + ')' if st_.get(('runs_into' if st_.get('runs_into') else 'held_by') + '_what') else ''}"
                                   f"{' after ' + format(st_['after_ldu'], 'g') + ' LDU' if st_.get('after_ldu') else ''}"
                                   f"{' - its ' + str(st_['its_part']) + ' meets ' + str(st_['meets']) if st_.get('its_part') and st_.get('meets') else ''}: "
                                   f"that has to be off first (put it in the section above, or in this one) or not over it")
            # in one piece by itself?
            ref = self.find(sid, model)
            if self._model_name(ref.name) in self.models:
                try:
                    pc = self.check(ref.name)
                    row["pieces_by_itself"] = pc.get("pieces")
                    if (pc.get("pieces") or 1) > 1 and pc.get("loose"):
                        # (which parts each is: a dormitory's builder had "pieces_by_itself": 3 and worked the
                        # three out by hand - round 35)
                        row["loose_pieces"] = dict(
                            each=[p_[:8] + ([f"+{len(p_) - 8}"] if len(p_) > 8 else []) for p_ in pc["loose"][:6]],
                            what=f"the pieces besides its main one, by their ids in {ref.name} (in this model "
                                 f"'{sid}.<id>'): each is joined to nothing else of the storey")
                except Exception:
                    pass
            # what holds it to the rest (joints to parts not in it and not above it)
            held = {}
            joined_ = self.verdict([sid], model).get("joined", {})
            for j_ in joined_.items():
                other, kinds = j_
                if other.split(".")[0] in above:
                    continue
                for k_, v_ in (kinds.items() if isinstance(kinds, dict) else []):
                    held[k_] = held.get(k_, 0) + v_
            row["held_below_by"] = held
            row.update(self._held_not_by_studs(joined_, above, (), model))
            if not held and n_ < len(ids) - 1:
                row["note"] = "joined to nothing under it: it only rests there"
            if not up or (row.get("pieces_by_itself") or 1) > 1:
                ok = False
            rows.append(row)
        return dict(sections=rows, all_lift_off=ok,
                    says=("each comes off straight up, the top one first" if ok else
                          "not every section comes off straight up in one piece: see each row"))

    def _lift_group(self, ids, above, model, A) -> dict:
        """lift_off() of several placed parts or submodels as one (a coupled train): straight up together past
        all that is left, in how many pieces they are by themselves, and what holds them to the rest."""
        mname = self._model_name(model) if model else self.main
        gs = []
        for x in ids:
            g_ = A._find(x) if x in A.gid or x in A.alias else None
            if g_ is None or g_ not in A.gid:
                raise KeyError(f"no part {x!r} in this model")
            if g_ not in gs:
                gs.append(g_)
        there = np.ones(len(A.order), bool)
        for x in gs + [A._find(a_) for a_ in above if a_ in A.gid or a_ in A.alias]:
            there[A.gid[x]] = False
        A.turned_off, A.stopped_by = None, None
        ok_u, r_u = A.way_out(tuple(gs), np.array([0.0, -1.0, 0.0]), there)
        up = bool(ok_u) and A.turned_off is None
        row = dict(section=list(ids), name=[self.find(x, model).name for x in ids], with_off_first=above,
                   comes_off_up=up)
        st_ = {}
        if ok_u and not up and A.stopped_by:
            st_ = dict(runs_into=A.stopped_by[0], after_ldu=A.stopped_by[1], **(getattr(A, "stopped_meet", None) or {}))
            far_, w_ = A.turned_off
            row["comes_out_only"] = ["up", assembly._name_dir(w_)]
        elif not ok_u:
            st_ = {k_: v_ for k_, v_ in dict(runs_into=r_u.get("blocked_by"), held_by=r_u.get("held_by"),
                                              how=r_u.get("how"), after_ldu=r_u.get("after"),
                                              its_part=r_u.get("its_part"), meets=r_u.get("meets")).items() if v_}
        if st_:
            for k_ in ("runs_into", "held_by"):
                if st_.get(k_):
                    try:
                        st_[k_ + "_what"] = self.find(st_[k_].split(".")[0], model).name.removesuffix(".dat")
                    except Exception:
                        pass
            row["going_up_runs_into"] = st_
        # in how many pieces by themselves: their parts joined among themselves
        insts, owners, rep_ = self._report(mname)
        mine = {k for k, o in enumerate(owners) if o.split(".")[0] in set(ids)}
        root = {k: k for k in mine}

        def find_(k):
            while root[k] != k:
                root[k] = root[root[k]]
                k = root[k]
            return k
        for j in rep_.joints:
            if j.a in mine and j.b in mine:
                ra, rb = find_(j.a), find_(j.b)
                if ra != rb:
                    root[ra] = rb
        row["pieces_by_itself"] = len({find_(k) for k in mine}) if mine else 0
        if row["pieces_by_itself"] > 1:
            by_root_ = collections.defaultdict(list)
            for k in mine:
                by_root_[find_(k)].append(k)
            pcs_ = sorted(by_root_.values(), key=len, reverse=True)
            try:
                nm_ = lambda k: owners[k]
                row["loose_pieces"] = dict(
                    each=[sorted({nm_(k) for k in p_})[:8] for p_ in pcs_[1:7]],
                    what="the pieces besides its main one: each is joined to nothing else of the section")
            except Exception:
                pass
        held = {}
        joined_ = self.verdict(list(ids), model).get("joined", {})
        for other, kinds in joined_.items():
            if other.split(".")[0] in above or other.split(".")[0] in ids:
                continue
            for k_, v_ in (kinds.items() if isinstance(kinds, dict) else []):
                held[k_] = held.get(k_, 0) + v_
        row["held_below_by"] = held
        row.update(self._held_not_by_studs(joined_, above, ids, model))
        if not held:
            row["note"] = "joined to nothing under them: they only rest there"
        return row

    def _id_elsewhere(self, rid: str, mname: str, owners=()) -> str:
        """Where an id asked of one model is a part of another: a frame's builder asked list_parts(part=) for an id
        wall(model="F1.ldr") had given, without model=, and heard nothing of F1 (round 33)."""
        if "." in rid:
            return ""
        subs_ = []
        for nm, md in self.models.items():
            if nm == mname:
                continue
            r_ = next((r for r in md.refs if r.id == rid), None)
            if r_ is not None:
                subs_.append((getattr(md, "display", "") or nm, r_.name.lower().removesuffix(".dat")))
        if not subs_:
            return ""
        placed_ = []
        for o in owners:
            head, _, tail = str(o).rpartition(".")
            if tail != rid or not head:
                continue
            try:
                _, hr_, _ = self.locate(head, mname)
                if any(self._model_name(hr_.name) == self._model_name(nm) for nm, _ in subs_):
                    placed_.append(o)
            except Exception:
                continue
        return (" - " + "; ".join(f"{nm} has a {rid} ({what}): list_parts(part={rid!r}, model={nm!r})"
                                  for nm, what in subs_[:3]) +
                (f"; placed in {mname} it is {', '.join(sorted(set(placed_))[:4])}" if placed_ else ""))

    def _held_not_by_studs(self, joined: dict, above, ids, model) -> dict:
        """The parts under a section that hold it by more than studs - a pin, an axle, a clip - by id and part:
        a city centre's builder read `held_below_by: {"stud": 114, "pin": 2}` and could not find the two pins
        to see that its storey still comes off straight up (round 33)."""
        rows = []
        for other, kinds in joined.items():
            top_ = other.split(".")[0]
            if top_ in above or top_ in ids or not isinstance(kinds, dict):
                continue
            by_ = {k_: v_ for k_, v_ in kinds.items() if k_ not in ("stud", "fixed")}
            if not by_:
                continue
            try:
                _, r_, _ = self.locate(other, model)
                what_ = r_.name.lower().removesuffix(".dat")
            except Exception:
                what_ = ""
            rows.append(dict(part=other, **({"is": what_} if what_ else {}), by=by_))
        return {} if not rows else {"held_below_not_by_studs": rows[:12]}

    def off_its_grid(self, model: str | None = None):
        """The small turn most of the model's parts share off the grid, or None when it stands on it:
        (rotation vector in radians, how many parts share it, how many stand within a degree and a half of the
        grid at all). A model turned to where it rests and saved so (settle(apply=True)) is found by this."""
        mname = self._model_name(model) if model else self.main
        ws = []
        for r in self.models[mname].refs:
            R = np.asarray(r.m[:3, :3], float)
            n_ = np.linalg.norm(R, axis=0)
            if (n_ < 1e-9).any():
                continue
            Rn = R / n_
            Q = np.zeros((3, 3))
            rows_ = np.argmax(np.abs(Rn), axis=0)
            if len(set(int(x) for x in rows_)) < 3:
                continue
            for j, i in enumerate(rows_):
                Q[i, j] = 1.0 if Rn[i, j] > 0 else -1.0
            D = Rn @ Q.T
            w = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]) / 2.0
            if float(np.linalg.norm(w)) < math.radians(1.5):
                ws.append(w)
        if len(ws) < 3:
            return None
        ws = np.array(ws)
        off = ws[np.linalg.norm(ws, axis=1) > 1e-4]
        if len(off) < max(3, 0.5 * len(ws)):
            return None
        w0 = np.median(off, axis=0)
        same = int((np.linalg.norm(ws - w0, axis=1) < 2e-4).sum())
        if same < max(3, 0.5 * len(ws)) or float(np.linalg.norm(w0)) <= 1e-4:
            return None
        return w0, same, len(ws)

    def square_up(self, model: str | None = None, apply: bool = True) -> dict:
        """Turn the whole model back onto the grid it was drawn on: the small turn most of its parts share is
        taken out, and the shift that came with it (one undo)."""
        mname = self._model_name(model) if model else self.main
        refs = self.models[mname].refs
        got = self.off_its_grid(model)
        if got is None:
            return dict(parts=len(refs), turned_deg=0.0, what="the model stands on its grid: nothing was changed")
        w0, same, near = got
        ang = float(np.linalg.norm(w0))
        k = w0 / ang
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        Rb = np.eye(3) - math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)       # the turn taken back
        # where the parts then stand: the part of a unit most of them are off by, on each axis, goes too
        P = np.array([Rb @ np.asarray(r.m[:3, 3], float) for r in refs])
        shift = np.zeros(3)
        for a in range(3):
            res = np.round(P[:, a] - np.round(P[:, a]), 2)
            vals, counts = np.unique(res, return_counts=True)
            if counts.max() >= 0.5 * len(refs) and abs(float(vals[counts.argmax()])) > 5e-3:
                best = float(vals[counts.argmax()])
                pick = np.abs(res - best) < 0.011
                shift[a] = -float(np.mean((P[:, a] - np.round(P[:, a]))[pick]))
        out = dict(parts=len(refs), turned_deg=round(math.degrees(ang), 3),
                   about=[round(float(x), 3) for x in k], moved_ldu=[round(float(x), 3) for x in shift],
                   parts_that_shared_the_turn=same)
        if not apply:
            out["dry_run"] = "nothing was changed"
            return out
        self._snapshot()
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = Rb, shift
        for r in refs:
            m_ = T @ r.m
            # (what a turn of a fraction of a degree leaves in the last places is not kept: the grid is whole
            # numbers, a part's own turn tenths of thousandths)
            m_[:3, 3] = np.round(m_[:3, 3], 3)
            m_[:3, :3] = np.round(m_[:3, :3], 6)
            r.m = m_
        self._doc_cache = None
        self._mech_cache = self._mech_cache_road = self._mech_cache_slide = self._parts_cache = None
        self._stand = None
        left = self.off_its_grid(model)
        out.update(rev=self.rev, on_its_grid=left is None,
                   what="the whole model was turned back onto the grid it was drawn on (undo() takes it back)")
        return out

    def settle(self, model: str | None = None, apply: bool = False, toward=None) -> dict:
        """Where the model comes to rest when it is set down as it is posed and let go (physics.settle).
        apply=True turns the whole model there (one undo)."""
        from .physics import settle
        mname = self._model_name(model) if model else self.main
        insts, owners = self._instances_of(mname)
        r = settle(insts, self.doc().scope, toward=toward)
        if r.get("error"):
            return r
        T = r.pop("T")
        rest_ks_ = list(r["rests_on"])
        full_ = sorted({owners[k] for k in r["rests_on"]}, key=lambda x: (x.count("."), len(x), x))
        r["rests_on"] = sorted({o.split(".")[0] for o in full_}, key=lambda x: (len(x), x))[:20]
        if any("." in o for o in full_):
            # (a model that is one placed submodel: "p519" says nothing - the parts themselves, with what they are)
            num_ = lambda nm: nm[:-4] if nm.lower().endswith(".dat") else nm
            r["rests_on_parts"] = [dict(id=owners[k], part=num_(insts[k].part))
                                   for k in sorted(set(r_ for r_ in rest_ks_), key=lambda k: owners[k])][:16]
        free = [t for t in r["tips"] if not t.get("leaned")]
        r["as_built"] = "it stands as it is: nothing tips" if not free and toward is None else \
            "leaned as asked until it touched down, it stays there" if not free else \
            (("leaned as asked, it" if toward is not None else "it does not stand as it is: it") +
             f" tips {len(free)} time{'s' if len(free) != 1 else ''} before it rests")
        if apply and r["tips"]:
            self._snapshot()
            for ref in self.models[mname].refs:
                ref.m = T @ ref.m
            self._doc_cache = None
            r["rev"] = self.rev
            r["applied"] = "the whole model was turned to where it rests (undo() takes it back)"
            turned_ = float(r.get("turned_deg") or 0.0)
            if 0.0 < turned_ < 1.0:
                # (a chassis set down so and saved was 0.134 degrees off its grid: whoever built its body on it
                # had to convert every coordinate)
                r["off_its_grid"] = (
                    f"the model now stands {turned_:g} degrees off the grid it was drawn on: every position given "
                    f"by coordinates from here on is off by that (connectors still meet). physics() and review() "
                    f"judge a model drawn a hair off the table as it rests without this - undo() takes it back")
        elif r["tips"]:
            r["dry_run"] = "nothing was changed: apply=True turns the model to where it rests"
        return r

    def mechanism(self, model: str | None = None, ground: str | None = None) -> dict:
        """What can move in the model as it stands: every independent motion with the bodies in it and their
        speeds, the gear meshes, and gears that nearly mesh (kinematics.py)."""
        from . import motion
        return motion.mechanism(self, model, ground)

    def travel(self, part: str, about: str | None = None, slide: bool = False, hold=None, ground: str | None = None,
               model: str | None = None, picture=None, lat: float = 30.0, lon: float = 45.0, turns=None,
               watch=None, axis=None, budget: float = 90.0) -> dict:
        """How far a mechanism goes each way from where it stands, and what ends it."""
        from . import motion
        return motion.travel(self, part, about=about, slide=slide, hold=hold, ground=ground, model=model,
                             picture=picture, lat=lat, lon=lon, turns=turns, watch=watch, axis=axis, budget=budget)

    def gap(self, a, b, model: str | None = None) -> float | None:
        """The free space between two parts (or two lists of parts): the least distance between their surfaces."""
        from . import motion
        mname = self._model_name(model) if model else self.main
        insts, owners = self._instances_of(mname)
        return motion.gap_between(self, insts, owners, self.doc().scope, a, b)

    def assembly_check(self, model: str | None = None, budget: float = 60.0) -> dict:
        """Can every part be put in, in the order the model was built? (assembly.py)"""
        from . import assembly, modelmemo
        mname = self._model_name(model) if model else self.main
        # (a model asked again unchanged - a submodel the designer did not touch: its answer from before)
        return modelmemo.run(self, mname, "assembly_check", (budget,), lambda: assembly.check(self, model, budget),
                             budget=budget)

    def mirrored(self, a, b, model: str | None = None, across=None) -> dict:
        """Are two parts (or two groups of parts) each other's mirror image, and if not, how far off? The
        mirror stands half way between them, square to the line from one to the other. `off_by_deg`: the turn
        that would bring b onto a's reflection (two jaws geared across a worm: half a tooth), `about` its axis,
        `furthest_ldu` how far the worst corner of b is from where the reflection has it."""
        mname = self._model_name(model) if model else self.main
        insts, owners = self._instances_of(mname)
        scope = self.doc().scope

        def corners(group):
            ids = {group} if isinstance(group, str) else set(group)
            pts = []
            for ins, o in zip(insts, owners):
                if (o in ids or o.split(".")[0] in ids) and ins.role in ("part", "chain"):
                    f = scope.flat(ins.part)
                    if f is None or not len(f.tris):
                        continue
                    lo, hi = f.bbox()
                    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                    pts.append(c @ ins.m[:3, :3].T + ins.m[:3, 3])
            if not pts:
                raise KeyError(f"no parts {sorted(ids)}")
            return np.vstack(pts)
        A, B = corners(a), corners(b)
        if len(A) != len(B):
            return dict(mirrored=False, why=f"not the same number of parts on each side ({len(A) // 8} and {len(B) // 8})")
        # the mirror: between two things that are known to mirror each other when given (the two pivots of two
        # jaws), else between the two groups themselves - which follows them when one has turned, and then
        # shows less than the whole turn
        if across:
            ca, cb = corners(across[0]).mean(0), corners(across[1]).mean(0)
        else:
            ca, cb = A.mean(0), B.mean(0)
        d = cb - ca
        if np.linalg.norm(d) < 1.0:
            return dict(mirrored=False, why="the two are in the same place: no mirror between them")
        n = d / np.linalg.norm(d)
        mid = (ca + cb) / 2
        Ar = A - 2.0 * np.outer((A - mid) @ n, n)                  # a, seen in the mirror
        nn = lambda P, Q: np.argmin(np.linalg.norm(P[:, None, :] - Q[None, :, :], axis=2), axis=1)
        idx = nn(Ar, B)
        far = float(np.linalg.norm(Ar - B[idx], axis=1).max())
        R = np.eye(3)
        for _ in range(4):                                          # the turn that lays b on the reflection
            P, Q = Ar - Ar.mean(0), B[idx] - B[idx].mean(0)
            U, _, Vt = np.linalg.svd(P.T @ Q)
            D = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(Vt.T @ U.T)))])
            R = Vt.T @ D @ U.T
            idx = nn((Ar - Ar.mean(0)) @ R.T + B[idx].mean(0), B)
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1) / 2))))
        ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        ax = ax / np.linalg.norm(ax) if np.linalg.norm(ax) > 1e-9 else np.zeros(3)
        r3 = lambda v: [round(float(x), 3) + 0.0 for x in v]
        ok = ang < 0.5 and far < 0.5
        return dict(mirrored=ok, off_by_deg=round(ang, 2), **({"about": r3(ax)} if ang >= 0.05 else {}),
                    furthest_ldu=round(far, 1),
                    mirror=dict(through=r3(mid), normal=r3(n),
                                taken_from="the two parts named in across=" if across else
                                "the two groups themselves (across=[x, y], two fixed parts that mirror each other - "
                                "the pivots - gives the deviation from the design's own mirror)"))

    def plan_steps(self, model: str | None = None, max_parts: int = 6, apply: bool = True, keep: bool = True) -> dict:
        """Building steps the model can be put together in (assembly.py) - each sticker in its part's step."""
        from . import assembly
        with self.one_step():                       # (one undo step with the plan's)
            from . import modelmemo
            out = modelmemo.run(self, self._model_name(model) if model else self.main, "plan_steps",
                                (max_parts, apply, keep), lambda: assembly.plan_steps(self, model, max_parts, apply,
                                                                                     keep=keep), changes=apply)
            if apply:
                moved = assembly.stickers_with_their_parts(self, model)
                if moved:
                    out["stickers_with_their_parts"] = len(moved)
                    if "steps" in out:
                        out["steps"] = len({r.step for r in self.model(model).refs})
        return out

    def gear_places(self, gear: str, meshing_with: str, model: str | None = None, limit: int = 12) -> dict:
        """Free holes and shafts on which `gear` would be in mesh with the placed toothed part `meshing_with`."""
        from .gearplace import gear_places
        return gear_places(self, gear, meshing_with, model, limit)

    def actuator_places(self, swings: str, actuator: str = "", closed: float | None = None,
                        stroke: float | None = None, model: str | None = None, limit: int = 12,
                        ground: str | None = None, want_deg: float = 0.0) -> dict:
        """Pairs of free holes a linear actuator fits between to swing the part `swings` (actuate.actuator_places)."""
        from .actuate import actuator_places
        return actuator_places(self, swings, actuator, closed, stroke, model, limit, ground, want_deg)

    def _placed(self, pid: str, model: str | None = None) -> None:
        """Is `pid` a part of the model - also one inside a placed submodel, by the id list_parts() and
        mechanism() give it ("p1.p919")? Raises as find() does when it is not."""
        if "." not in pid:
            self.find(pid, model)
            return
        _, owners = self._instances_of(self._model_name(model) if model else self.main)
        if pid not in owners:
            raise KeyError(f"no part {pid!r} (ids inside a placed submodel are written as list_parts() gives "
                           f"them: 'p1.p919')")

    def add_string(self, name: str, wound_on: str, to: str, over=None, length: float | None = None,
                   winds: str = "+", model: str | None = None, hang: bool = True, falls: int = 1,
                   drum_radius: float | None = None) -> dict:
        """Note a string in the model: from the drum (or fixed part) `wound_on`, over the parts in `over`, to
        the part `to` that hangs on it. hang: put what hangs plumb under the last thing the string runs over
        now (the same undo step)."""
        from . import strings as _strings
        mdl = self.model(model)
        self._poses(mdl)
        name = "_".join(str(name).split())
        if not name:
            raise ValueError("a string needs a name")
        path = [str(wound_on)] + [str(x) for x in (over or [])] + [str(to)]
        for ref in path:
            self._placed(ref.split(":")[0], model)
        self._snapshot()
        self._mech_cache = self._mech_cache_road = self._mech_cache_slide = self._parts_cache = None                      # (what a string lifts is looked at anew: it may slide on rails)
        mdl.strings[name] = dict(length=float(length) if length else None,
                                 winds=-1 if str(winds).strip().startswith("-") else 1, path=path,
                                 falls=max(1, int(falls or 1)), by_drive=True,
                                 r=float(drum_radius) if drum_radius else None)
        row = next((r for r in _strings.describe(self, model) if r["name"] == name), dict(name=name))
        if hang and row.get("load") and "error" not in row:
            from . import motion
            mech, insts, owners, rep, mname = motion.build(self, model)
            frames, _rows, moved, _ = _strings.follow(self, mech, insts, owners, [(0.0, {}, None)], lambda q: q, model)
            T = {b: v for b, v in frames[0][1].items()}
            if T and any(float(np.linalg.norm(v[1])) > 0.05 for v in T.values()):
                keep_undo = (list(self._undo), dict(self._hist), self.rev)
                try:
                    res = motion.pose(self, mech, insts, owners, mname, T)
                except Exception as e_:
                    # (what hangs lies inside a placed submodel: it is not moved in the drawing)
                    res = dict(applied=False)
                    row["load_not_put_plumb"] = repr(e_)[:160]
                self._undo, self._hist = keep_undo[0], keep_undo[1]      # (one undo step for the string and the move)
                self._mech_cache = self._mech_cache_road = self._mech_cache_slide = self._parts_cache = None
                row = next((r for r in _strings.describe(self, model) if r["name"] == name), row)
                row["load_put_plumb"] = bool(res.get("applied"))
                if res.get("applied"):
                    # how far, and into what: a garage's door went 10 LDU into the groove bricks it ran in, said
                    # by nothing until check() met it after the file was opened again (round 30)
                    row["load_moved_ldu"] = round(max(float(np.linalg.norm(v[1])) for v in T.values()), 1)
                    hit = set()
                    for lid in row.get("load") or []:
                        try:
                            for c_ in self.verdict(str(lid), model).get("collisions", []):
                                hit.add(c_["b"] if c_["a"].split(".")[0] == str(lid) else c_["a"])
                        except Exception:
                            pass
                    if hit:
                        row["warning"] = (f"put plumb under what the string runs over, the load moved "
                                          f"{row['load_moved_ldu']:g} LDU and now runs into {', '.join(sorted(hit)[:6])}: "
                                          f"hang=False leaves it where it was (undo() first)")
                        row = dict(warning=row.pop("warning"), **row)
        row["rev"] = self.rev
        return row

    def add_belt(self, name: str, a: str, b: str, crossed: bool = False, radius_a: float | None = None,
                 radius_b: float | None = None, model: str | None = None) -> dict:
        """Note a rubber belt between two pulleys (no part of the file): their rims run at one speed."""
        mdl = self.model(model)
        self._poses(mdl)
        name = "_".join(str(name).split())
        if not name:
            raise ValueError("a belt needs a name")
        self._placed(str(a), model)
        self._placed(str(b), model)
        if str(a) == str(b):
            raise ValueError("a belt runs round two wheels")
        self._snapshot()
        self._mech_cache = self._mech_cache_road = self._mech_cache_slide = self._parts_cache = None
        mdl.belts[name] = dict(a=str(a), b=str(b), crossed=bool(crossed),
                               ra=float(radius_a) if radius_a else None, rb=float(radius_b) if radius_b else None)
        from . import motion
        try:
            row = next((r for r in motion.belts(self, model) if r["name"] == name), None)
        except Exception as e:
            row = dict(name=name, error=repr(e)[:160])
        if row is None or row.get("error"):
            del mdl.belts[name]
            self._mech_cache = self._mech_cache_road = self._mech_cache_slide = self._parts_cache = None
            raise ValueError((row or {}).get("error") or f"no belt can run between {a} and {b}")
        row["rev"] = self.rev
        return row

    def shift(self, ring: str, toward: str = "", model: str | None = None) -> dict:
        """Note where a driving ring stands: in the gear `toward` (that gear then turns with the ring's shaft),
        or in the middle (toward="" or "middle": it holds no gear). Nothing in the drawing is moved."""
        from . import motion, shifting
        mdl = self.model(model)
        self._poses(mdl)
        ring, toward = str(ring), str(toward or "middle")
        if "." not in ring:
            self.find(ring, model)
        # (a ring inside a placed submodel - "p739.p2232.p2557", as mechanism() names it: noted in this model
        # under that id. Every ring of 42082 lies in a submodel, and none could be set for a drive)
        mech, insts, owners, rep, mname = motion.build(self, model)
        st = next((x for x in getattr(mech, "selectors", []) if owners[x["ring"]] == ring), None)
        if st is None:
            rings = [owners[x["ring"]] for x in getattr(mech, "selectors", [])]
            raise ValueError(f"{ring} is no driving ring" + (f": the model's are {rings}" if rings else
                             " (the model has none: 18947 on its joiner 18948, or the old 6539 on 6538b)"))
        if toward != "middle":
            ok = {owners[j]: x for x in st["sides"].values() for j in x["unit"]}
            if toward not in ok:
                raise ValueError(f"{ring} cannot hold {toward}: beside it on its shaft stand "
                                 f"{sorted(ok) or 'no gears with a clutch'}")
        before = mdl.shifts.get(ring)
        self._snapshot()
        self._mech_cache = self._mech_cache_road = self._mech_cache_slide = self._parts_cache = None
        drawn = st["sides"][st["drawn"]]["unit"] if st["drawn"] else None
        if "." not in ring and ((toward == "middle" and drawn is None) or
                                (drawn is not None and toward in [owners[j] for j in drawn])):
            mdl.shifts.pop(ring, None)              # (as it is drawn: nothing to note - but for a ring in a
            #                                         submodel, whose own note this one overrides)
        else:
            mdl.shifts[ring] = toward
        mech, insts, owners, rep, mname = motion.build(self, model)
        row = next(r for r in shifting.rows(self, mech, insts, owners) if r["ring"] == ring)
        row["was"] = before or "as drawn"
        row["rev"] = self.rev
        return row

    def remove_belt(self, name: str, model: str | None = None) -> dict:
        mdl = self.model(model)
        self._poses(mdl)
        name = "_".join(str(name).split())
        if name not in mdl.belts:
            raise KeyError(f"no belt {name!r}: it has {sorted(mdl.belts) or 'none'}")
        self._snapshot()
        self._mech_cache = self._mech_cache_road = self._mech_cache_slide = self._parts_cache = None
        del mdl.belts[name]
        return dict(removed=name, belts=sorted(mdl.belts))

    def remove_string(self, name: str, model: str | None = None) -> dict:
        mdl = self.model(model)
        self._poses(mdl)
        name = "_".join(str(name).split())
        if name not in mdl.strings:
            raise KeyError(f"no string {name!r}: it has {sorted(mdl.strings) or 'none'}")
        self._snapshot()
        self._mech_cache = self._mech_cache_road = self._mech_cache_slide = self._parts_cache = None
        del mdl.strings[name]
        return dict(removed=name, strings=sorted(mdl.strings))

    def strings(self, model: str | None = None) -> list:
        from . import strings as _strings
        return _strings.describe(self, model)

    def actuator_plan(self, actuator: str = "", closed: float | None = None, stroke: float | None = None,
                      want_deg: float = 45.0, start_deg=(-5.0, 10.0), limit: int = 12,
                      below_step: float | None = None) -> dict:
        """Where an actuator's hinge and its piston's end go, from the pivot, before anything is built."""
        from .actuate import actuator_plan
        return actuator_plan(self, actuator, closed, stroke, want_deg, start_deg, limit, below_step=below_step)

    def let_hang(self, model: str | None = None, apply: bool = True) -> dict:
        """Let everything that hangs come to rest where its weight takes it (motion.let_hang)."""
        from . import motion
        return motion.let_hang(self, model, apply)

    def mesh_teeth(self, model: str | None = None, dry_run: bool = False, keep=()) -> dict:
        """Turn shafts by part of a tooth so that meshing spur gears have their teeth between each other."""
        from . import motion
        return motion.mesh_teeth(self, model, dry_run, keep or ())

    def drive(self, part: str, by: float = 360.0, about: str | None = None, slide: bool = False,
              hold=None, ground: str | None = None, model: str | None = None, step: float | None = None,
              stop_at_contact: bool = True, collisions: bool = True, apply: bool = False,
              picture=None, lat: float = 30.0, lon: float = 45.0, clearance: bool = False,
              samples: int = 24, animation=None, push: bool = False, through_worm: bool = False, watch=None,
              budget: float = 90.0, axis=None, picture_at=None, rolling: bool = False) -> dict:
        """Turn (or slide) the body `part` is on by `by` degrees (LDU) and follow everything that moves with
        it - through gears, linkages, pistons - to where it ends, what it hits and what comes apart.
        rolling: with the wheels that stand on the table tied to it - the model pushed along."""
        from . import motion
        return motion.drive(self, part, by, about=about, slide=slide, hold=hold, ground=ground, model=model,
                            step=step, stop_at_contact=stop_at_contact, collisions=collisions, apply=apply,
                            picture=picture, lat=lat, lon=lon, clearance=clearance, samples=samples,
                            animation=animation, push=push, through_worm=through_worm, watch=watch, budget=budget,
                            axis=axis, picture_at=picture_at, rolling=rolling)

    def same_part(self, x: str, y: str) -> bool:
        """Same part for a parts list: same number, a renumbered one (~Moved to), or a mould/print variant with
        the same box and the same connectors in the same places (48989 / 65489, 32523p01 / 32523)."""
        scope = self.doc().scope
        def base(n):
            n = self._part_name(n) if not n.endswith(".dat") else n
            f = scope.file(n)
            seen = 0
            while f is not None and f.alias_of and scope.file(f.alias_of) is not None and seen < 4:
                n, f, seen = f.alias_of, scope.file(f.alias_of), seen + 1
            return n
        x, y = base(x), base(y)
        if x == y:
            return True
        if y in self._counterparts(x) or x in self._counterparts(y):
            return False                                   # left and right are not the same part
        memo = self.lib.__dict__.setdefault("_same_part", {})
        key = (min(x, y), max(x, y))
        if key not in memo:
            fx, fy = scope.flat(x), scope.flat(y)
            ok = fx is not None and fy is not None and len(fx.tris) > 0 and len(fy.tris) > 0
            if ok:
                bx, by = fx.bbox(), fy.bbox()
                ok = np.abs(bx[0] - by[0]).max() <= 0.5 and np.abs(bx[1] - by[1]).max() <= 0.5
            if ok:
                sig = lambda n: collections.Counter((_what(c), tuple(np.round(c.origin).astype(int)))
                                                    for c in self.an.cdb.of(n, scope))
                ok = bool(self.an.cdb.of(x, scope)) and sig(x) == sig(y)
            memo[key] = bool(ok)
        return memo[key]

    def bom_compare(self, path) -> dict:
        """The model's parts against an official parts list (CSV with part, color, quantity[, spare] columns, as
        Rebrickable's): every line where the counts differ. Spares are left out; variants count as the same."""
        import csv
        if str(path).lower().endswith((".mpd", ".ldr", ".io", ".dat")):
            return self.bom_against_model(path)
        rows = []
        with open(path, newline="", encoding="utf-8", errors="replace") as fh:
            rd = csv.DictReader(fh)
            if "part" not in (rd.fieldnames or []):
                raise KeyError(f"{path}: no column named part (it has {(rd.fieldnames or [])[:8]}). A parts list is a "
                               f"CSV with the columns part, color, quantity[, spare], as Rebrickable's; a model file "
                               f"(.mpd, .ldr, .io) is compared part by part")
            for r in rd:
                if str(r.get("spare", "")).strip().lower() in ("yes", "true", "1"):
                    continue
                try:
                    col = self._color(r.get("color", ""))
                except KeyError:
                    try:
                        from .catalog import rebrickable_colours
                        rc_ = str(r.get("rebrickable_color_id", "")).strip()
                        col = self._color(str(rebrickable_colours().get(rc_, rc_)))
                    except KeyError:
                        col = None
                rows.append((r["part"].strip(), col, int(float(r.get("quantity", 1) or 1)), r.get("color", "")))
        from .ldraw import base_name
        have = {}
        for b in self.bom():
            p = base_name(b["part"] + ".dat")[:-4]           # "42102 - 92402" -> "92402"
            have[(p, b["color"])] = have.get((p, b["color"]), 0) + b["count"]
        cname_of = lambda c: self.lib.colours.name(c).lower().replace("rubber_", "")
        same_colour = lambda c, want: want is None or c == want or cname_of(c) == cname_of(want)
        known = lambda p: self.doc().scope.file(p + ".dat") is not None
        # a parts list names prints its own way ("32523pr0001"; LDraw has 32523p01): a printed line LDraw does
        # not know counts with its plain part, so the model's printed variant is not "one too many" of the plain
        import re as _re
        merged, order = {}, []
        for part, col, q, cname in rows:
            if not known(part):
                m_ = _re.match(r"^(\d+[a-z]?)(?:pr\d+|pb\d+|pat\d+|p[0-9a-z]+)$", part)
                if m_ and known(m_.group(1)):
                    part = m_.group(1)
                else:
                    # rigid 3 mm hose: parts lists say 75cNN, LDraw has one numbered part per length
                    from .flex import RIGID_HOSE
                    m_ = _re.match(r"^75c(\d+)$", part)
                    if m_ and int(m_.group(1)) in RIGID_HOSE:
                        part = RIGID_HOSE[int(m_.group(1))]
            k_ = (part, col, cname)
            if k_ not in merged:
                merged[k_] = 0
                order.append(k_)
            merged[k_] += q
        rows = [(p_, c_, merged[(p_, c_, n_)], n_) for p_, c_, n_ in order]
        used = set()
        out = []
        for part, col, q, cname in rows:
            n = 0
            for (p, c), k in have.items():
                if not same_colour(c, col):
                    continue
                if p == part or (known(p) and known(part) and self.same_part(p + ".dat", part + ".dat")):
                    n += k
                    used.add((p, c))
            if n != q:
                out.append(dict(part=part, colour=cname, official=q, model=n))
        for (p, c), k in have.items():
            if (p, c) not in used:
                out.append(dict(part=p, colour=self.lib.colours.name(c), official=0, model=k))
        return dict(lines=len(rows), differ=len(out), lines_that_differ=out[:60])

    def bom_against_model(self, path) -> dict:
        """This model's parts against another model file's - the one it was made from: what it has more of
        (`added`) and fewer of (`taken_out`), by part and colour. Counts, not places: a part moved is neither."""
        from .ldraw import base_name
        other = Session.open(str(path))

        def lots(s_):
            # (as bom() counts: a bent axle is one 32580, not the thirty segments it is drawn with - the body
            # of a car lost its windscreen posts to "30 x axlehol8" in this comparison)
            d = {}
            for (p, c), n_ in s_._lots(placed_only=True).items():
                k = (base_name(p), c)                        # ("42022 - 44309.dat", a copy kept in the file: 44309)
                d[k] = d.get(k, 0) + n_
            return d
        mine, theirs = lots(self), lots(other)
        num = lambda p: p[:-4] if p.lower().endswith(".dat") else p
        scope = self.doc().scope
        def title(p):
            f = scope.file(p) or other.doc().scope.file(p)
            return " ".join((f.title if f else "").lstrip("~=_ ").split())[:48]
        def rows(a, b):
            out = [dict(part=num(p), colour=self.lib.colours.name(c), count=n - b.get((p, c), 0), what=title(p))
                   for (p, c), n in a.items() if n > b.get((p, c), 0)]
            return sorted(out, key=lambda r: (-r["count"], r["part"], r["colour"]))
        added, gone = rows(mine, theirs), rows(theirs, mine)
        out = dict(compared_with=str(path), parts=sum(mine.values()), parts_there=sum(theirs.values()),
                   n_added=sum(r["count"] for r in added), n_taken_out=sum(r["count"] for r in gone),
                   added=added[:80], taken_out=gone[:80],
                   what="by part and colour, counted in what each model places (a part recoloured is one taken out "
                        "and one added; a part moved is neither)")
        for k_, v_ in (("added", added), ("taken_out", gone)):
            if len(v_) > 80:
                out[f"more_{k_}"] = len(v_) - 80
        left = self.unplaced()
        if left:
            out["placed_nowhere_here"] = dict(submodels=left, what="in this file but placed nowhere: not counted here")
        return out

    def bom(self, model: str | None = None) -> list[dict]:
        """The parts list: [{part, color, colour, count, title}], the most first. model: of that submodel alone
        (and what it places)."""
        cnt = self._lots(model=model)
        out = []
        for (p, c), n in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])):
            f = self.doc().scope.file(p)
            if f is not None and f.alias_of and self.doc().scope.file(f.alias_of) is not None:
                f = self.doc().scope.file(f.alias_of)
            out.append(dict(part=p[:-4] if p.endswith(".dat") else p, color=c, colour=self.lib.colours.name(c),
                            count=n, title=f.title if f else ""))
            if p.startswith("sticker-"):
                # a sticker brickcad drew: no shop has it - printed on sticker paper (sticker_sheet)
                out[-1]["print_yourself"] = True
        return out

    def _lots(self, placed_only: bool = False, model: str | None = None) -> dict:
        """(part, colour) -> how many of it the model has. A generated bent hose or axle is the one part it
        stands for. placed_only: without the submodels that are built but placed nowhere yet. model: the parts of
        that submodel (and of what it places) alone."""
        cnt: dict = {}
        if model:
            mn_ = self._model_name(model)
            if mn_ not in self.models:
                raise KeyError(f"no model {model!r} (models: {', '.join(list(self.models)[:12])})")
            insts = list(self.doc().instances(mn_))
        else:
            insts = list(self.doc().instances())
        # submodels built but not placed yet (a subassembly waiting for its step) count once
        used = {r.name for mdl in self.models.values() for r in mdl.refs}
        generated = lambda name: any("LDCAD GENERATED" in h for h in (self.models[name].header or []))
        for name in ([] if placed_only or model else self.models):
            # (not a generated hose that nothing places: that is no subassembly, it is what was left of one)
            if name != self.main and name not in used and not generated(name):
                insts += list(self.doc().instances(name))
        import re as _re
        stands = {}                    # generated submodel -> the part it stands for (a bent hose or axle)
        def stands_for(mname):
            if mname not in stands:
                lines = list(getattr(self.models.get(self._model_name(mname)), "header", None) or [])
                f_ = self.doc().scope.file(mname)
                lines += [b for _, b in getattr(f_, "snaps", [])] if f_ is not None else []
                m_ = next((_re.search(r"\[part=([^\]]+)\]", b) for b in lines if "GENERATED" in b and "[part=" in b), None)
                stands[mname] = m_.group(1) if m_ else None
            return stands[mname]
        seen = set()
        for i in insts:
            if i.role == "decor":
                continue
            k = (i.part, i.color)
            # a segment of a generated bent part that names the straight part it stands for: that part, once
            own = next(((d, nm) for d, (nm, _) in enumerate(i.path) if d > 0 and stands_for(nm)), None)
            if own is not None:
                place = (i.path[:own[0]], own[1])
                if place in seen:
                    continue
                seen.add(place)
                k = (stands_for(own[1]) + ".dat", i.color)
            cnt[k] = cnt.get(k, 0) + 1
        return cnt


def _cloud_match(a, b, tol=0.6):
    from scipy.spatial import cKDTree
    d1, _ = cKDTree(b).query(a)
    d2, _ = cKDTree(a).query(b)
    return d1.max() <= tol and d2.max() <= tol


def _joint_dicts(st):
    """Seat joints as dicts naming the parts (placer seats carry tuples with instance indices)."""
    owners = getattr(st, "owners", None)
    if owners is not None and st.joints and isinstance(st.joints[0], tuple):
        st.joints = [dict(conn=j[4], to=owners[j[1]], to_conn=j[5], kind=j[2], engage=j[3], item=j[0])
                     for j in st.joints]
    return st


def _read_io(path) -> str:
    """The LDraw model inside a BrickLink Studio .io file (a zip). Encrypted .io files are not read."""
    import zipfile
    with zipfile.ZipFile(path) as z:
        names = {n.lower(): n for n in z.namelist()}
        member = names.get("model.ldr") or names.get("model2.ldr")
        if member is None:
            raise ValueError(f"{path}: no model.ldr inside")
        info = z.getinfo(member)
        if info.flag_bits & 0x1:
            raise ValueError(f"{path}: this .io file is encrypted; export it from Studio as LDraw (.ldr/.mpd)")
        return z.read(member).decode("utf-8", errors="replace").lstrip("\ufeff")


def _rot_about(axis, th):
    k = np.asarray(axis, float) / max(np.linalg.norm(axis), 1e-12)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def _ball_align(st, pairs):
    """The seat turned about its ball so that each [local, world] pair holds (within 12 degrees): one pose for
    two pairs; for one pair the twelve rolls about that world direction (the collision check picks)."""
    c = np.asarray(st.ball, float)
    R0 = st.m[:3, :3]
    unit = lambda v: np.asarray(v, float) / max(np.linalg.norm(v), 1e-12)
    l1, w1 = unit(pairs[0][0]), unit(pairs[0][1])
    v = R0 @ l1
    ax = np.cross(v, w1)
    if np.linalg.norm(ax) > 1e-6:
        R = _rot_about(ax, np.arctan2(np.linalg.norm(ax), float(v @ w1)))
    elif float(v @ w1) < 0:
        perp = np.cross(v, [1.0, 0, 0]) if abs(v[0]) < 0.9 else np.cross(v, [0, 1.0, 0])
        R = _rot_about(perp, np.pi)
    else:
        R = np.eye(3)
    if len(pairs) > 1:
        l2, w2 = unit(pairs[1][0]), unit(pairs[1][1])
        v2 = R @ R0 @ l2
        vp, wp = v2 - w1 * (v2 @ w1), w2 - w1 * (w2 @ w1)
        if np.linalg.norm(vp) > 1e-6 and np.linalg.norm(wp) > 1e-6:
            R = _rot_about(w1, np.arctan2(float(np.cross(vp, wp) @ w1), float(vp @ wp))) @ R
    out = []
    for roll in ([0.0] if len(pairs) > 1 else [np.radians(a_) for a_ in range(0, 360, 30)]):
        Rr = _rot_about(w1, roll) @ R if roll else R
        Mb = st.m.copy()
        Mb[:3, :3] = Rr @ R0
        Mb[:3, 3] = Rr @ (st.m[:3, 3] - c) + c
        if any(float((Mb[:3, :3] @ unit(l_)) @ unit(w_)) < np.cos(np.radians(12)) for l_, w_ in pairs):
            continue
        q = Seat(Mb, list(st.joints), st.engage, [], st.via)
        q.regions = list(getattr(st, "regions", []))
        for k_ in ("axis", "point", "free_spin", "free_slide", "ball", "offset0"):
            if hasattr(st, k_):
                setattr(q, k_, getattr(st, k_))
        out.append(q)
    return out


def _aligned(seats, align, pts=None):
    """Seats whose pose turns local direction align[0] onto world direction align[1] (within 12 degrees);
    for seats that spin freely, the matching spin is used; a symmetric part's turned twin counts too.
    Several pairs ([[l1, w1], [l2, w2]]: e.g. up stays up and the length runs along x) apply one after another."""
    a0 = np.asarray(align[0], float)
    pairs_ = [align] if a0.ndim == 1 else list(align)
    # a part held by one ball turns any way about it: build the asked orientation there (the first pair by the
    # shortest turn, a second one by turning about the first's world direction), rather than hope a listed
    # pose has it
    balls = [st for st in seats if getattr(st, "ball", None) is not None]
    if balls:
        made = [q for st in balls for q in _ball_align(st, pairs_)]
        rest = [st for st in seats if getattr(st, "ball", None) is None]
        return made + (_aligned(rest, align, pts) if rest else [])
    if a0.ndim == 2:                              # a list of [local, world] pairs
        for pair_ in align:
            seats = _aligned(seats, pair_, pts)
        return seats
    from .place import pose_distance
    loc = np.asarray(align[0], float); loc /= np.linalg.norm(loc)
    want = np.asarray(align[1], float); want /= np.linalg.norm(want)
    flips = [np.diag([1.0, -1, -1, 1]), np.diag([-1.0, 1, -1, 1]), np.diag([-1.0, -1, 1, 1])]
    # whether a half turn leaves the part's points where they were does not depend on where the part stands
    # (a pose turns both alike): asked once per turn, not of every seat and member (4,714 seats of a bogie
    # under a train base: 2 s). Near the cut, asked of the pose itself as before
    twin_ = [pose_distance(pts, F, np.eye(4)) if pts is not None else np.inf for F in flips]
    out = []
    for st in seats:
        cands = [st] + [m_ for _, _, m_ in st.members]
        if pts is not None:
            # same shape after a half turn: the twin is the same seat - of the seat and of each of its members
            # (a three-axle hub on an axle: the quarter-turned member's twin is the one with its hole facing +x;
            # only the seat's own twins were tried and align= found nothing: stage K, segment 4)
            for q0 in list(cands):
                for F, d_ in zip(flips, twin_):
                    if (d_ < 0.3 if abs(d_ - 0.3) > 1e-6 else pose_distance(pts, q0.m @ F, q0.m) < 0.3):
                        tw = Seat(q0.m @ F, list(q0.joints), q0.engage, [], q0.via)
                        tw.regions = list(getattr(q0, "regions", []))
                        cands.append(tw)
        # (a pair along the axis a seat spins about holds at every turn of it: align= leaves that seat its free
        # turn - a train's bogie plate under the base, "top up", pinned in the base's round hole: frozen at the
        # turn it was listed at, where it hits the base's underside, it was dropped and no seat was left; round 37)
        spin_free_ = getattr(st, "align_spin_free", True)
        if getattr(st, "free_spin", False) and st.axis is not None:
            k = st.axis
            v = st.m[:3, :3] @ loc
            vp, wp = v - k * (v @ k), want - k * (want @ k)
            if np.linalg.norm(vp) > 1e-6 and np.linalg.norm(wp) > 1e-6:
                ang = np.degrees(np.arctan2(np.cross(vp, wp) @ k, vp @ wp))
                cands.append(st.moved(0.0, ang))
            spin_free_ = spin_free_ and np.linalg.norm(vp) <= 1e-3 and np.linalg.norm(wp) <= 1e-3
        else:
            spin_free_ = False
        # the best turned of them - and of those equally well turned the one that stands where the seat does (a
        # member further along the shaft is the same orientation somewhere else: taken for the seat, with the
        # seat's own offset written on it, it put the free stretches of the slide 40 LDU out, and a crank asked
        # for at the end of its shaft was sent to the other end "the asked place is not free")
        top_ = max(float((q.m[:3, :3] @ loc) @ want) for q in cands)
        best = min((q for q in cands if float((q.m[:3, :3] @ loc) @ want) >= top_ - 1e-6),
                   key=lambda q: float(np.linalg.norm(q.m[:3, 3] - st.m[:3, 3])))
        if float((best.m[:3, :3] @ loc) @ want) >= np.cos(np.radians(12)):
            best.align_spin_free = bool(spin_free_)
            if best is not st:
                for k_ in ("axis", "point", "free_spin", "free_slide", "ball", "offset0"):
                    if hasattr(st, k_):
                        setattr(best, k_, getattr(st, k_))
                if getattr(st, "axis", None) is not None and hasattr(st, "offset0"):
                    # (where it stands along the seat's slide: the seat's own offset and what it is further on)
                    k_ax = np.asarray(st.axis, float)
                    best.offset0 = float(st.offset0) + float((best.m[:3, 3] - st.m[:3, 3]) @ k_ax)
                best.members = st.members
            out.append(best)
    return out


def _cloud_into(a, b, tol) -> bool:
    """Is every point of a within tol of a point of b?"""
    from scipy.spatial import cKDTree
    return bool(len(a)) and bool(len(b)) and float(cKDTree(b).query(a)[0].max()) <= tol


def _cloud_near(a, b):
    """Mean distance from points a to the nearest of the (dense) points b."""
    from scipy.spatial import cKDTree
    return float(cKDTree(b).query(a)[0].mean())


def _cloud_mean(a, b):
    from scipy.spatial import cKDTree
    return float((cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean()) / 2)


def _rot_axis(a, th):
    a = np.asarray(a, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _ids_by_line(text: str) -> dict:
    out = {}
    cur = None
    pending = None
    for i, line in enumerate(text.splitlines()):
        s = line.strip()
        if s.startswith("0 FILE "):
            cur = norm_name(s[7:])
            pending = None
        elif s.startswith(ID_TAG):
            pending = s[len(ID_TAG):].split()[0]
        elif s.startswith("1 ") and pending and cur:
            out[(cur, i + 1)] = pending          # Ref.line is the 1-based line in the file
            pending = None
    return out


def _what(c) -> str:
    if c.kind == "cyl":
        shapes = {s for s, _, _ in c.secs}
        r = max(r for _, r, _ in c.secs)
        if c.group:
            return f"{'peg' if c.male else 'socket'} ({c.group})"
        if shapes == {"S"}:
            return "square peg" if c.male else "square socket"
        if c.male:
            if "A" in shapes:
                # a shaft with a round pin length too (axle pin, pin with axle end): name both ends
                pin = any(s in ("R", "L", "_L") and 5.5 <= r <= 6.5 for s, r, _ in c.secs)
                return "pin + axle" if pin else "axle"
            if not c.slide and r <= 6.5 and c.total <= 6:
                return "stud"
            return "bar" if r <= 4.5 else "pin"
        if "A" in shapes:
            return "axle hole"
        if not c.slide:
            # a round hole a pin's length deep is a pin hole whatever the data says about sliding (the blind
            # holes in a panel's edges, 64782: a pin goes in and joins; "stud hole" sent a designer elsewhere)
            # (told from a brick's deep stud socket by the counterbore for a pin's collar at its mouth)
            if r <= 8.5 and c.total > 12 and any(s == "R" and 5.5 <= rr <= 6.5 and ln >= 10 for s, rr, ln in c.secs) \
                    and any(s == "R" and 7.5 <= rr <= 8.5 and ln <= 3 for s, rr, ln in c.secs):
                return "pin hole"
            # ... and so is a thin wall's through-hole, a pin's bore with a counterbore at each mouth (the ears of
            # an actuator's bracket, a belt wheel's six holes: pins and axles go through; as "stud holes" they
            # were passed over where a shaft's line was looked for)
            cb = [s == "R" and 7.5 <= rr <= 8.5 and ln <= 3 for s, rr, ln in c.secs]
            if r <= 8.5 and len(cb) >= 3 and cb[0] and cb[-1] and any(s == "R" and 5.5 <= rr <= 6.5 for s, rr, _ in c.secs):
                return "pin hole"
            # ... and so is a pin's bore through the part with a counterbore at one mouth only (a train base's six
            # round holes, where a bogie plate's pin goes up; a turntable top's, a plate gear's middle): as "stud
            # holes" among a base's 132 they were not found, and the 6 x 24 base was given up as having none for
            # a bogie (trains, round 37)
            cb1 = [s == "R" and 7.5 <= rr <= 8.5 and ln <= 4 for s, rr, ln in c.secs]
            if r <= 8.5 and not c.capA and not c.capB and c.total >= 10 and len(cb1) >= 2 and (cb1[0] or cb1[-1]) \
                    and all(s == "R" for s, _, _ in c.secs) and any(5.5 <= rr <= 6.5 and ln >= 6 for _, rr, ln in c.secs):
                return "pin hole"
            if r <= 4.5:
                return "bar hole"                    # (the hollow of an open stud, the end of a stem: a bar's width,
                #                                       no stud goes in - "stud hole" sent a designer to plain studs)
            # what goes in passes the mouth first: a hole closed at one end is as wide as its open end (a car wheel's
            # hub, a bar's width for 10 LDU and wider at the bottom for the pin's lock ridge, read by its widest
            # section was a "stud hole" - a designer took 4624 and 6014 for wheels that do not go on wheel pins)
            if c.capA != c.capB and (c.secs[-1] if c.capA else c.secs[0])[1] <= 4.5:
                return "bar hole"
            return "stud hole" if r <= 8 else "socket"
        return "bar hole" if r <= 4.5 else "pin hole"
    if c.kind == "gen" and c.bounding[:1] != ("sph",):
        # a shape that goes into its seat one way: a window's glass in its frame, a drawer, a plug
        return ("insert" if c.male else "insert seat") + (f" ({c.group})" if c.group else "")
    return {"clp": "clip", "fgr": "hinge", "gen": "ball" if c.male else "ball socket"}.get(c.kind, c.kind)


# ---------------------------------------------------------------- pictures

def _renderer(session):
    from .render import Renderer
    r = getattr(session, "_rend", None)
    if r is None:
        r = Renderer(session.lib)
        session._rend = r
    return r


def not_placed_in(session: Session, mname, names) -> list:
    """Those of `names` that are submodels of the file placed nowhere in mname, at any depth (hide= leaves
    nothing of them out - render_model says so)."""
    placed, todo = set(), [mname]
    while todo:
        m_ = todo.pop()
        for r in session.models[m_].refs:
            if r.name in session.models and r.name not in placed:
                placed.add(r.name)
                todo.append(r.name)
    out = []
    for h in names or []:
        mn_ = session._model_name(str(h))
        if mn_ in session.models and mn_ != mname and mn_ not in placed:
            out.append(str(h))
    return out


def _left_after_hiding(session: Session, mname, owners, hide, refs=None) -> list:
    """The indices of `owners` (a model's parts, by their dotted ids) left when `hide` is left out: ids, or names
    of submodels (every placement of one, at any depth, and all in it). KeyError for what is not there."""
    if refs is None:
        refs = {r.id: r for r in session.models[mname].refs}
        refs.update({o: refs[o.split(".")[0]] for o in owners if "." in o and o.split(".")[0] in refs})
    hs = [hide] if isinstance(hide, str) else list(hide)
    sub = {}                                         # submodel name -> the ids that place it, at any depth
    for o in owners:
        parts_ = o.split(".")
        m_ = mname
        for d_ in range(len(parts_) - 1):
            r_ = next((r for r in session.models[m_].refs if r.id == parts_[d_]), None)
            if r_ is None or r_.name not in session.models:
                break
            sub.setdefault(r_.name, set()).add(".".join(parts_[:d_ + 1]))
            m_ = r_.name
    gone, missing = set(), []
    for h in hs:
        h = str(h)
        mn_ = session._model_name(h) if not h.startswith("p") or h not in refs else None
        if mn_ and mn_ in sub:
            gone |= sub[mn_]
        elif any(o == h or o.startswith(h + ".") or o.split(".")[-1] == h for o in owners):
            gone.add(h)
        elif mn_ and mn_ in session.models and mn_ != mname:
            # a submodel of the file not placed here (yet): nothing of it to leave out - a builder's script drew
            # each stage with hide=["B_roof.ldr"] and was refused until the roof stood (round 33)
            continue
        else:
            missing.append(h)
    if missing:
        raise KeyError(f"no parts or placed submodels {missing} in {mname} (hide)")
    return [k for k, o in enumerate(owners)
            if not any(o == g or o.startswith(g + ".") or o.split(".")[-1] == g for g in gone)]


def render(session: Session, path, model=None, highlight=None, lat=30.0, lon=45.0, zoom=1.0,
           size=(800, 600), step=None, perspective=False, others="dim", frame=None, only=None,
           ambient=0.42, glass=False, hide=None):
    """Picture of a model. highlight: part ids drawn solid while the rest is faded.
    step: only parts up to that step (instruction view; the parts added at that step highlighted).
    only: draw just these ids (e.g. a callout's parts so far).
    hide: ids, or names of submodels, left out (every placement of a submodel named, and all in it)."""
    from .render import View
    mname = session._model_name(model) if model else session.main
    insts, owners = session._instances_of(mname)
    refs = {r.id: r for r in session.models[mname].refs}
    refs.update({o: refs[o.split(".")[0]] for o in owners if "." in o})
    if hide:
        keep = _left_after_hiding(session, mname, owners, hide, refs)
        insts = [insts[k] for k in keep]
        owners = [owners[k] for k in keep]
    hl = None
    if step is not None:
        keep = [k for k, o in enumerate(owners) if refs[o].step <= step]
        hl_ids = {o for o in owners if refs[o].step == step}
        insts = [insts[k] for k in keep]
        owners = [owners[k] for k in keep]
        hl = {k for k, o in enumerate(owners) if o in hl_ids}
    all_insts, all_owners = list(insts), list(owners)      # the frame is taken from these, before `only`
    if only:
        ids_ = {only} if isinstance(only, str) else set(only)
        keep = [k for k, o in enumerate(owners) if o in ids_ or o.split(".")[0] in ids_]
        if hl is not None:
            hl = {keep.index(k) for k in hl if k in keep}
        insts = [insts[k] for k in keep]
        owners = [owners[k] for k in keep]
    if highlight:
        ids = {highlight} if isinstance(highlight, str) else set(highlight)
        hl = {k for k, o in enumerate(owners) if o in ids or o.split(".")[0] in ids}
        # inner ids of a placed submodel ("p36" inside p45) count too
        hl = hl | {k for k, o in enumerate(owners) if o.split(".")[-1] in ids}
        missing = sorted(i for i in ids if not any(o == i or o.split(".")[0] == i or o.split(".")[-1] == i
                                                    for o in owners))
        if missing:
            raise KeyError(f"no parts {missing} in {mname} (highlight)")
    if not frame and highlight and zoom and float(zoom) > 1.05:
        # (zooming in with parts picked out means: on them - zoomed on the whole model's middle the picked
        # parts were cut off)
        frame, zoom = highlight, 1.0
    box = None
    if frame:
        fr = {frame} if isinstance(frame, str) else set(frame)
        pts = []
        for ins, o in zip(all_insts, all_owners):
            if o in fr or o.split(".")[0] in fr:
                f = session.doc().scope.flat(ins.part)
                if f is not None and len(f.tris):
                    lo, hi = f.bbox()
                    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                    pts.append(c @ ins.m[:3, :3].T + ins.m[:3, 3])
        box = np.vstack(pts) if pts else None
    # the model's strings (add_string): drawn as they run now, in every picture of the whole model
    try:
        if step is None and not only and getattr(session.models[mname], "strings", None):
            from . import motion, strings as _strings
            mech_, insts_m, owners_m, _, _ = motion.build(session, model)
            insts = list(insts) + _strings.segments(session, mech_, insts_m, owners_m, None, model)
        if step is None and not only and getattr(session.models[mname], "belts", None):
            from . import motion
            mech_, insts_m, owners_m, _, _ = motion.build(session, model)
            insts = list(insts) + motion.belt_rods(session, mech_, insts_m, None)
    except Exception:
        pass
    _renderer(session).render(insts, session.doc().scope, path, size=size,
                              view=View(lat, lon, zoom, perspective), highlight=hl, others=others, bbox=box,
                              ambient=ambient, glass=glass)
    return str(path)


def in_front_of(session: Session, frame, model=None, lat=30.0, lon=45.0, hide=None, most: int = 8) -> list:
    """What stands between the camera and the framed parts of a picture (render_model(frame=)): each part or
    submodel placed in the model drawn (by its id there) whose box comes into the framed parts' outline in the
    picture nearer the camera than they are - not wholly under them (the ground they stand on), not one of them,
    not hidden - with the share of their outline its box covers, the most first. (A close-up of one building of a
    town square showed its neighbours in front of it, and its designer had to find what to hide; round 32.)"""
    mname = session._model_name(model) if model else session.main
    insts, owners, lo, hi = session._boxes(mname)
    if not len(insts):
        return []
    fr = {frame} if isinstance(frame, str) else set(frame)
    is_f = np.array([o in fr or o.split(".")[0] in fr for o in owners])
    ok = np.isfinite(lo).all(1) & np.isfinite(hi).all(1)
    if not (is_f & ok).any():
        return []
    gone = np.zeros(len(owners), bool)
    if hide:
        gone[:] = True
        gone[_left_after_hiding(session, mname, list(owners), hide)] = False
    la, lo_ = math.radians(float(lat)), math.radians(float(lon))
    d = np.array([math.cos(la) * math.sin(lo_), -math.sin(la), -math.cos(la) * math.cos(lo_)])   # toward the camera
    u = np.cross([0.0, -1.0, 0.0], d) if abs(d[1]) < 0.99 else np.array([1.0, 0.0, 0.0])
    u /= float(np.linalg.norm(u))
    v = np.cross(d, u)
    corners = np.stack([np.where(np.array([(c >> i) & 1 for i in range(3)], bool), hi, lo) for c in range(8)], 1)
    U, Vv, T = corners @ u, corners @ v, corners @ d                     # (n, 8) each
    top = np.array([o.split(".")[0] for o in owners])
    fk = is_f & ok
    f_u0, f_u1 = float(U[fk].min()), float(U[fk].max())
    f_v0, f_v1 = float(Vv[fk].min()), float(Vv[fk].max())
    f_near = float(T[fk].max())
    f_bottom = float(hi[fk][:, 1].max())                                   # (y is down)
    area = max((f_u1 - f_u0) * (f_v1 - f_v0), 1e-6)
    rows = []
    for g in dict.fromkeys(top[ok & ~is_f & ~gone]):
        k_ = ok & ~is_f & ~gone & (top == g)
        g_lo, g_hi = lo[k_].min(0), hi[k_].max(0)
        if g_lo[1] >= f_bottom - 8.5:
            continue            # (under them, a plate high at most: the baseplate, the paving they stand on)
        g_near = float(T[k_].max())
        if g_near <= f_near + 1.0:
            continue                                                        # (no nearer the camera than they)
        ou = min(f_u1, float(U[k_].max())) - max(f_u0, float(U[k_].min()))
        ov = min(f_v1, float(Vv[k_].max())) - max(f_v0, float(Vv[k_].min()))
        if ou <= 0 or ov <= 0:
            continue
        share = ou * ov / area
        if share < 0.03:
            continue
        r_ = next((r for r in session.models[mname].refs if r.id == g), None)
        rows.append(dict(id=str(g), what=(r_.name if r_ is not None else "").removesuffix(".dat"),
                         covers=round(min(share, 1.0), 2), nearer_ldu=round(g_near - f_near, 1)))
    rows.sort(key=lambda r: -r["covers"])
    return rows[:most]


def preview_seats(session: Session, part, seats, path, color=None, model=None, cols=3, size=(360, 270),
                  lat=30.0, lon=45.0, zoom=1.0):
    """Contact sheet: each candidate seat drawn on the (faded) model, numbered like the seats list."""
    from PIL import Image, ImageDraw
    from .render import View
    mname = session._model_name(model) if model else session.main
    insts, _ = session._instances_of(mname)
    item = session._item(session._part_name(part), session._color(color if color is not None else 4))
    n = len(seats)
    rows = max(1, (n + cols - 1) // cols)
    sheet = Image.new("RGB", (cols * size[0], rows * size[1]), "white")
    r = _renderer(session)
    scope = session.doc().scope
    placed_all = []
    for st in seats:
        placed = []
        for ins in item:
            c = copy.copy(ins)
            c.m = st.m @ ins.m
            placed.append(c)
        placed_all.append(placed)
    box = []
    for ins in insts + [c for p in placed_all for c in p]:
        f = scope.flat(ins.part)
        if f is not None and len(f.tris):
            lo, hi = f.bbox()
            cc = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            box.append(cc @ ins.m[:3, :3].T + ins.m[:3, 3])
    box = np.vstack(box) if box else None
    for k, placed in enumerate(placed_all):
        allinst = insts + placed
        hl = set(range(len(insts), len(allinst)))
        img = r.render(allinst, scope, None, size=size, view=View(lat, lon, zoom), highlight=hl, bbox=box)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, 34, 22], fill=(30, 30, 30))
        d.text((6, 5), str(k), fill=(255, 255, 255))
        sheet.paste(img, ((k % cols) * size[0], (k // cols) * size[1]))
    sheet.save(path)
    return str(path)


def animate_turn(session: Session, rid, about, angle, path, frames=24, model=None, size=(480, 360),
                 lat=30.0, lon=45.0, toward=None) -> dict:
    """GIF of a part (and its side) turning about its joint with `about` through `angle` degrees; stops at
    the first collision. The model is left as it was."""
    from .render import View
    imgs, done, blocked = [], 0.0, False
    step = angle / max(frames, 1)
    saved = (copy.deepcopy(session.models), session._n, list(session._undo), list(session._redo))
    mname = session._model_name(model) if model else session.main
    box = None
    for k in range(frames + 1):
        if k:
            r = session.turn(rid, about, step, model, toward=toward)
            done += step
            if r["verdict"]["collisions"]:
                blocked = True
        insts, owners = session._instances_of(mname)
        if box is None:
            pts = []
            for ins in insts:
                f = session.doc().scope.flat(ins.part)
                if f is not None and len(f.tris):
                    lo, hi = f.bbox()
                    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                    pts.append(c @ ins.m[:3, :3].T + ins.m[:3, 3])
            ctr = np.vstack(pts).mean(0)
            rad = max(np.linalg.norm(np.vstack(pts) - ctr, axis=1)) * 1.1
            box = np.array([ctr + [sx * rad, sy * rad, sz * rad] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        img = _renderer(session).render(insts, session.doc().scope, None, size=size, view=View(lat, lon), bbox=box)
        imgs.append(img)
        if blocked:
            break
    # put the model back exactly as it was (history included)
    session.models, session._n, session._undo, session._redo = saved
    session._doc_cache = None
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=80, loop=0)
    return dict(gif=str(path), frames=len(imgs), turned=round(done, 1), blocked_by_collision=blocked)


def instructions(session: Session, out_dir, size=(1000, 750), lat=30.0, lon=45.0, pdf=True,
                 max_parts_per_step: int = 0, views=None, check_only: bool = False, models=None,
                 cover: bool = True, print_pdf: bool = True, cover_kwargs: dict | None = None) -> dict:
    """Step-by-step building instructions: one picture per step (new parts in full colour, earlier ones
    washed out, a parts callout with counts), submodels before the models that use them; HTML and PDF.
    A step whose new parts all go on underneath what is there is drawn from below. views: {page number (from 1)
    or "model.ldr:step" (the model's own step number): [lat, lon]} - a camera of your own for those pages. check_only: nothing is drawn or
    written - the pages are gone through as for the booklet, each camera chosen and its new parts looked for,
    and what would be said of them is returned (new parts hidden, cameras moved): in seconds, where the booklet
    takes minutes; with it `hidden_by_step` ({"model:step": every id hidden}). models: only the pages of these
    models are gone through (with check_only; the step planner looks at the model it plans)."""
    from PIL import Image, ImageDraw
    from .render import View
    import re as _re
    out = Path(out_dir) if out_dir else None
    if not check_only:
        out.mkdir(parents=True, exist_ok=True)
        for old in out.iterdir():
            # the pages of an earlier, longer run are not left lying among this one's
            if _re.fullmatch(r"\d{3}\.png", old.name):
                old.unlink()
    # (a model's name as the file has it, any case: "stallE.ldr:28" was passed over without a word - only
    # "stalle.ldr:28" took, which the reply's "stalle:28" hinted at; round 32's rail depot)
    views = {str(k).strip().lower(): v for k, v in (views or {}).items()}
    views_used: set = set()
    turned = []
    turned_round, hidden_pages = [], {}
    hidden_given = []                   # pages with a camera of their own (views=) that does not show the new parts
    given_turned = []                   # ... and those drawn from another side, which shows more of them
    xrayed = []                         # pages drawn see-through: their new parts show from no side
    where_ = {}                         # page -> "model:step", for the pages said to hide new parts
    r = None if check_only else _renderer(session)
    scope = session.doc().scope
    # submodels first, in the order they are needed
    order, seen = [], set()

    def visit(m):
        if m in seen:
            return
        seen.add(m)
        for ref in session.models[m].refs:
            if ref.name in session.models:
                visit(ref.name)
        order.append(m)
    visit(session.main)
    thumbs = {}
    # the stickers, numbered as the sheet to print numbers them (sticker_sheet): a step that puts one on shows it
    # straight on with its number, as LEGO's booklets do
    from . import stickers as _stk
    try:
        sticker_no = {(kd["part"] + ".dat", kd["color"]): kd["number"] for kd in _stk.numbered(session)}
    except Exception:
        sticker_no = {}

    def sticker_of(part, color):
        return sticker_no.get((part, session.lib.colours.name(color)))

    def thumb(part, color):
        k = (part, color)
        if k not in thumbs:
            if sticker_of(part, color) is not None:
                fl_ = scope.flat(part)
                w_, h_ = _stk.size_of(fl_, scope.file(part)) if fl_ is not None and len(fl_.tris) else (20.0, 20.0)
                sc_ = min(100.0 / max(w_, 1.0), 76.0 / max(h_, 1.0))
                pw, ph = max(4, int(w_ * sc_)), max(4, int(h_ * sc_))
                im_ = Image.new("RGB", (110, 90), (250, 250, 248))
                pic_ = _stk.picture_of(session, part, color, pw, ph)
                im_.paste(pic_, ((110 - pw) // 2, (86 - ph) // 2))
                ImageDraw.Draw(im_).rectangle([(110 - pw) // 2 - 1, (86 - ph) // 2 - 1, (110 - pw) // 2 + pw,
                                               (86 - ph) // 2 + ph], outline=(140, 140, 140))
                thumbs[k] = im_
            else:
                item = session._item(part, color)
                thumbs[k] = r.render(item, scope, None, size=(110, 90), view=View(30, 45))
        return thumbs[k]

    pages = []
    # how many of each submodel the whole model takes (a figure's arm built twice: "x2" on its pages)
    times = collections.Counter()

    def count(mm, k):
        for ref in session.models[mm].refs:
            if ref.name in session.models:
                times[ref.name] += k
                count(ref.name, k)
    count(session.main, 1)
    hidden_all = {}                     # "model:step" -> every id hidden (the pages list eight at most)
    hidden_by = {}                      # page -> the parts in front of its hidden ones
    boxed = {}                          # page -> the stickers drawn by themselves at its foot

    def boxed_apart(page_no, hid, new_k=()):
        """The hidden parts of a page but for the stickers drawn by themselves in a box at its foot (three at
        most): those are shown, and said apart - with nothing in front of them (on the far side of their part)
        a modular's sticker was a "hidden part" with `in_front` {} (round 30). Drawn, the box says it; checked
        only, it is said here. And but for the parts of a submodel the page places whole that shows on it: the
        submodel goes in as one, its insides on its own pages - a seaside town's pages that set three of its
        buildings down were "hidden" for some of their 2,600 to 3,400 parts (round 34)."""
        stk_ = [k_ for k_ in hid if getattr(insts[k_], "role", "") == "sticker"][:3]
        if stk_ and check_only:
            boxed.setdefault(page_no, []).extend(owners[k_] for k_ in stk_)
        hid_ = set(hid)
        shows_ = {owners[k_].split(".")[0] for k_ in new_k if k_ not in hid_ and "." in owners[k_]}
        return [k_ for k_ in hid if k_ not in stk_ and not ("." in owners[k_] and owners[k_].split(".")[0] in shows_)]
    from . import modelmemo
    memo_ = None                        # (checked only: one model's pages as they were found, by what the model is)

    def memo_done():
        """What the last model's pages added to the report, its pages numbered from its first: kept."""
        if memo_ is None:
            return
        k_, off_, n0 = memo_
        loc = lambda p_: p_ - off_
        put_ = dict(pages=copy.deepcopy(pages[n0["pages"]:]),
                    turned=[loc(x) for x in turned[n0["turned"]:]],
                    turned_round=[loc(x) for x in turned_round[n0["turned_round"]:]],
                    given_turned=[dict(x, page=loc(x["page"])) for x in given_turned[n0["given_turned"]:]],
                    hidden_given=[loc(x) for x in hidden_given[n0["hidden_given"]:]],
                    hidden_pages={loc(p_): v for p_, v in hidden_pages.items() if p_ > off_},
                    where_={loc(p_): v for p_, v in where_.items() if p_ > off_},
                    hidden_by={loc(p_): v for p_, v in hidden_by.items() if p_ > off_},
                    boxed={loc(p_): v for p_, v in boxed.items() if p_ > off_},
                    hidden_all={k2: v for k2, v in hidden_all.items() if k2 not in n0["hidden_all"]})
        modelmemo.put(k_, dict(answer=put_))
    for m in order:
        memo_done()
        memo_ = None
        mdl = session.models[m]
        if not mdl.refs or (check_only and models is not None and m not in models):
            continue
        # book steps: the model's steps, split into chunks when asked
        book = {}
        raw_of = {}                     # the booklet's step -> the model's (list_parts' and set_step's number)
        n = 0
        for st_ in sorted({x.step for x in mdl.refs}):
            group = [x for x in mdl.refs if x.step == st_]
            size_ = max_parts_per_step or len(group)
            for k in range(0, len(group), size_):
                n += 1
                raw_of[n] = st_
                for x in group[k:k + size_]:
                    book[x.id] = n
        if check_only and modelmemo.on():
            # each step one page: the cameras given for its pages, by number or by the model's step
            off = len(pages)
            givens = [views.get(str(off + st_)) or views.get(f"{m}:{raw_of[st_]}".lower()) or
                      views.get(f"{Path(m).stem}:{raw_of[st_]}".lower()) for st_ in range(1, n + 1)]
            try:
                mk = modelmemo.key(session, m, "booklet_pages", (size, lat, lon, max_parts_per_step, times.get(m, 1),
                                                                 givens))
            except Exception:
                mk = None
            got = modelmemo.get(mk) if mk else None
            if got is not None:
                g = got["answer"]
                glob = lambda p_: p_ + off
                pages.extend(copy.deepcopy(g["pages"]))
                turned.extend(glob(x) for x in g["turned"])
                turned_round.extend(glob(x) for x in g["turned_round"])
                given_turned.extend(dict(x, page=glob(x["page"])) for x in g["given_turned"])
                hidden_given.extend(glob(x) for x in g["hidden_given"])
                for src_, dst_ in ((g["hidden_pages"], hidden_pages), (g["where_"], where_), (g["hidden_by"], hidden_by),
                                   (g["boxed"], boxed)):
                    for p_, v in src_.items():
                        dst_[glob(p_)] = copy.deepcopy(v)
                hidden_all.update(copy.deepcopy(g["hidden_all"]))
                continue
            memo_ = (mk, off, dict(pages=len(pages), turned=len(turned), turned_round=len(turned_round),
                                   given_turned=len(given_turned), hidden_given=len(hidden_given),
                                   hidden_all=set(hidden_all))) if mk else None
        insts, owners = session._instances_of(m)
        step_of = [book[o.split(".")[0]] for o in owners]
        box, cor = [], {}
        for k_, ins in enumerate(insts):
            f = scope.flat(ins.part)
            if f is not None and len(f.tris):
                lo, hi = f.bbox()
                c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                cor[k_] = c @ ins.m[:3, :3].T + ins.m[:3, 3]
                box.append(cor[k_])
        box = np.vstack(box) if box else None
        yext = {}
        pre_hid: dict = {}          # (_hidden_from's boxes and collision objects, kept across this model's pages)

        def y_of(k_):
            """How high a part reaches, from its points (its lowest and highest y), worked out once (each page
            stacked the points of every part built so far: half the time the pages took when nothing is drawn)."""
            if k_ not in yext:
                f_ = scope.flat(insts[k_].part)
                if f_ is None or not len(f_.tris):
                    yext[k_] = None
                else:
                    y_ = f_.tris.reshape(-1, 3) @ insts[k_].m[1, :3] + insts[k_].m[1, 3]
                    yext[k_] = (float(y_.min()), float(y_.max()))
            return yext[k_]

        def frame_of(keep_, new_=None):
            """What a page looks at: the model as far as it is built - but never less than not quite half the
            finished model each way, so that the picture grows with the build without jumping about. (Framed on
            the finished model every time, the first steps of a tall one were a small thing at the foot of an
            empty page.) In a big scene - built more than 32 studs across - a page whose new parts take up less
            than a quarter of that looks at them, with eight studs or more round them each way: framed on the
            whole base, a castle's gears and pins were specks on every page (round 31)."""
            pts = [cor[k_] for k_ in keep_ if k_ in cor]
            if box is None or not pts:
                return box
            P = np.vstack(pts)
            lo_, hi_ = P.min(0), P.max(0)
            wlo, whi = box.min(0), box.max(0)
            grow = np.maximum(0.0, 0.45 * (whi - wlo) - (hi_ - lo_)) / 2
            lo_, hi_ = np.maximum(wlo, lo_ - grow), np.minimum(whi, hi_ + grow)
            npts = [cor[k_] for k_ in (new_ or []) if k_ in cor]
            if npts:
                N = np.vstack(npts)
                nlo, nhi = N.min(0), N.max(0)
                wide, nwide = float(max(hi_[0] - lo_[0], hi_[2] - lo_[2])), float(max(nhi[0] - nlo[0], nhi[2] - nlo[2]))
                if wide > 640.0 and nwide < 0.25 * wide:
                    half = np.maximum(1.5 * (nhi - nlo), 160.0)
                    mid = (nlo + nhi) / 2
                    lo_, hi_ = np.maximum(lo_, mid - half), np.minimum(hi_, mid + half)
            return np.array([[x, y, z] for x in (lo_[0], hi_[0]) for y in (lo_[1], hi_[1]) for z in (lo_[2], hi_[2])])
        for st in sorted(set(book.values())):
            keep = [k for k, s_ in enumerate(step_of) if s_ <= st]
            sub = [insts[k] for k in keep]
            hl = {i for i, k in enumerate(keep) if step_of[k] == st}
            # the camera: as asked for this page; from below when all that is new goes on underneath what is
            # there (legs under a hull, wheels under a chassis); else the booklet's own
            page_no = len(pages) + 1
            # ("model:step" by the model's own step, as list_parts and set_step number it: the booklet's
            # numbers close up empty steps - a tram stop's designer was told of hidden parts at "tramstop:46"
            # that list_parts showed at step 47)
            given = None
            for k_v in (str(page_no), f"{m}:{raw_of[st]}".lower(), f"{Path(m).stem}:{raw_of[st]}".lower()):
                if views.get(k_v) is not None:
                    given = views[k_v]
                    views_used.add(k_v)
                    break
            in_front = collections.Counter()
            page_hid = []                   # what the step adds that the camera drawn does not show
            cam = given
            below = False
            if cam is None:
                new_k = [k for k in keep if step_of[k] == st]
                old_k = [k for k in keep if step_of[k] < st]
                try:
                    en = [e for e in map(y_of, new_k) if e] if old_k else []
                    eo = [e for e in map(y_of, old_k) if e] if en else []
                    if en and eo:
                        # (+y is down) the new parts start no higher than the old ones' underside, give or take a stud's height
                        po_max = max(e[1] for e in eo)
                        below = min(e[0] for e in en) >= po_max - 4.5 and max(e[1] for e in en) > po_max + 2.0
                except Exception:
                    below = False
                cam = [-abs(lat), lon] if below else [lat, lon]
                # can what the step adds be seen from there? A reel put in behind a wall of the gearbox was
                # drawn hidden, and nothing said so: the camera goes round to where the most of it shows
                try:
                    by0 = collections.Counter()
                    hid = _hidden_from(session, scope, insts, owners, cor, keep, new_k, cam, by=by0, pre=pre_hid)
                    if hid:
                        best_cam, best_hid, best_by = cam, hid, by0
                        # (... and from well under it: plates pressed up into a car's wheel arches show from no
                        # side at 30 degrees below the level - the sills are in the way - but do from 55)
                        for alt in ([cam[0], cam[1] + 180.0], [cam[0], cam[1] + 90.0], [cam[0], cam[1] - 90.0],
                                    [-cam[0], cam[1]], [-cam[0], cam[1] + 180.0], [80.0, cam[1]],
                                    [-55.0, cam[1]], [-55.0, cam[1] + 180.0], [-55.0, cam[1] + 90.0],
                                    [-55.0, cam[1] - 90.0], [-80.0, cam[1]],
                                    # (... and from straight above, last: furniture on a floor between its
                                    # walls shows from nowhere else - at 80 degrees a wall of five bricks
                                    # still hides the stud next to it)
                                    [88.0, cam[1]],
                                    # (... and straight at each face, low: a knob in a recess of a museum's
                                    # pediment showed from nowhere at 45 degrees round, and did from in front)
                                    *_STRAIGHT_ON):
                            by2 = collections.Counter()
                            h2 = _hidden_from(session, scope, insts, owners, cor, keep, new_k, alt, by=by2, pre=pre_hid,
                                              limit=len(best_hid), first=best_hid)
                            if h2 is None:
                                continue            # (it hides as many as the best one at least: not taken)
                            if len(h2) < len(best_hid):
                                best_cam, best_hid, best_by = alt, h2, by2
                            if not h2:
                                break
                        if best_cam is not cam:
                            cam = best_cam
                            turned_round.append(page_no)
                            below = float(cam[0]) < 0
                        if best_hid:
                            rest_ = boxed_apart(page_no, best_hid, new_k)
                            rs_ = set(rest_)
                            page_hid = [k_ for k_ in best_hid if k_ in rs_ or getattr(insts[k_], "role", "") == "sticker"]
                            if rest_:
                                hidden_pages[page_no] = sorted({owners[k_].split(".")[0] for k_ in rest_})[:8]
                                best_hid_all = rest_
                                in_front = best_by
                except Exception:
                    pass
            else:
                # a camera given for this page (views=): is what the step adds seen from it? It was not looked
                # at - so a view that showed no more than the booklet's own took the page off the list of
                # hidden parts, and counted as the cure. Where it hides some, the sides the booklet tries by
                # itself are tried too, and the one that hides fewest is drawn (three designers in one round
                # gave cameras to show a hidden part, and the camera hid others the booklet's own sides showed)
                try:
                    new_k = [k for k in keep if step_of[k] == st]
                    by0 = collections.Counter()
                    hid = _hidden_from(session, scope, insts, owners, cor, keep, new_k, cam, by=by0, pre=pre_hid)
                    if hid:
                        best_cam, best_hid, best_by = cam, hid, by0
                        for alt in ([lat, lon], [lat, lon + 180.0], [lat, lon + 90.0], [lat, lon - 90.0],
                                    [-lat, lon], [-lat, lon + 180.0], [80.0, lon], [-55.0, lon],
                                    [-55.0, lon + 180.0], [88.0, lon], *_STRAIGHT_ON):
                            by2 = collections.Counter()
                            h2 = _hidden_from(session, scope, insts, owners, cor, keep, new_k, alt, by=by2, pre=pre_hid,
                                              limit=len(best_hid), first=best_hid)
                            if h2 is None:
                                continue
                            if len(h2) < len(best_hid):
                                best_cam, best_hid, best_by = alt, h2, by2
                            if not h2:
                                break
                        if best_cam is not cam:
                            # (with what each camera hid: "not used" alone sent a tram stop's and a tea house's
                            # designers on with the part still hidden, and no word of why their camera lost)
                            given_turned.append(dict(page=page_no, yours=[round(float(v), 1) for v in cam],
                                                     yours_hid=len(hid), drawn_from=[round(float(v), 1) for v in best_cam],
                                                     it_hides=len(best_hid)))
                            cam = best_cam
                            below = float(cam[0]) < 0
                        if best_hid:
                            rest_ = boxed_apart(page_no, best_hid, new_k)
                            rs_ = set(rest_)
                            page_hid = [k_ for k_ in best_hid if k_ in rs_ or getattr(insts[k_], "role", "") == "sticker"]
                            if rest_:
                                hidden_pages[page_no] = sorted({owners[k_].split(".")[0] for k_ in rest_})[:8]
                                best_hid_all = rest_
                                in_front = best_by
                                if best_cam is given:
                                    hidden_given.append(page_no)
                except Exception:
                    pass
            new = {}
            for x in mdl.refs:
                if book[x.id] == st:
                    if x.name in session.models and not session.models[x.name].refs:
                        continue                # generated (flexible) submodels have nothing to show
                    new[(x.name, x.color)] = new.get((x.name, x.color), 0) + 1
            if page_no in hidden_pages:
                where_[page_no] = f"{Path(m).stem}:{raw_of[st]}"
                key_ = f"{m}:{raw_of[st]}"
                hidden_all[key_] = sorted(set(hidden_all.get(key_, [])) |
                                          {owners[k_].split(".")[0] for k_ in best_hid_all})
                # what stands in front of them, by how many of their lines it stops: the part to put them in
                # before (a tram stop's designer tried seven cameras on figures put in after two roofs: the
                # report never said what hid them)
                step_raw = {x.id: x.step for x in mdl.refs}
                name_of = {x.id: x.name for x in mdl.refs}
                hidden_by[page_no] = [dict(id=i_, part=Path(name_of.get(i_, "?")).stem, step=step_raw.get(i_),
                                           lines_stopped=n_) for i_, n_ in in_front.most_common(5)]
            if check_only:
                if below:
                    turned.append(page_no)
                pages.append(dict(file=None, model=m, step=st, parts=sum(new.values()), times=times.get(m, 1),
                                  new=[(n_, Path(part_).stem, color_) for (part_, color_), n_ in new.items()]))
                continue
            # the parts of this step in a box across the top, the model drawn in the room below it (the box
            # lay over the picture: on a tall model it hid what the step was about)
            x0, y0 = 10, 10
            cells = list(new.items())[:12]
            band = (((len(cells) + 5) // 6) * 110 + 24) if cells else 0
            # (a page whose new parts no side shows - boxed in by what was built before: ribs inside a dinosaur, a
            # guard behind a column - is drawn as an x-ray: what was there before as a ghost that hides nothing,
            # the new parts whole over it; round 32's museum had three pages nobody could build from)
            xray_ = page_no in hidden_pages
            pic = r.render(sub, scope, None, size=(size[0], size[1] - band), view=View(float(cam[0]), float(cam[1])),
                           highlight=hl, bbox=frame_of(keep, [k for k in keep if step_of[k] == st]),
                           others="fade" if xray_ else "dim")
            if xray_:
                xrayed.append(page_no)
            img = Image.new("RGB", size, (255, 255, 255))
            img.paste(pic.convert("RGB"), (0, band))
            d = ImageDraw.Draw(img)
            if below:
                d.text((size[0] - 160, size[1] - 48), "seen from below", fill=(150, 60, 20))
                turned.append(page_no)
            if xray_:
                d.text((size[0] - 160, size[1] - (84 if below else 48)), "seen through", fill=(150, 60, 20))
            if times.get(m, 1) > 1:
                d.text((size[0] - 160, size[1] - 66), f"build {times[m]} of these", fill=(150, 60, 20))
            if cells:
                w = min(len(cells), 6) * 115 + 10
                h = ((len(cells) + 5) // 6) * 110 + 10
                d.rectangle([x0, y0, x0 + w, y0 + h], fill=(250, 250, 248), outline=(180, 180, 180))
                for i, ((part, color), n) in enumerate(cells):
                    tx, ty = x0 + 8 + (i % 6) * 115, y0 + 6 + (i // 6) * 110
                    img.paste(thumb(part, color), (tx, ty))
                    label = Path(part).stem
                    if " - " in label:
                        label = label.split(" - ")[-1]
                    if sticker_of(part, color) is not None:
                        label = f"sticker {sticker_of(part, color)}"
                    d.text((tx + 4, ty + 90), f"{n}x {label[:16]}", fill=(20, 20, 20))
            # a sticker no camera of the page shows (on the side of its part away from it, or inside): drawn by
            # itself in a box at the foot of the page, on its part and seen straight on, with its number - as
            # LEGO's booklets show where a sticker goes
            stk_hid = [k_ for k_ in page_hid if getattr(insts[k_], "role", "") == "sticker"][:3]
            if stk_hid:
                try:
                    stuck_ = session.stuck(m)
                    bw, bh = 250, 190
                    # (in the bottom corner where the picture has least drawn: the box is not to hide the model)
                    a_ = np.asarray(img.convert("L"), float)
                    span_ = len(stk_hid) * (bw + 14)
                    ink_l = float((a_[size[1] - bh - 44:size[1] - 20, 8:8 + span_] < 235).mean())
                    ink_r = float((a_[size[1] - bh - 44:size[1] - 20, size[0] - 8 - span_:size[0] - 8] < 235).mean())
                    from_right = ink_r < ink_l
                    for i_, k_ in enumerate(stk_hid):
                        car = stuck_.get(owners[k_])
                        ks_ = [j_ for j_, o_ in enumerate(owners) if car and (o_ == car or o_.startswith(car + "."))]
                        R_ = np.asarray(insts[k_].m[:3, :3], float)
                        nv = -R_[:, 1] / max(float(np.linalg.norm(R_[:, 1])), 1e-9)
                        dv = nv + (np.array([0.0, -0.35, 0.0]) if abs(nv[1]) < 0.8 else np.array([0.0, 0.0, -0.35]))
                        dv /= np.linalg.norm(dv)
                        la_ = math.degrees(math.asin(max(-1.0, min(1.0, -dv[1]))))
                        lo_v = math.degrees(math.atan2(dv[0], -dv[2]))
                        inset = r.render([insts[j_] for j_ in ks_] + [insts[k_]], scope, None, size=(bw, bh),
                                         view=View(la_, lo_v))
                        bx0 = (size[0] - 10 - bw - i_ * (bw + 14)) if from_right else 10 + i_ * (bw + 14)
                        by0 = size[1] - bh - 40
                        d.rectangle([bx0 - 2, by0 - 2, bx0 + bw + 2, by0 + bh + 18], fill=(250, 250, 248),
                                    outline=(150, 150, 150))
                        img.paste(inset.convert("RGB"), (bx0, by0))
                        no_ = sticker_of(insts[k_].part, insts[k_].color)
                        d.text((bx0 + 4, by0 + bh + 2), (f"sticker {no_}" if no_ is not None else "sticker") +
                               (f" on {car}" if car else ""), fill=(20, 20, 20))
                        boxed.setdefault(page_no, []).append(owners[k_])
                except Exception:
                    pass
            d.text((size[0] - 160, size[1] - 30), f"{Path(m).stem[:18]}  step {st}", fill=(40, 40, 40))
            name = f"{len(pages) + 1:03d}.png"
            img.save(out / name, compress_level=1)    # (the same pixels; zlib at its default level took a sixth of a booklet's time)
            pages.append(dict(file=name, model=m, step=st, parts=sum(new.values()), times=times.get(m, 1),
                              new=[(n_, Path(part_).stem, color_) for (part_, color_), n_ in new.items()]))
    memo_done()
    memo_ = None
    try:
        vnm_ = _views_not_matched(session, order, views, len(pages)) if views else []
    except Exception:
        vnm_ = []
    if check_only:
        res = dict(steps=len(pages), checked_only="nothing was drawn or written: the pages as the booklet would "
                                                  "make them, each camera chosen and its new parts looked for")
        _said_of_pages(res, turned, turned_round, given_turned, hidden_pages, hidden_given, where_, hidden_by)
        if res.get("new_parts_hidden"):
            # (the booklet draws these pages as an x-ray, and the dry run said only "give the page a camera of its
            # own": a city centre's merger gave cameras for them, and only the booklet itself said they would be
            # drawn see-through anyway - round 33)
            res["new_parts_hidden"]["would_be_drawn_see_through"] = sorted(hidden_pages)
            res["new_parts_hidden"]["what"] += (". `would_be_drawn_see_through`: the booklet draws these pages as "
                                                "an x-ray - what was built before as a ghost, the new parts whole - "
                                                "so they can be built from as they are; a step that shows them is "
                                                "still the better page")
        if vnm_:
            res["views_not_matched"] = dict(keys=vnm_[:20], what=_VIEWS_KEYS)
        res["hidden_by_step"] = hidden_all
        if boxed:
            res["stickers_shown_in_a_box"] = dict(
                pages=boxed, what="on these pages no camera shows the sticker the step puts on (on the side of its "
                                  "part away from the camera, or inside): it would be drawn by itself at the foot "
                                  "of the page, on its part and seen straight on, with its number")
        return res
    # the poses the model was given names for: a page each, after the last step
    pose_pages = []
    main_mdl = session.models[session.main]
    for pname, pose_ in list(session._poses(main_mdl).items()):
        keep_models = session.models
        try:
            # (on a copy: a pose may have an actuator as one part where the model has its pieces, or the other
            # way round - the parts themselves change, not only where they stand)
            session.models = copy.deepcopy(keep_models)
            session._apply_pose(session.models[session.main], pose_,
                                only=session._posed_ids(session._poses(main_mdl)))
            insts_p, _ = session._instances_of(session.main)
            try:
                # (with its strings and belts as they run in this pose)
                m_main = session.models[session.main]
                if getattr(m_main, "strings", None) or getattr(m_main, "belts", None):
                    from . import motion as _motion, strings as _strings
                    session._mech_cache = session._mech_cache_road = session._mech_cache_slide = session._parts_cache = None
                    mech_p, insts_mp, owners_mp, _, _ = _motion.build(session, None)
                    insts_p = list(insts_p) + _strings.segments(session, mech_p, insts_mp, owners_mp, None, None) + \
                        _motion.belt_rods(session, mech_p, insts_mp, None)
            except Exception:
                pass
            pic = r.render(insts_p, session.doc().scope, None, size=(size[0], size[1] - 40), view=View(lat, lon))
            img = Image.new("RGB", size, (255, 255, 255))
            img.paste(pic.convert("RGB"), (0, 40))
            ImageDraw.Draw(img).text((20, 14), f"pose: {pname.replace('_', ' ')}", fill=(20, 20, 20))
            name = f"{len(pages) + len(pose_pages) + 1:03d}.png"
            img.save(out / name, compress_level=1)
            pose_pages.append(dict(file=name, pose=pname))
        finally:
            session.models = keep_models
            session._doc_cache = None
    # the strings: no step puts them in (they are no parts of the file) - a page after the last step says where
    # each runs and how long it has to be
    string_pages = []
    try:
        from . import motion as _motion, strings as _strings
        session._mech_cache = session._mech_cache_road = session._mech_cache_slide = session._parts_cache = None
        rows_s = [x for x in session.strings() if "error" not in x]
        rows_b = [x for x in _motion.belts(session) if "error" not in x]
        if rows_s or rows_b:
            mech_, insts_m, owners_m, _, _ = _motion.build(session, None)
            insts_s, _ = session._instances_of(session.main)
            segs = _strings.segments(session, mech_, insts_m, owners_m, None, None, colour=4, radius=2.0) + \
                _motion.belt_rods(session, mech_, insts_m, None, colour=4, radius=2.0)
            n_l = len(rows_s) + len(rows_b)
            pic = r.render(list(insts_s) + segs, session.doc().scope, None, size=(size[0], size[1] - 40 - 22 * n_l),
                           view=View(lat, lon))
            img = Image.new("RGB", size, (255, 255, 255))
            img.paste(pic.convert("RGB"), (0, 40 + 22 * n_l))
            d_ = ImageDraw.Draw(img)
            d_.text((20, 14), "strings and belts (drawn red): they are no parts of the steps - put them on last",
                    fill=(20, 20, 20))
            lines_s = []
            for k_, x in enumerate(rows_b):
                line = (f"belt {x['name']}: a rubber band round the {session.find(x['round'][0]).name[:-4]} ({x['round'][0]}) "
                        f"and the {session.find(x['round'][1]).name[:-4]} ({x['round'][1]}), {x['belt_length_cm']} cm round "
                        f"when on: take one {x['band_relaxed_cm'][0]}-{x['band_relaxed_cm'][1]} cm round when slack")
                d_.text((20, 36 + 22 * (len(rows_s) + k_)), line[:150], fill=(160, 20, 20))
                lines_s.append(line)
            for k_, x in enumerate(rows_s):
                ldu_ = x.get("length_ldu") or (x["from_drum_to_the_last_guide_ldu"] + x["hangs_free_ldu"] * x.get("falls", 1)
                                               + 3 * x.get("per_turn_of_the_drum_ldu", 0.0))
                what_ = lambda pid: (session.find(pid).name[:-4] if pid else "")
                line = (f"{x['name']}: about {round(ldu_ * 0.04 + 1.0):d} cm - from the {what_(x['wound_on'])} ({x['wound_on']})" +
                        "".join(f" over the {what_(g_)} ({g_})" for g_ in x.get("runs_over", [])) +
                        f" to the {what_(x.get('carries') or x.get('holds'))} ({x.get('carries') or x.get('holds')})")
                d_.text((20, 36 + 22 * k_), line[:150], fill=(160, 20, 20))
                lines_s.append(line)
            name = f"{len(pages) + len(pose_pages) + 1:03d}.png"
            img.save(out / name, compress_level=1)
            string_pages.append(dict(file=name, lines=lines_s))
    except Exception:
        string_pages = []
    # the stickers: a page with each, numbered as the steps show them; the sheet to print at their true size
    sticker_pages, sheet_ = [], None
    try:
        kinds_ = _stk.numbered(session)
        if kinds_:
            sheet_ = _stk.sheet(session, out / "stickers")
            img = Image.new("RGB", size, (255, 255, 255))
            d_ = ImageDraw.Draw(img)
            fnt_ = _stk.font_for("stickers 0123456789 x", "sans", True, 18)[0]
            d_.text((20, 14), "stickers - print stickers.pdf at 100% on sticker paper: each at its true size",
                    fill=(20, 20, 20), font=fnt_)
            cols_ = 4 if len(kinds_) > 6 else 3
            cw, ch = (size[0] - 40) // cols_, 0
            rows_ = (len(kinds_) + cols_ - 1) // cols_
            ch = min(220, (size[1] - 60) // max(rows_, 1))
            for k_, kd in enumerate(kinds_[:cols_ * max(1, (size[1] - 60) // max(ch, 1))]):
                cx_, cy_ = 20 + (k_ % cols_) * cw, 50 + (k_ // cols_) * ch
                w_, h_ = kd["size"]
                sc_ = min((cw - 30) / max(w_, 1.0), (ch - 40) / max(h_, 1.0))
                pw, ph = max(4, int(w_ * sc_)), max(4, int(h_ * sc_))
                try:
                    code_ = _stk.colour_code(session.lib, kd["color"])     # (a direct colour too: "#RRGGBB")
                except (KeyError, ValueError):
                    code_ = 15
                img.paste(_stk.picture_of(session, kd["part"] + ".dat", code_, pw, ph), (cx_ + 4, cy_ + 26))
                d_.rectangle([cx_ + 3, cy_ + 25, cx_ + 4 + pw, cy_ + 26 + ph], outline=(140, 140, 140))
                d_.text((cx_ + 4, cy_ + 2), f"{kd['number']}" + (f"  x{kd['count']}" if kd["count"] > 1 else ""),
                        fill=(20, 20, 20), font=fnt_)
            name = f"{len(pages) + len(pose_pages) + len(string_pages) + 1:03d}.png"
            img.save(out / name, compress_level=1)
            sticker_pages.append(dict(file=name, kinds=kinds_))
    except Exception:
        sticker_pages = []
    # the cover: A4 portrait at 300 DPI, from the model's design properties (title, logo, age, set number)
    cover_info, cover_file, cover_scene = None, None, None
    if cover:
        from .cover import make_cover as _make_cover
        cover_file = out / "cover.png"
        cover_info = _make_cover(session, cover_file, return_scene=print_pdf, **(cover_kwargs or {}))
        cover_scene = cover_info.pop("_scene", None) if isinstance(cover_info, dict) else None
    html = ["<!doctype html><meta charset=utf-8><title>Instructions</title>",
            "<style>body{font:14px system-ui;margin:20px;background:#fff}img{max-width:100%;border:1px solid #ddd;margin:8px 0}</style>",
            f"<h1>{cover_info['title'] if cover_info else Path(session.main).stem}</h1><p>{len(pages)} steps</p>",
            *(["<p><img src='cover.png' alt='cover'></p>"] if cover_info else [])]
    # what each step takes, in words under its heading (the picture's parts box, to be read by a program too)
    names_ = {}
    try:
        for row_ in session.bom():
            names_[(Path(str(row_["part"])).stem, row_["color"])] = (row_.get("title", ""), row_.get("colour", ""))
    except Exception:
        pass
    # (a part asked for under an old number stands in the file under its number of today: the list says both,
    # so that "4265c" is found again where the page says 32123a)
    was_ = {}
    for old_n, new_n in getattr(session, "renumbered", {}).items():
        was_.setdefault(str(new_n).removesuffix(".dat"), []).append(str(old_n).removesuffix(".dat"))
    aka_ = lambda part_: (f" (asked for as {', '.join(sorted(was_[part_]))})" if was_.get(part_) else "")
    for p_ in pages:
        html.append(f"<h3>{Path(p_['model']).stem} — step {p_['step']}" +
                    (f" (build {p_['times']} of these)" if p_.get("times", 1) > 1 else "") + "</h3>")
        if p_.get("new"):
            html.append("<p class='parts'>" + "; ".join(
                f"{n_}× {part_}{aka_(part_)}" + (f" {' '.join(names_[(part_, color_)][0].split())}" if names_.get((part_, color_), ("",))[0] else "") +
                (f" ({names_[(part_, color_)][1]})" if names_.get((part_, color_), ("", ""))[1] else "")
                for n_, part_, color_ in p_["new"]) + "</p>")
        html.append(f"<img src='{p_['file']}'>")
    for p_ in pose_pages:
        html.append(f"<h3>pose: {p_['pose'].replace('_', ' ')}</h3><img src='{p_['file']}'>")
    for p_ in string_pages:
        html.append("<h3>strings and belts</h3><ul>" + "".join(f"<li>{ln}</li>" for ln in p_["lines"]) + f"</ul><img src='{p_['file']}'>")
    for p_ in sticker_pages:
        html.append("<h3>stickers</h3><p>Print <a href='stickers.pdf'>stickers.pdf</a> at 100% (no scaling) on "
                    "sticker paper; the bar on it is 50 mm.</p><ul>" +
                    "".join(f"<li>{kd['number']}: {kd['count']}× {kd['size_mm'][0]} × {kd['size_mm'][1]} mm" +
                            (f" “{' '.join(str(kd['text']).split())}”" if kd.get("text") else f" ({kd['part']})") +
                            (f" on {', '.join(kd['on'])}" if kd.get("on") else "") + "</li>" for kd in p_["kinds"]) +
                    f"</ul><img src='{p_['file']}'>")
    (out / "index.html").write_text("\n".join(html))
    res = dict(steps=len(pages), html=str(out / "index.html"))
    if cover_info:
        res["cover"] = str(cover_file)
        if cover_info.get("pdf"):
            res["cover_pdf"] = cover_info["pdf"]
    if sheet_ and sticker_pages:
        res["stickers"] = dict(n=len(sticker_pages[0]["kinds"]), copies=sheet_.get("copies"), sheet=sheet_.get("pdf"),
                               what="a page after the steps shows them numbered as the steps do; the sheet prints "
                                    "them at their true size")
    # (which parts each page adds: a list a program can read, beside the HTML)
    try:
        import json
        (out / "steps.json").write_text(json.dumps(
            [dict(page=k_ + 1, model=Path(p_["model"]).stem, step=p_["step"],
                  parts=[dict(count=n_, part=part_, colour=names_.get((part_, color_), ("", str(color_)))[1] or str(color_),
                              **({"asked_for_as": sorted(was_[part_])} if was_.get(part_) else {}))
                         for n_, part_, color_ in p_.get("new", [])]) for k_, p_ in enumerate(pages)], indent=1))
        res["steps_json"] = str(out / "steps.json")
    except Exception:
        pass
    if pose_pages:
        res["pose_pages"] = [p_["pose"] for p_ in pose_pages]
    if string_pages:
        res["strings_page"] = string_pages[0]["lines"]
    many = {Path(k).stem: v for k, v in times.items() if v > 1 and any(p_["model"] == k for p_ in pages)}
    if many:
        res["built_more_than_once"] = many           # submodels the model takes several of: their pages say so
    _said_of_pages(res, turned, turned_round, given_turned, hidden_pages, hidden_given, where_, hidden_by)
    if vnm_:
        res["views_not_matched"] = dict(keys=vnm_[:20], what=_VIEWS_KEYS)
    if xrayed and res.get("new_parts_hidden"):
        res["new_parts_hidden"]["drawn_see_through"] = xrayed
        res["new_parts_hidden"]["what"] += (". `drawn_see_through`: these pages are drawn as an x-ray - what was "
                                            "built before as a ghost, the new parts whole - so they can be built "
                                            "from; a step that shows them is still the better page")
    if boxed:
        res["stickers_shown_in_a_box"] = dict(
            pages=boxed, what="on these pages no camera shows the sticker the step puts on (on the side of its part "
                              "away from the camera, or inside): it is drawn by itself at the foot of the page, on its "
                              "part and seen straight on, with its number")
    if pdf and pages:
        ims = [Image.open(out / p_["file"]).convert("RGB") for p_ in pages + pose_pages + string_pages + sticker_pages]
        if cover_file is not None and Path(cover_file).is_file():
            # (the PDF's pages are laid at 150 DPI: the cover's A4 page is resized to that resolution so its
            # MediaBox stays A4; the standalone cover.png remains 300 DPI)
            cov = Image.open(cover_file).convert("RGB")
            tw, th = round(210 / 25.4 * 150), round(297 / 25.4 * 150)
            ims.insert(0, cov.resize((tw, th), Image.LANCZOS))
        ims[0].save(out / "instructions.pdf", save_all=True, append_images=ims[1:], resolution=150)
        res["pdf"] = str(out / "instructions.pdf")
        if print_pdf:
            try:
                from .layout2d import Scene as _Scene, mm_to_px as _mm_px, write_pdf as _write_pdf
                pg_w, pg_h = _mm_px(297.0, 150), _mm_px(210.0, 150)
                scenes_ = []
                if cover_scene is not None:
                    scenes_.append(cover_scene)
                all_pages = pages + pose_pages + string_pages + sticker_pages
                for i_, p_ in enumerate(all_pages):
                    sc_ = _Scene(pg_w, pg_h, dpi=150, base=None)
                    sc_.rect(0, 0, pg_w, pg_h, fill=(255, 255, 255))
                    im_ = Image.open(out / p_["file"]).convert("RGB")
                    max_w, max_h = pg_w - 80, pg_h - 140
                    scale_ = min(max_w / max(im_.width, 1), max_h / max(im_.height, 1))
                    iw, ih = max(1, int(im_.width * scale_)), max(1, int(im_.height * scale_))
                    sc_.image(im_, (pg_w - iw) // 2, 64, iw, ih)
                    if "step" in p_:
                        lab_ = f"{Path(p_['model']).stem}  step {p_['step']}"
                    elif "pose" in p_:
                        lab_ = f"pose: {str(p_['pose']).replace('_', ' ')}"
                    elif "lines" in p_:
                        lab_ = "strings and belts"
                    else:
                        lab_ = "stickers"
                    sc_.text([lab_], (40, 14, pg_w - 80, 32), kind="sans", bold=True, align="left",
                             colour=(40, 40, 40), size=18)
                    sc_.text([f"{i_ + 2} / {len(all_pages) + 1}"], (40, pg_h - 42, pg_w - 80, 28),
                             kind="sans", bold=False, align="right", colour=(90, 90, 90), size=14)
                    scenes_.append(sc_)
                if scenes_:
                    pp_ = out / "instructions_print.pdf"
                    _write_pdf(scenes_, pp_, cmyk=True)
                    res["pdf_print"] = str(pp_)
            except Exception as e:
                raise ValueError(f"could not write the print-ready instruction PDF: {e}") from e
    return res


def turn_of(m) -> dict:
    """How a part lies, for a row of list_parts: {} as it is drawn in its file; {"turn": degrees} turned about the
    upright (seen from above, counter-clockwise from +x toward -z... as LDraw's y is down: the way a turntable
    turns a part); with "upside_down": true when its top looks down; {"rot": 9 numbers} when it lies at any other
    angle (on its side, tilted). (A rail depot's designer read which stall a turntable's deck faced off a plate's
    box - the rows had no turn; round 32.)"""
    R = np.asarray(m, float)[:3, :3]
    n_ = np.linalg.norm(R, axis=0)
    if (n_ < 1e-9).any():
        return {}
    R = R / n_
    up = R[:, 1]                                      # the part's own y (down in its file) in the model
    if abs(abs(float(up[1])) - 1.0) > 1e-3:
        return dict(rot=[round(float(v), 4) + 0.0 for v in R.ravel()])
    out = {}
    if float(up[1]) < 0:
        out["upside_down"] = True
    a = (math.degrees(math.atan2(-float(R[2, 0]), float(R[0, 0]))) + 360.0) % 360.0
    a = round(a, 1) % 360.0
    if a > 0.05 and abs(a - 360.0) > 0.05:
        out["turn"] = a
    return out


def _views_not_matched(session, order, views: dict, n_pages: int) -> list:
    """The keys of views= that name no page of the booklet: not a page number from 1 to n_pages, nor 'model:step'
    of a model it draws (its file name, with or without .ldr, any case) and a step of it."""
    ok = {str(k) for k in range(1, n_pages + 1)}
    for m in order:
        mdl = session.models.get(m)
        if mdl is None or not mdl.refs:
            continue
        for st in {x.step for x in mdl.refs}:
            ok.add(f"{m}:{st}".lower())
            ok.add(f"{Path(m).stem}:{st}".lower())
    return [k for k in views if k not in ok]


_VIEWS_KEYS = ("these keys of views= name no page, and no camera was given by them: a page number (from 1), or "
               "'model:step' - the model's file name, with or without .ldr, in any case, and its step as list_parts "
               "numbers it (stallE.ldr:28 or stalle:28)")


# straight at each face of the model, a little above it: tried last for a page whose new parts no side at 45
# degrees round shows
_STRAIGHT_ON = ([10.0, 0.0], [10.0, 90.0], [10.0, 180.0], [10.0, 270.0])


def _said_of_pages(res, turned, turned_round, given_turned, hidden_pages, hidden_given, where_,
                   hidden_by=None) -> None:
    """What the booklet says of its pages (also when it only checks them): those seen from below, those whose
    camera went round to show the new parts, cameras given that were not used, and new parts hidden."""
    if turned:
        res["seen_from_below"] = turned              # pages whose new parts go on underneath
    if turned_round:
        res["camera_moved_to_show_the_new_parts"] = turned_round
    if given_turned:
        res["view_given_not_used"] = dict(
            pages=[g["page"] if isinstance(g, dict) else g for g in given_turned],
            cameras=[g for g in given_turned if isinstance(g, dict)][:20],
            what="the camera given (views=) hid new parts that another side shows: the page is drawn from that side "
                 "(`cameras`: yours and how many new parts it hid, the one drawn and how many it hides). A part "
                 "that every side hides goes in behind or inside what is built: no camera shows it - set_step it "
                 "into a step before what hides it")
    if hidden_pages:
        res["new_parts_hidden"] = dict(pages=hidden_pages, steps={k: where_[k] for k in hidden_pages if k in where_},
                                       what="from no side tried can these be seen on the page that adds them (they go "
                                            "in behind or inside what is there; `steps`: the model and step of each "
                                            "page, the step as list_parts and set_step number it; `in_front`: the "
                                            "parts in front of them, with their steps, by how many of the hidden "
                                            "parts' lines of sight each stops): put them in a step before those "
                                            "(set_step - plan_steps does it by itself), or give the page a camera "
                                            "of its own (views=)")
        if hidden_by:
            res["new_parts_hidden"]["in_front"] = {k: v for k, v in hidden_by.items() if k in hidden_pages and v}
        if hidden_given:
            res["new_parts_hidden"]["with_the_view_given"] = sorted(hidden_given)
            res["new_parts_hidden"]["what"] += (". `with_the_view_given`: pages whose camera you gave (views=) and "
                                                "from which these still cannot be seen")


def _is_rod(session, rid) -> bool:
    """An axle, an axle pin, a bar: a part long and thin (the one that turns when a cross and its hole disagree)."""
    try:
        r = session.find(rid.split(".")[0])
        fl = session.doc().scope.flat(r.name) if session.doc().scope.file(r.name) is not None else session.lib.flat(r.name)
        lo, hi = fl.bbox()
        ext = np.sort(np.asarray(hi, float) - np.asarray(lo, float))
        return bool(ext[1] <= 13.0 and ext[2] >= 2.5 * ext[1])
    except Exception:
        return False


def _slab_along(LOc, HIc, plo, phi, d_, par):
    """Where a box [plo, phi] moved along d_ (s times d_) overlaps each box of LOc, HIc (their three columns): the
    first and last s, as np.where(par, (overlapping across d_: -inf/inf, else inf/-inf), the min and max of
    (L - phi) / d_ and (H - plo) / d_) reduced over the three axes gives them - a coordinate at a time, the
    same numbers (round 34)."""
    lo_ = hi_ = None
    for c in range(3):
        if par[c]:
            m_ = (plo[c] <= HIc[c]) & (LOc[c] <= phi[c])
            a, b = np.where(m_, -np.inf, np.inf), np.where(m_, np.inf, -np.inf)
        else:
            s1, s2 = (LOc[c] - phi[c]) / d_[c], (HIc[c] - plo[c]) / d_[c]
            a, b = np.minimum(s1, s2), np.maximum(s1, s2)
        lo_ = a if lo_ is None else np.maximum(lo_, a)
        hi_ = b if hi_ is None else np.minimum(hi_, b)
    return lo_, hi_


def _hidden_from(session, scope, insts, owners, cor, keep, new_k, cam, by=None, pre=None, limit=None,
                 first=None) -> list | None:
    """Of the parts a step adds: those that cannot be seen from the camera `cam` ([lat, lon]) - from the middle
    of each and from four points toward its corners a straight line to the camera meets another part.
    by: a Counter, given - the parts in front (their ids in the model) counted by the lines of hidden parts
    each stops. pre: a dict kept by the caller across the pages of one booklet - each part's box, its owner,
    its collision object, worked out once (a fair of 3,640 parts took each of its boxes apart again on each
    of 2,000 calls: 4.5 million min()s and max()s, a fifth of its booklet's time; round 31).
    limit: None as soon as that many are found hidden - a camera tried that cannot hide fewer than the best one
    so far, looked at no further (first: the parts to look at first, those the best one hides: they are hidden
    from most sides). The parts are said in the order of new_k, whatever order they were looked at in. (A
    town square's booklet tried twenty cameras on a page with a part inside a wall, each looking at every part
    the page adds: three quarters of its 47 s - round 33.)"""
    import coal
    from .collide import Collider, _xform
    la, lo_ = math.radians(float(cam[0])), math.radians(float(cam[1]))
    d = np.array([math.cos(la) * math.sin(lo_), -math.sin(la), -math.cos(la) * math.cos(lo_)])
    if pre is None:
        pre = {}
    if "lo" not in pre:
        n_ = len(insts)
        LO_, HI_ = np.full((n_, 3), np.nan), np.full((n_, 3), np.nan)
        for k_, c_ in cor.items():
            LO_[k_], HI_[k_] = c_.min(0), c_.max(0)
        pre.update(lo=LO_, hi=HI_, own=np.array([o.split(".")[0] for o in owners]), objs={},
                   col=Collider(lambda ins: scope.flat(ins.part), session.an.cache))
    if "own_i" not in pre:
        # (each part's top owner as a number: compared for each part a page adds, against every part before it)
        names_, inv_ = np.unique(pre["own"], return_inverse=True)
        pre.update(own_i=inv_.reshape(-1), own_code={str(n_): i_ for i_, n_ in enumerate(names_)})
    col = pre["col"]
    key = lambda ins: session.an._key(scope, ins.part)
    kc_ = [k for k in keep if k in cor]
    if not kc_:
        return []
    far = float(np.linalg.norm(pre["hi"][kc_].max(0) - pre["lo"][kc_].min(0))) + 40.0
    # (hidden by what was there before: the other parts of its own step are drawn in colour with it)
    new_set = set(new_k)
    js = [j for j in keep if j in cor and j not in new_set]
    if not js:
        return []
    # the parts a line toward the camera can meet are those whose box it passes through (their boxes grown by
    # more than the line's 0.4 LDU radius): tested only those, nearest first. (Tested were all whose box met
    # the box round the whole line - for a line across a scene half the model, 1,500 tests a page, three
    # quarters of the time a booklet took)
    BLO = pre["lo"][js] - 0.6
    BHI = pre["hi"][js] + 0.6
    own = pre["own"][js]
    own_i = pre["own_i"][js]
    par = np.abs(d) < 1e-9
    d_ = np.where(par, 1.0, d)
    # (the boxes a column at a time: the slab tests below are worked out so - the very numbers, without
    # numpy's max() and min() along rows of three, which took most of the time a page's camera search took)
    BLOc = [np.ascontiguousarray(BLO[:, c]) for c in range(3)]
    BHIc = [np.ascontiguousarray(BHI[:, c]) for c in range(3)]
    # the line toward the camera: one thin rod (0.4 LDU round) as long as the model is across, its mesh made
    # once and moved to each point - a rod drawn from each point, scaled to its length, was baked anew for every
    # line (130,000 for a cinema's 258 pages: four fifths of the time its booklet took)
    rod_model = _sight_rod(session.an.cache, round(far, 0))
    ax_ = np.cross(d, [1.0, 0.0, 0.0] if abs(d[0]) < 0.9 else [0.0, 0.0, 1.0])
    ax_ /= float(np.linalg.norm(ax_))
    R_line = np.stack([ax_, d, np.cross(ax_, d)], 1)
    o_line = None if rod_model is None else coal.CollisionObject(rod_model, coal.Transform3s())
    M_ = np.eye(4)
    M_[:3, :3] = R_line
    objs: dict = pre["objs"]

    def part_obj(j):
        if j not in objs:
            objs[j] = col.obj(insts[j], key(insts[j]), 0.0)[0]
        return objs[j]
    hidden = []
    order_ = list(new_k)
    upd_ = None
    if first:
        f_ = set(first)
        order_ = [k for k in new_k if k in f_] + [k for k in new_k if k not in f_]
        # (what stands in front is counted in the order of new_k too: most_common() breaks its ties by it)
        upd_ = {} if by is not None else None
    for k in order_:
        if limit is not None and len(hidden) >= limit:
            return None
        if k not in cor:
            continue
        if getattr(insts[k], "role", "") == "sticker":
            # a sticker shows by its printed side: turned away from the camera it is not seen, whatever no line
            # meets (its own part, put on in the same step, is in nobody's way here - a popcorn counter's sticker
            # on the side away from the camera passed as seen: cinema, page 191)
            R_ = np.asarray(insts[k].m[:3, :3], float)
            nrm = -R_[:, 1] / max(float(np.linalg.norm(R_[:, 1])), 1e-9)
            if float(nrm @ d) < 0.2:
                hidden.append(k)
                continue
        ctr, half = cor[k].mean(0), (cor[k].max(0) - cor[k].min(0)) / 2
        me = owners[k].split(".")[0]
        other = own_i != pre["own_code"][me]
        # the parts a line from anywhere in this part's box can meet: those whose box the part's own box meets
        # somewhere along the way toward the camera - each of its eleven lines is tested against these alone,
        # the same parts in the same order as against all (round 31)
        klo_, khi_ = cor[k].min(0) - 0.01, cor[k].max(0) + 0.01
        slo_, shi_ = _slab_along(BLOc, BHIc, klo_, khi_, d_, par)
        S_ = np.nonzero(other & (np.maximum(slo_, 0.5) <= np.minimum(shi_, far) + 1e-6))[0]
        sBLO, sBHI = BLO[S_], BHI[S_]
        sBLOc = [c_[S_] for c_ in BLOc]
        sBHIc = [c_[S_] for c_ in BHIc]
        seen = 0
        stopped_by, around = [], []
        # (a rod - an axle, a bar, a pin - is seen by an end that sticks out of what it runs through: one
        # point is enough for it; a plate wants three)
        need = 1 if float(np.sort(half)[1]) * 2 <= 12.5 else 3
        # (its middle, toward its corners, and near each of its six ends: an axle shows by the end that sticks
        # out. Three of the eleven at least: a plate of which one corner peeps out is not shown)
        for sg in ((0, 0, 0), (.6, .6, .6), (-.6, .6, -.6), (.6, -.6, -.6), (-.6, -.6, .6),
                   (.92, 0, 0), (-.92, 0, 0), (0, .92, 0), (0, -.92, 0), (0, 0, .92), (0, 0, -.92)):
            p0 = ctr + half * np.asarray(sg, float)
            tlo, thi = _slab_along(sBLOc, sBHIc, p0, p0, d_, par)
            cand = np.nonzero(np.maximum(tlo, 0.5) <= np.minimum(thi, far))[0]       # (positions in S_)
            blocked = False
            if len(cand) and o_line is not None:
                M_[:3, 3] = p0 + d * 0.5
                o_line.setTransform(_xform(M_))
                for q_ in cand[np.argsort(tlo[cand])]:
                    c_ = int(S_[int(q_)])
                    j = js[c_]
                    oj = part_obj(j)
                    if oj is not None and Collider.collide_objs(o_line, oj) is not None:
                        blocked = True
                        q_ = int(q_)
                        if not ((sBLO[q_] <= p0) & (p0 <= sBHI[q_])).all():   # (not the part it stands on or in: one in front)
                            stopped_by.append(str(own[c_]))
                        else:
                            around.append(str(own[c_]))
                        break
            if not blocked:
                seen += 1
                if seen >= need:
                    break
        if seen < need:
            hidden.append(k)
            if upd_ is not None:
                upd_[k] = stopped_by or around
            elif by is not None:
                # (what it is inside of, where nothing stands in front of it: `in_front` came back {} for a part
                # the modular's booklet drew hidden, and its designer had nothing to go on)
                by.update(stopped_by or around)
    if limit is not None and len(hidden) >= limit:
        return None
    if first:
        pos_ = {k: i for i, k in enumerate(new_k)}
        hidden.sort(key=lambda k: pos_[k])
        if upd_ is not None:
            for k in hidden:
                if k in upd_:
                    by.update(upd_[k])
    return hidden


def _sight_rod(cache, length: float, radius: float = 0.4, sides: int = 16):
    """The BVH of a closed rod `length` long along its own +y from its origin, `radius` round - a line of sight
    to the camera (_hidden_from) - kept in the analyser's mesh cache by its length."""
    from types import SimpleNamespace
    if length < 0.5:
        return None
    ang = [2 * math.pi * k / sides for k in range(sides)]
    ring = lambda y: [np.array([radius * math.cos(a), y, radius * math.sin(a)]) for a in ang]
    lo_r, hi_r = ring(0.0), ring(float(length))
    tris = []
    for k in range(sides):
        a0, a1, b0, b1 = lo_r[k], lo_r[(k + 1) % sides], hi_r[k], hi_r[(k + 1) % sides]
        tris += [[a0, b0, b1], [a0, b1, a1]]
        tris += [[np.array([0.0, 0.0, 0.0]), a0, a1], [np.array([0.0, float(length), 0.0]), b1, b0]]
    T = np.array(tris, float)
    flat = SimpleNamespace(tris=T, tri_ok=np.zeros(len(T), bool))
    return cache.get(("_sight_rod", float(length), radius, sides), flat, 0.0)[0]


def _a(noun: str) -> str:
    return ("an " if noun[:1] in "aeiou" else "a ") + noun
