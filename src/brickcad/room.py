"""The room of what moves.

A wheel needs room over its lock and over its bump, a door over its swing, a lid, a lever, a bucket: room a
body's designer has to leave free and cannot see in a model that stands still. keep(): every motion of the
model taken from one end of its travel to the other and noted in the model - a comment line a motion (its
driver and its two ends), and the line of the model's top as it is then - on a chassis before its body goes
on. From then on:

check(): each noted motion taken through the travel it had, whatever stands in its way now - the parts that
are in its room, each with the moving part it meets and from where on the way. Two motions that move one part
(a front wheel: its steering and its spring) are taken together, each through its travel with the other at
its ends.

into(): the question the placing tools ask of a part that is not there yet - laid here, is it in what moves?

swept(): the poses themselves - every moving part at every few LDU of each noted travel - kept beside the
parts library's cache, so that the next process has them without following a motion again.

(The designer of a car body, of what it missed most: "a tool that gives the space swept by every moving part
(wheels at full lock and full bump, doors, lid) as a keep-out zone, with cover() respecting it. I worked out
the wheel and door clearances by hand, and that caused most of my rebuilds". Its arches stood 3.3 studs over
the tyres; the wheels of that chassis come up 1.9 studs at the back and 2.5 at the front, lock and bump
together - the arches of the official cars stand 0.1 to 2.6 studs over theirs.)

carry(): a part put on what a noted motion moves - a skin on a door, a guard on a hub - goes with it from then
on: it is taken along through the motion as one with what it is on, and what it meets on the way is said when
it is placed."""
from __future__ import annotations

import copy
import hashlib
import math
import os
import pickle
import time

import numpy as np

ROOM_TAG = "0 !BRICKCAD ROOM "      # <driver> <about | -> <turn | slide> <low end | free> <high end | free> <round> <what>
FLOOR_TAG = "0 !BRICKCAD FLOOR "    # <middle | sides> <axis 0 | 2> <from> <to> <the ground's y> <heights in LDU ...>

STEP_LDU = 4.0          # a pose is kept once a part has gone this far since the last kept
MOST_FRAMES = 160       # ... and no more of them than this for one motion
MOVES = 1.0             # LDU: a part that goes less far than this in a motion is not of that motion's room
INTO = 0.45             # two parts are into each other when their meshes shrunk by this much still meet
ROUND = 1.5             # LDU: a part whose box grows by less than this through a motion turns in itself
VERSION = 6
VARIANTS = 4            # so many sets of poses are kept for one noted motion (the newest first)


# ------------------------------------------------------------------------------------------------- what is noted

def key_of(rec) -> str:
    return f"{rec['part']}/{rec.get('about') or '-'}/{rec['mode']}"


def parse(line: str):
    """A ROOM line -> (key, record)."""
    w = line.strip()[len(ROOM_TAG):].split(None, 6)
    if len(w) < 6 or w[2] not in ("turn", "slide"):
        raise ValueError("not a room line")
    end = lambda x: None if x == "free" else float(x)
    rec = dict(part=w[0], about=None if w[1] == "-" else w[1], mode=w[2], lo=end(w[3]), hi=end(w[4]),
               round=float(w[5]), what=w[6].strip() if len(w) > 6 else "")
    return key_of(rec), rec


def line_of(rec) -> str:
    end = lambda v: "free" if v is None else f"{v:.6g}"
    return ROOM_TAG + (f"{rec['part']} {rec.get('about') or '-'} {rec['mode']} {end(rec['lo'])} {end(rec['hi'])} "
                       f"{rec.get('round', 0.0):.6g} {rec.get('what', '')}").rstrip()


def parse_floor(line: str):
    w = line.strip()[len(FLOOR_TAG):].split()
    if len(w) == 2 and w[0] == "parts":
        return "parts", int(w[1])           # (how many parts the model had when the line was noted)
    if len(w) < 6 or w[0] not in ("middle", "sides"):
        raise ValueError("not a floor line")
    return w[0], dict(la=int(w[1]), x0=float(w[2]), x1=float(w[3]), ground=float(w[4]), h=[float(x) for x in w[5:]])


def floor_lines(floor) -> list:
    out = []
    for name in ("middle", "sides"):
        f = (floor or {}).get(name)
        if f:
            out.append(FLOOR_TAG + f"{name} {f['la']} {f['x0']:.6g} {f['x1']:.6g} {f['ground']:.6g} " +
                       " ".join(f"{v:.5g}" for v in f["h"]))
    if out and (floor or {}).get("parts"):
        out.append(FLOOR_TAG + f"parts {int(floor['parts'])}")
    return out


def rooms(s, model=None) -> dict:
    mdl = s.model(model)
    s._poses(mdl)
    if not hasattr(mdl, "rooms"):
        mdl.rooms = {}
    return mdl.rooms


def _unit_of(rec) -> str:
    return "degrees" if rec["mode"] == "turn" else "ldu"


def _name(rec) -> str:
    return (f"{rec['part']} " + ("slid" if rec["mode"] == "slide" else "turned") +
            (f" against {rec['about']}" if rec.get("about") and rec["about"] != rec["part"] else ""))


def _travel_of(rec):
    if rec["lo"] is None and rec["hi"] is None:
        return "goes on round"
    return [rec["lo"], rec["hi"]]


# ------------------------------------------------------------------------------------------- the poses of a motion

class Swept:
    """One noted motion through its noted travel: where each part it moves is at every few LDU of the way."""

    def __init__(self, key, rec, with_=None):
        self.key, self.rec, self.with_ = key, rec, with_
        self.q = []                 # the driver's value at each pose kept (degrees or LDU)
        self.ids = []               # (owner id, part name, colour) of each moving piece
        self.base = None            # (N, 4, 4): where each stands in the model's own lines
        self.M = None               # (F, N, 4, 4)
        self.flo = self.fhi = None  # (F, N, 3): each piece's box at each pose
        self.blo = self.bhi = None  # (N, 3): ... and over all of them
        self.short = {}             # way -> (how far it got, why) where the noted end was not reached
        self.error = None
        self.movers = set()         # the ids of every part the motion moves, those that turn in themselves too
        self.round_only = False
        self.added = set()          # ids of parts put on what it moves after it was followed (taken along as one with it)
        self.sig = None             # the parts that were one with its moving pieces when it last went through its
                                    # travel with contacts looked at, and met nothing (None: not gone through so)

    def owners(self) -> set:
        return {o for o, _, _ in self.ids}

    def title(self) -> str:
        t = _name(self.rec)
        if self.with_:
            t += f", with {self.with_['name']} at {self.with_['at']:g}"
        return t


def _corners(scope, part):
    f = scope.flat(part)
    lo, hi = f.bbox() if f is not None and len(f.tris) else (np.zeros(3), np.zeros(3))
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)


_HULL = {}


def _hull(scope, part):
    """The corners of a part's hull, in its own frame: what its box in any pose is the box of."""
    if part in _HULL:
        return _HULL[part]
    f = scope.flat(part)
    if f is None or not len(f.tris):
        pts = np.zeros((0, 3))
    else:
        pts = np.unique(np.round(np.asarray(f.tris, float).reshape(-1, 3), 3), axis=0)
        if len(pts) > 40:
            try:
                from scipy.spatial import ConvexHull
                pts = pts[ConvexHull(pts).vertices]
            except Exception:
                pass
    if len(_HULL) > 4000:
        _HULL.clear()
    _HULL[part] = pts
    return pts


def _follow(s, key, rec, model=None, budget=40.0, with_=None) -> Swept:
    """The motion `rec` of the session `s` (which may stand in a pose kept beside its model) through its
    noted travel, contacts not looked at."""
    from . import motion
    sw = Swept(key, rec, with_)
    slide = rec["mode"] == "slide"
    turn = not slide
    runs = {}
    for sg, end in ((-1.0, rec["lo"]), (1.0, rec["hi"])):
        if end is None:
            if slide or sg < 0:
                continue                                    # (round and round: one way is the whole of it)
            end = float(rec.get("round") or 360.0)
        if abs(end) < 1e-6:
            continue
        got = {}
        try:
            d = motion.drive(s, rec["part"], float(end), about=rec.get("about"), slide=slide, model=model,
                             collisions=False, settle_most=24, budget=budget, probe=lambda **k: got.update(k))
        except (KeyError, ValueError) as e:
            sw.error = str(e.args[0] if e.args else e)[:200]
            return sw
        if d.get("error") or d.get("locked") or not got.get("frames"):
            sw.error = str(d.get("error") or d.get("locked") or "nothing moves")[:240]
            return sw
        runs[sg] = got
        if not d.get("reached"):
            st = d.get("stopped") or {}
            sw.short[sg] = (d.get("done"), str(st.get("why") or ("the time ran out" if st.get("time_ran_out") else ""))[:200])
    return _poses_of(sw, runs)


def _poses_of(sw: Swept, runs: dict) -> Swept:
    """The frames of a motion's drives (runs: {-1.0 | 1.0: what drive()'s probe was handed}) as its kept poses:
    the pieces that go somewhere, at every few LDU of the way."""
    from . import motion
    turn = sw.rec["mode"] != "slide"
    if not runs:
        sw.error = "it has no travel noted"
        return sw
    any_ = next(iter(runs.values()))
    insts, owners, body_k = any_["insts"], any_["owners"], any_["body_k"]
    scope = any_["mech"].scope
    seq = []
    for sg in (-1.0, 1.0):
        k = runs.get(sg)
        if not k:
            continue
        fr = [(sg, i) for i in range(len(k["frames"]))]
        seq += list(reversed(fr[1:] if runs.get(1.0) else fr)) if sg < 0 else fr
    shown = (lambda q: math.degrees(q)) if turn else (lambda q: q)
    cand = sorted({kk for k in runs.values() for _, T, _ in k["frames"][:: max(1, len(k["frames"]) // 40)] + k["frames"][-1:]
                   for kk, b in body_k.items() if b in T})
    if not cand:
        sw.error = "nothing moves"
        return sw
    base = np.array([np.asarray(insts[kk].m, float) for kk in cand])
    C = np.array([_corners(scope, insts[kk].part) for kk in cand])            # (N, 8, 3)
    eye = np.eye(4)

    def mats(sg, i):
        T = runs[sg]["frames"][i][1]
        out = np.empty((len(cand), 4, 4))
        for j, kk in enumerate(cand):
            b = body_k.get(kk)
            out[j] = (motion._mat(T[b]) if b in T else eye) @ base[j]
        return out

    def boxes(M):
        W = np.einsum("nij,nkj->nki", M[:, :3, :3], C) + M[:, None, :3, 3]
        return W, W.min(1), W.max(1)
    W0, _, _ = boxes(base)
    all_M = [mats(sg, i) for sg, i in seq]
    all_W = [boxes(M) for M in all_M]
    far = np.zeros(len(cand))
    for W, _, _ in all_W:
        far = np.maximum(far, np.linalg.norm(W - W0, axis=2).max(1))
    goes = np.where(far >= MOVES)[0]
    sw.movers = {owners[cand[j]] for j in goes}
    # a part that turns in itself - a tyre on its axle, a gear, a shaft - goes through no room but its own:
    # the box round its surface in every pose is the box round it as it stands
    look = list(range(0, len(seq), max(1, len(seq) // 120))) + [len(seq) - 1]
    mv = []
    for j in goes:
        q = _hull(scope, insts[cand[j]].part)
        if not len(q):
            continue
        B = q @ base[j][:3, :3].T + base[j][:3, 3]
        lo0, hi0 = B.min(0), B.max(0)
        # (a round part is drawn with 16 or 48 flats round it: its box breathes by a few hundredths of its size)
        least = max(ROUND, 0.03 * float((hi0 - lo0).max()) / 2.0)
        grow = 0.0
        for n in look:
            M = all_M[n][j]
            Wp = q @ M[:3, :3].T + M[:3, 3]
            grow = max(grow, float(np.abs(Wp.min(0) - lo0).max()), float(np.abs(Wp.max(0) - hi0).max()))
            if grow > least:
                break
        if grow > least:
            mv.append(j)
    mv = np.array(mv, int)
    if not len(mv):
        sw.error = "nothing goes beyond where it stands (what moves turns in itself)"
        sw.round_only = True
        return sw
    step = STEP_LDU
    while True:
        pick, last = [0], all_W[0][0][mv]
        for n in range(1, len(seq) - 1):
            if float(np.linalg.norm(all_W[n][0][mv] - last, axis=2).max()) >= step or seq[n][1] == 0:
                pick.append(n)
                last = all_W[n][0][mv]
        if len(seq) > 1:
            pick.append(len(seq) - 1)
        if len(pick) <= MOST_FRAMES:
            break
        step *= 1.5
    sw.q = [round(float(shown(runs[seq[n][0]]["frames"][seq[n][1]][0])), 3) for n in pick]
    sw.ids = [(owners[cand[j]], insts[cand[j]].part, int(insts[cand[j]].color)) for j in mv]
    sw.base = base[mv]
    sw.M = np.array([all_M[n][mv] for n in pick])
    sw.flo = np.array([all_W[n][1][mv] for n in pick])
    sw.fhi = np.array([all_W[n][2][mv] for n in pick])
    sw.blo, sw.bhi = sw.flo.min(0), sw.fhi.max(0)
    return sw


def _frozen(s):
    c = copy.copy(s)
    c.models = copy.deepcopy(s.models)
    c._undo, c._redo, c._hist = [], [], {}
    c._docs_by_text, c._kept_lru = [], []         # (its own: what it reads is told by its own lines)
    return c


def _stood(s, rec, at, model=None, budget=30.0):
    """A copy of the session standing with the motion `rec` taken to `at` - its pose kept beside the model,
    the model's lines as they are. None where the motion does not get there."""
    from . import motion
    c = _frozen(s)
    mname = c._model_name(model) if model else c.main
    c._stand = (mname, None)
    try:
        r = motion.drive(c, rec["part"], float(at), about=rec.get("about"), slide=rec["mode"] == "slide", model=model,
                         collisions=False, apply=True, settle_most=24, budget=budget)
    except (KeyError, ValueError):
        return None
    if r.get("error") or r.get("locked") or r.get("reached") is False:
        return None
    return c


def _pairs(singles) -> list:
    """The pairs of noted motions that move a part in common, each with the ends of the first that the second
    is to be taken through its travel at."""
    out = []
    for a in singles:
        if a.error or not a.owners():
            continue
        ends = [v for v in (a.rec["lo"], a.rec["hi"]) if v is not None and abs(v) > 1e-6]
        if not ends:
            continue                                # (it goes on round: where it stands is no end)
        for b in singles:
            if b is a or b.error:
                continue
            # (what the first takes somewhere else and the second moves there too)
            both = a.owners() & b.owners()
            if both:
                out.append((a, b, ends, both))
    return out


def _expanded(s, model=None):
    from . import motion
    mname = s._model_name(model) if model else s.main
    insts, owners = s._instances_of(mname)
    scope = s.doc().scope
    insts, owners, *_ = motion._expand(s, scope, insts, owners)
    return insts, owners, scope


def _item(rec, with_=None) -> str:
    return line_of(rec) + ("" if not with_ else f" | with {with_['key']} at {with_['at']:.6g}")


def _cache_file(s, model=None):
    from .config import paths
    d = paths().cache / "rooms"
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    mname = s._model_name(model) if model else s.main
    h = hashlib.sha1(f"{VERSION}|{getattr(s.lib, 'root', '')}|{mname}".encode()).hexdigest()
    return d / (h + ".pkl")


def _still_so(sw: Swept, where: dict) -> bool:
    """Whether every piece the kept poses are of stands in the model as it did when they were kept. (A part
    that was put on a moving one later and is gone again, or stands elsewhere, is only taken out of them.)"""
    drop = []
    for n, ((o, part, _), M0) in enumerate(zip(sw.ids, sw.base)):
        hit = where.get((o, part))
        if hit is None or not any(np.allclose(m, M0, atol=2e-3) for m in hit):
            if o not in getattr(sw, "added", ()):
                return False
            drop.append(n)
    if drop:
        keep = [n for n in range(len(sw.ids)) if n not in drop]
        gone = {sw.ids[n][0] for n in drop} - {sw.ids[n][0] for n in keep}
        sw.ids = [sw.ids[n] for n in keep]
        sw.base, sw.M, sw.flo, sw.fhi = sw.base[keep], sw.M[:, keep], sw.flo[:, keep], sw.fhi[:, keep]
        sw.blo, sw.bhi = sw.flo.min(0), sw.fhi.max(0)
        sw.movers = set(sw.movers) - gone
        sw.added = set(sw.added) - gone
    return True


def _read(f) -> dict:
    """What a cache file holds: {a noted motion's line (and what it was followed with): its kept sets of poses}."""
    if f is None or not f.exists():
        return {}
    try:
        got = pickle.loads(f.read_bytes())
        return {k: list(v) for k, v in got["items"].items()} if got.get("version") == VERSION else {}
    except Exception:
        return {}


def _load(s, model=None) -> dict:
    store = s.__dict__.get("_room_swept")
    if store is None:
        store = s.__dict__["_room_swept"] = _read(_cache_file(s, model))
    return store


def _same(a: Swept, b: Swept) -> bool:
    if a.round_only or b.round_only or a.base is None or b.base is None:
        return bool(a.round_only) == bool(b.round_only)
    return list(a.ids) == list(b.ids) and a.base.shape == b.base.shape and bool(np.allclose(a.base, b.base, atol=2e-3))


def _save(s, model=None):
    """The kept poses of this session written beside the parts library's cache - with what another session
    has written there since (models of several sessions bear one name)."""
    f = _cache_file(s, model)
    mine = s.__dict__.get("_room_swept")
    if f is None or mine is None:
        return
    disk = _read(f)
    out = {}
    for k in list(mine) + [k for k in disk if k not in mine]:
        vs = list(mine.get(k, []))
        for v in disk.get(k, []):
            if not any(_same(v, w) for w in vs):
                vs.append(v)
        out[k] = vs[:VARIANTS]
    while len(out) > 400:
        out.pop(next(reversed(out)))
    try:
        tmp = f.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(pickle.dumps(dict(version=VERSION, items=out)))
        os.replace(tmp, f)
    except OSError:
        pass


def swept(s, model=None, budget=240.0, fresh=False, farm=False) -> list:
    """Every noted motion's poses, and each pair's that move a part in common: from memory, from the cache
    beside the parts library's, or followed now (and kept in both). A motion's poses are kept as long as the
    pieces they are of stand in the model where they stood - and a few sets of them for one motion: the same
    chassis is opened with and without its body, and models of several sessions bear one name."""
    recs = rooms(s, model)
    if not recs:
        return []
    insts, owners, _ = _expanded(s, model)
    where = {}
    for i, o in zip(insts, owners):
        where.setdefault((o, i.part), []).append(np.asarray(i.m, float))
    good = lambda sw: bool(sw.round_only) or (not sw.error and _still_so(sw, where))
    store = {} if fresh else _load(s, model)

    def pick(it):
        return next((v for v in store.get(it, []) if good(v)), None)

    def put(it, sw):
        if sw.round_only or not sw.error:
            store[it] = [sw] + [v for v in store.get(it, []) if v is not sw][:VARIANTS - 1]
    t_end = time.time() + budget
    left = lambda: max(5.0, min(40.0, t_end - time.time()))
    new = False
    singles = []
    ids = set(owners) | {o.split(".")[0] for o in owners}
    for key, rec in recs.items():
        it = _item(rec)
        gone = [x for x in (rec["part"], rec.get("about")) if x and x not in ids]
        if gone:
            sw = Swept(key, rec)
            sw.error = f"{', '.join(gone)} is no longer in the model"
            singles.append(sw)
            continue
        sw = pick(it)
        if sw is None:
            if time.time() > t_end:
                sw = Swept(key, rec)
                sw.error = "not followed: the time for one call ran out"
                singles.append(sw)
                continue
            sw = _follow(s, key, rec, model, budget=left())
            put(it, sw)
            new = True
        singles.append(sw)
    out = list(singles)
    stands = {}
    pairs = [(a, b, at, both, dict(key=a.key, name=_name(a.rec), at=at))
             for a, b, ends, both in _pairs(singles) for at in ends]
    # (those that are to be followed: each by a process of its own where the caller lets it and there are several)
    far = {}
    if farm:
        need = [n for n, (a, b, at, both, w) in enumerate(pairs) if pick(_item(b.rec, w)) is None]
        if len(need) > 1:
            got = _farm(s, model, [dict(kind="pair", a=pairs[n][0].rec, at=pairs[n][2], key=pairs[n][1].key,
                                        rec=pairs[n][1].rec, budget=left(), **{"with": pairs[n][4]}) for n in need],
                        budget=max(10.0, t_end - time.time()))
            far = {n: r for n, r in zip(need, got) if r is not None}
    for n, (a, b, at, both, w) in enumerate(pairs):
        if True:
            it = _item(b.rec, w)
            sw = pick(it)
            if sw is not None:
                if not sw.round_only:
                    out.append(sw)
                continue
            if n in far:
                sw = far[n]
            else:
                if time.time() > t_end:
                    sw = Swept(b.key, b.rec, w)
                    sw.error = "not followed: the time for one call ran out"
                    out.append(sw)
                    continue
                if (a.key, at) not in stands:
                    stands[(a.key, at)] = _stood(s, a.rec, at, model)
                c = stands[(a.key, at)]
                if c is None:
                    continue
                sw = _follow(c, b.key, b.rec, model, budget=left(), with_=w)
            new = True
            if not sw.error:
                # (only what both move is new here: the rest of the second motion is where it was without the first)
                keep = [j for j, (o, _, _) in enumerate(sw.ids) if o in both]
                if not keep:
                    sw.round_only = True
                else:
                    sw.ids = [sw.ids[j] for j in keep]
                    # where these pieces stand in the model's own lines (the copy stood them elsewhere)
                    sw.base = np.array([(where.get((o, p)) or [np.eye(4)])[0] for o, p, _ in sw.ids])
                    sw.M, sw.flo, sw.fhi = sw.M[:, keep], sw.flo[:, keep], sw.fhi[:, keep]
                    sw.blo, sw.bhi = sw.flo.min(0), sw.fhi.max(0)
            put(it, sw)
            if not sw.round_only:
                out.append(sw)
    while len(store) > 400:
        store.pop(next(iter(store)))
    s.__dict__["_room_swept"] = store
    if new:
        _save(s, model)
    return out


# --------------------------------------------------------------------------------------- is a part in what moves?

class _Tester:
    """The moving pieces of the noted motions, and the question whether a part laid somewhere is into one of
    them at some pose of its travel."""

    def __init__(self, s, model=None, sw_list=None, budget=240.0):
        from .collide import Collider
        self.s = s
        self.scope = s.doc().scope
        self.col = Collider(lambda ins: self.scope.flat(ins.part), s.an.cache)
        self.swept = [sw for sw in (sw_list if sw_list is not None else swept(s, model, budget=budget))
                      if not sw.error]
        self.model = model
        self._alone = {sw.key: sw for sw in self.swept if not sw.with_}
        self._key = {}
        self._crn = {}
        self._stand = None

    def key(self, part):
        if part not in self._key:
            self._key[part] = self.s.an._key(self.scope, part)
        return self._key[part]

    def box(self, part, m):
        if part not in self._crn:
            self._crn[part] = _corners(self.scope, part)
        c = self._crn[part] @ m[:3, :3].T + m[:3, 3]
        return c.min(0), c.max(0)

    def hits(self, part, m, carried_by=(), most=4) -> list:
        """The motions in whose room the part `part` laid at `m` stands: for each the moving part it meets
        first (counted from how the model stands) and the driver's value there. carried_by: ids of parts it
        is fixed to - a motion that moves one of those takes it along, and is not asked."""
        from .document import Instance
        m = np.asarray(m, float)
        lo, hi = self.box(part, m)
        me = Instance(part, 4, m, (), 0, 0, False, "part")
        out = []
        alone = set()
        # (each motion by itself first: two at once are only asked where neither alone comes there)
        for sw in sorted(self.swept, key=lambda x: bool(x.with_)):
            if carried_by and (sw.movers or sw.owners()) & set(carried_by):
                continue
            if sw.with_ and (_name(sw.rec) in alone or sw.with_["name"] in alone):
                continue
            near = np.where((sw.blo <= hi + 0.5).all(1) & (sw.bhi >= lo - 0.5).all(1))[0]
            if not len(near):
                continue
            zero = min(range(len(sw.q)), key=lambda i: abs(sw.q[i]))
            best = None
            for fi in sorted(range(len(sw.q)), key=lambda i: abs(i - zero)):
                for j in near:
                    if not ((sw.flo[fi, j] <= hi + 0.5).all() and (sw.fhi[fi, j] >= lo - 0.5).all()):
                        continue
                    o, pname, colr = sw.ids[j]
                    it = Instance(pname, colr, sw.M[fi, j], (), 0, 0, False, "part")
                    if self.col.test(me, it, self.key(part), self.key(pname), delta=INTO) is None:
                        continue
                    best = (fi, j)
                    break
                if best is not None:
                    break
            if best is None:
                continue
            fi, j = best
            row = dict(motion=_name(sw.rec), meets=sw.ids[j][0], is_a=sw.ids[j][1].removesuffix(".dat"),
                       at=sw.q[fi], unit=_unit_of(sw.rec), travel=_travel_of(sw.rec))
            if sw.with_:
                row["with"] = f"{sw.with_['name']} at {sw.with_['at']:g}"
            else:
                alone.add(row["motion"])
            if fi == zero and abs(sw.q[zero]) < 1e-6 and not sw.with_:
                row["as_it_stands"] = True
            out.append(row)
        # one row a motion: the one nearest to how the model stands (with the other motion at rest first)
        seen, rows = {}, []
        for r in sorted(out, key=lambda r: ("with" in r, abs(r["at"]))):
            if r["motion"] in seen:
                continue
            seen[r["motion"]] = True
            rows.append(r)
        return rows[:most]


def _carry_methods():
    """(the methods below are _Tester's: what is put on a moving part goes with it)"""


def _standing(self, insts):
    """The boxes of the model's parts as they stand."""
    if self._stand is None or self._stand[0] is not insts:
        lo, hi = np.zeros((len(insts), 3)), np.zeros((len(insts), 3))
        for k, i in enumerate(insts):
            lo[k], hi[k] = self.box(i.part, np.asarray(i.m, float))
        self._stand = (insts, lo, hi)
    return self._stand[1], self._stand[2]


def _along(self, part, Ms, sw, insts, owners, skip) -> list:
    """The standing parts that `part`, at the poses Ms of the motion `sw`, is into on the way: each with the
    driver's value where it first is (counted from how the model stands). What it is into as the model
    stands is a collision, and not said here."""
    from .document import Instance
    lo_s, hi_s = _standing(self, insts)
    if part not in self._crn:
        self._crn[part] = _corners(self.scope, part)
    W = np.einsum("fij,kj->fki", Ms[:, :3, :3], self._crn[part]) + Ms[:, None, :3, 3]
    flo, fhi = W.min(1), W.max(1)
    moving = set(sw.movers) | sw.owners()
    if sw.with_:
        a = self._alone.get(sw.with_["key"])
        moving |= set(a.movers) | a.owners() if a is not None else set()
    near = np.where((lo_s <= fhi.max(0) + 0.5).all(1) & (hi_s >= flo.min(0) - 0.5).all(1))[0]
    near = [int(k) for k in near if owners[k] not in moving and owners[k] not in skip
            and owners[k].split(".")[0] not in skip and getattr(insts[k], "role", "part") == "part"]
    if not near:
        return []
    zero = min(range(len(sw.q)), key=lambda i: abs(sw.q[i]))
    seen = {}
    for fi in sorted(range(len(sw.q)), key=lambda i: abs(i - zero)):
        me = Instance(part, 4, Ms[fi], (), 0, 0, False, "part")
        for k in near:
            if owners[k] in seen:
                continue
            if not ((lo_s[k] <= fhi[fi] + 0.5).all() and (hi_s[k] >= flo[fi] - 0.5).all()):
                continue
            if self.col.test(me, insts[k], self.key(part), self.key(insts[k].part), delta=INTO) is not None:
                seen[owners[k]] = fi
    rows = []
    for o, fi in seen.items():
        if fi == zero and not sw.with_:
            continue
        rows.append(dict(motion=_name(sw.rec), meets=o, at=sw.q[fi], unit=_unit_of(sw.rec),
                         **({"with": f"{sw.with_['name']} at {sw.with_['at']:g}"} if sw.with_ else {})))
    return rows


def _carry(self, new, partners, insts, owners, skip=()) -> dict:
    """Parts just placed (new: [(id, instance)]) that are fixed to parts noted motions move (partners: the
    ids of what they are joined to): taken along through each such motion as one with what they are on -
    `meets`: the standing parts they are into on the way; `with`: the motions they go with now (their poses
    are kept with the motion's from here on); `ties`: joined both to what a motion moves and to what stands;
    `links`: joined to parts one motion moves differently."""
    out = dict(meets=[], goes_with=[], ties=[], links=[])
    partners, skip = set(partners), set(skip)
    changed = False
    for sw in sorted(list(self.swept), key=lambda x: bool(x.with_)):
        moving = set(sw.movers) | sw.owners()
        on = partners & moving
        js = [j for j, (o, _, _) in enumerate(sw.ids) if o in on]
        mine = [(pid, ins) for pid, ins in new if pid not in moving or pid in getattr(sw, "added", ())]
        if not js or not mine:
            continue                    # (on nothing this motion takes anywhere; or parts of the motion itself)
        other = set()
        if sw.with_:
            a = self._alone.get(sw.with_["key"])
            other = (set(a.movers) | a.owners()) if a is not None else set()
        off = partners - moving - other - {pid for pid, _ in new}
        if off:
            if not sw.with_:
                out["ties"].append(dict(motion=_name(sw.rec), moved_by_it=sorted(on)[:3], standing=sorted(off)[:3]))
            continue
        rel0 = sw.M[:, js[0]] @ np.linalg.inv(sw.base[js[0]])
        if any(not np.allclose(sw.M[:, j] @ np.linalg.inv(sw.base[j]), rel0, atol=0.02) for j in js[1:]):
            if not sw.with_:
                out["links"].append(dict(motion=_name(sw.rec), between=sorted(on)[:4]))
            # (the motion is another one now: followed anew the next time it is asked for)
            store = self.s.__dict__.get("_room_swept") or {}
            it = _item(sw.rec, sw.with_)
            store[it] = [v for v in store.get(it, []) if v is not sw]
            self.swept.remove(sw)
            changed = True
            continue
        if not sw.with_:
            out["goes_with"].append(_name(sw.rec))
        for pid, ins in mine:
            if getattr(ins, "role", "part") != "part":
                continue
            m = np.asarray(ins.m, float)
            Ms = rel0 @ m
            out["meets"] += [dict(part=pid, **r) for r in _along(self, ins.part, Ms, sw, insts, owners, skip | {pid})]
            if pid in getattr(sw, "added", ()):
                continue
            W = np.einsum("fij,kj->fki", Ms[:, :3, :3], self._crn[ins.part]) + Ms[:, None, :3, 3]
            sw.ids = list(sw.ids) + [(pid, ins.part, int(ins.color))]
            sw.base = np.concatenate([sw.base, m[None]])
            sw.M = np.concatenate([sw.M, Ms[:, None]], axis=1)
            sw.flo = np.concatenate([sw.flo, W.min(1)[:, None]], axis=1)
            sw.fhi = np.concatenate([sw.fhi, W.max(1)[:, None]], axis=1)
            sw.blo, sw.bhi = sw.flo.min(0), sw.fhi.max(0)
            sw.movers = set(sw.movers) | {pid}
            sw.added = set(getattr(sw, "added", ())) | {pid}
            changed = True
    if changed:
        _save(self.s, self.model)
    # one row a part, a motion and what it meets: the nearest to how the model stands
    seen, rows = set(), []
    for r in sorted(out["meets"], key=lambda r: ("with" in r, abs(r["at"]))):
        k = (r["part"], r["motion"], r["meets"])
        if k not in seen:
            seen.add(k)
            rows.append(r)
    out["meets"] = rows[:8]
    out["goes_with"] = sorted(set(out["goes_with"]))
    return out


_Tester.carry = _carry


def tester(s, model=None, budget=240.0):
    """A _Tester for the model's noted motions, or None where none is noted."""
    if not rooms(s, model):
        return None
    t = _Tester(s, model, budget=budget)
    return t if t.swept else None


def into(s, part, m, model=None, carried_by=()) -> list:
    t = tester(s, model)
    return t.hits(s._part_name(part) if not str(part).endswith(".dat") else part, m, carried_by) if t else []


# --------------------------------------------------------------------------------------------------- keep and check

def _candidates(mech: dict) -> list:
    rows = []
    for mo in mech.get("motions", []) or []:
        d = mo.get("drive") or {}
        if not d.get("part"):
            continue
        moves = mo.get("moves", [])
        what = next((r["what"] for r in moves if d["part"] in r.get("parts", [])), "") or (moves[0]["what"] if moves else "")
        rows.append(dict(part=d["part"], about=d.get("about"), mode="slide" if d.get("slide") else "turn",
                         what=" ".join(what.split(",")[0].split())[:60], n=sum(r.get("n", 1) for r in moves)))
    for r in mech.get("turns_freely", []) or []:
        rows.append(dict(part=r["part"], about=r.get("about"), mode="turn",
                         what=" ".join(str(r.get("what", "")).split(",")[0].split())[:60], n=r.get("n", 1), free=True))
    return rows


def _line_of_top(s, model=None):
    """The line of the model's top along its length, a stud a place, in LDU above what it stands on: along
    the middle (the two fifths of the width about it) and along the sides (the rest). None for a model without
    a tyre - it is a vehicle's body that is built on this line."""
    from .style import _surface
    insts, _ = s._instances_of(s._model_name(model) if model else s.main)
    insts = [i for i in insts if getattr(i, "role", "part") in ("part", "chain")]
    if not insts:
        return None
    scope = s.doc().scope
    title = {}

    def tt(i):
        if i.part not in title:
            f = s.lib.file(i.part)
            title[i.part] = ((f.title if f else "") or "").lower()
        return title[i.part]
    if not any("tyre" in tt(i) or "tire" in tt(i) for i in insts):
        return None
    P, wh = [], []
    for i in insts:
        q = _surface(scope, i.part)
        if len(q):
            P.append(q @ i.m[:3, :3].T + i.m[:3, 3])
            wh.append(np.full(len(q), "tyre" in tt(i) or "tire" in tt(i) or "wheel" in tt(i)))
    P, wh = np.vstack(P), np.concatenate(wh)
    lo, hi = P.min(0), P.max(0)
    la = 2 if (hi[2] - lo[2]) >= (hi[0] - lo[0]) else 0
    wa = 0 if la == 2 else 2
    n = max(1, int(np.ceil((hi[la] - lo[la]) / 20.0)))
    il = np.clip(((P[:, la] - lo[la]) / 20.0).astype(int), 0, n - 1)
    hgt = hi[1] - P[:, 1]
    mid = np.abs(P[:, wa] - (lo[wa] + hi[wa]) / 2.0) <= 0.2 * (hi[wa] - lo[wa])
    out = {}
    for name, sel in (("middle", mid & ~wh), ("sides", ~mid & ~wh)):
        h = np.zeros(n)
        np.maximum.at(h, il[sel], hgt[sel])
        out[name] = dict(la=la, x0=float(lo[la]), x1=float(lo[la] + 20.0 * n), ground=float(hi[1]),
                         h=[round(float(v), 1) for v in h])
    return out


def _take(s, c, model=None, budget=60.0) -> dict:
    """One motion of the model taken to its two ends, contacts looked at: the note to make of it (`rec`), what
    to say of it (`row`), the parts it moves (`moving`) and its poses on the way (`sw`) - or why not (`skip`)."""
    from . import motion
    rec = dict(part=c["part"], about=c["about"], mode=c["mode"], lo=None, hi=None, round=0.0, what=c["what"])
    got = {}
    try:
        t = motion.travel(s, c["part"], about=c["about"], slide=c["mode"] == "slide", model=model,
                          on_frames=lambda way, **kk: got.__setitem__(way, kk), budget=budget)
    except (KeyError, ValueError) as e:
        return dict(rec=rec, skip=str(e.args[0] if e.args else e)[:160])
    if t.get("error") or t.get("locked") or "range" not in t:
        return dict(rec=rec, skip=str(t.get("error") or t.get("locked") or "it does not move")[:160])
    lo, hi = t["range"]
    if [e for e in t.get("ends", []) if e.get("not_found")]:
        return dict(rec=rec, skip="an end of its travel was not found in the time: travel() of it with a larger "
                                  "budget, then keep again")
    if lo is None and hi is None:
        if c["mode"] == "slide":
            return dict(rec=rec, skip="nothing stops its slide either way")
        fr = (got.get(1.0) or {}).get("frames") or []
        rec["round"] = round(min(1440.0, max(360.0, abs(math.degrees(fr[-1][0])) if fr else 360.0)), 1)
    elif lo is None or hi is None:
        # one end only (a winch that goes on round the other way): from that end to how it stands
        lo, hi = (0.0 if lo is None else lo), (0.0 if hi is None else hi)
    if lo is not None and hi is not None and abs(hi - lo) < 1e-6:
        return dict(rec=rec, skip="it does not move from where it stands")
    rec["lo"], rec["hi"] = lo, hi
    moving = set()
    for kk in got.values():
        bk, ow = kk["body_k"], kk["owners"]
        for _, T, _ in kk["frames"][:: max(1, len(kk["frames"]) // 12)] + kk["frames"][-1:]:
            moving.update(ow[i] for i, b in bk.items() if b in T)
    row = dict(motion=_name(rec), what=rec["what"], unit=_unit_of(rec), travel=_travel_of(rec))
    ends = {e.get("way"): e for e in t.get("ends", [])}
    for way, nm in (("-", "low_end"), ("+", "high_end")):
        e = ends.get(way) or {}
        if e.get("by"):
            row[nm] = "meets: " + ", ".join(f"{x['a']} and {x['b']}" for x in e["by"][:2])
        elif e.get("why"):
            row[nm] = str(e["why"])[:120]
    # its poses, of the frames it was just taken through: to each end (one way round for what goes on round)
    if rec["lo"] is None:
        runs = {1.0: got[1.0]} if got.get(1.0, {}).get("frames") else {}
    else:
        runs = {sg: got[sg] for sg, end in ((-1.0, rec["lo"]), (1.0, rec["hi"]))
                if abs(end) > 1e-6 and got.get(sg, {}).get("frames")}
    sw = None
    try:
        sw = _poses_of(Swept(key_of(rec), rec), runs)
    except Exception:
        sw = None
    return dict(rec=rec, row=row, moving=moving, sw=sw)


def _workers() -> int:
    """How many processes a call may start beside its own (BRICKCAD_WORKERS; 0: none)."""
    try:
        return max(0, int(os.environ["BRICKCAD_WORKERS"]))
    except (KeyError, ValueError):
        return max(0, min(8, (os.cpu_count() or 2) // 2))


def _farm(s, model, jobs, budget) -> list:
    """Each job done by a process of its own, on the model as it stands: the results in the jobs' order, None
    for one that failed or was not done in the time (the caller does it itself, or says so). A motion is
    followed by one core; a chassis has a dozen of them and the machine a dozen cores."""
    import shutil
    import subprocess
    import sys
    import tempfile
    n = _workers()
    out = [None] * len(jobs)
    if n < 2 or len(jobs) < 2:
        return out
    d = tempfile.mkdtemp(prefix="brickcad-room-")
    procs = []
    try:
        f = os.path.join(d, "model.mpd")
        with open(f, "w", encoding="utf-8") as fh:
            fh.write(s.to_text())
        env = dict(os.environ)
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = os.pathsep.join([here] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        env["BRICKCAD_WORKERS"] = "0"
        pending = list(enumerate(jobs))
        t_end = time.time() + budget
        while pending or procs:
            while pending and len(procs) < n:
                i, job = pending.pop(0)
                jf = os.path.join(d, f"job{i}.pkl")
                with open(jf, "wb") as fh:
                    pickle.dump(dict(file=f, main=s.main, model=model, dirs=[str(x) for x in getattr(s, "dirs", [])],
                                     job=job), fh)
                procs.append((i, jf, subprocess.Popen(
                    [sys.executable, "-c", "import sys; from brickcad import room; room._work(sys.argv[1])", jf],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)))
            for item in list(procs):
                i, jf, pr = item
                if pr.poll() is None:
                    continue
                procs.remove(item)
                try:
                    with open(jf + ".out", "rb") as fh:
                        out[i] = pickle.load(fh)
                except Exception:
                    out[i] = None
            if time.time() > t_end:
                break
            time.sleep(0.05)
    except OSError:
        pass
    finally:
        for _, _, pr in procs:
            try:
                pr.kill()
            except OSError:
                pass
        shutil.rmtree(d, ignore_errors=True)
    return out


def _work(path):
    """A process started by _farm(): the job in the file `path` done on the model saved beside it, its result
    left in `path`.out."""
    from pathlib import Path
    from .session import Session
    with open(path, "rb") as fh:
        j = pickle.load(fh)
    s = Session.open(j["file"])
    s.dirs = [Path(x) for x in j.get("dirs", [])] + list(s.dirs)
    job, model = j["job"], j.get("model")
    if job["kind"] == "take":
        res = _take(s, job["cand"], model, budget=job["budget"])
    else:
        c = _stood(s, job["a"], job["at"], model)
        res = None if c is None else _follow(c, job["key"], job["rec"], model, budget=job["budget"], with_=job["with"])
    with open(path + ".tmp", "wb") as fh:
        pickle.dump(res, fh)
    os.replace(path + ".tmp", path + ".out")


def keep(s, model=None, again=False, budget=300.0) -> dict:
    """Note every motion of the model with the travel it has now (and, for a vehicle, the line of its top):
    what a body built on it has to leave free. again: the motions noted before are taken anew as well."""
    from . import motion
    mdl = s.model(model)
    recs = rooms(s, model)
    t_end = time.time() + budget
    mech = motion.mechanism(s, model)
    if not isinstance(mech, dict):
        import json
        mech = json.loads(mech)
    cands = _candidates(mech)
    new, rows, skipped = {}, [], []
    known = {} if again else dict(recs)
    old = None
    if known:
        try:
            old = [sw for sw in swept(s, model, budget=max(10.0, 0.4 * budget)) if not sw.with_ and sw.movers]
        except Exception:
            old = None
    todo = [c for c in cands if key_of(dict(part=c["part"], about=c["about"], mode=c["mode"])) not in known]
    each = lambda: max(8.0, min(60.0, t_end - time.time()))
    got = {}
    if len(todo) > 2 and len(s._parts(s._model_name(model) if model else s.main)[0]) >= 150:
        # (a model of some hundred parts: seconds a motion - each in a process of its own from the first)
        far = _farm(s, model, [dict(kind="take", cand=c, budget=each()) for c in todo],
                    budget=max(10.0, t_end - time.time()))
        got.update({i: r for i, r in enumerate(far) if r is not None})
    for n, c in enumerate(todo):
        if n in got:
            continue
        if time.time() > t_end:
            break
        t0 = time.time()
        got[n] = _take(s, c, model, budget=each())
        # (a motion that takes seconds to follow, and more of them to come: each of the rest in a process of its own)
        if n == 0 and time.time() - t0 > 2.5 and len(todo) > 2:
            far = _farm(s, model, [dict(kind="take", cand=c2, budget=each()) for c2 in todo[1:]],
                        budget=max(10.0, t_end - time.time()))
            got.update({i + 1: r for i, r in enumerate(far) if r is not None})
    store = _load(s, model)
    for n, c in enumerate(todo):
        r = got.get(n)
        if r is None:
            if time.time() > t_end:
                skipped.append(dict(motion=_name(dict(part=c["part"], about=c["about"], mode=c["mode"])),
                                    why="the time for one call ran out: keep it with another call"))
                continue
            r = _take(s, c, model, budget=each())
        rec = r["rec"]
        if "skip" in r:
            skipped.append(dict(motion=_name(rec), why=r["skip"]))
            continue
        # the same motion under another driver's name (one noted before, or just now, named by another of its parts)
        moving = r["moving"]
        twin = next((sw for sw in (old or []) if sw.rec["mode"] == rec["mode"] and sw.movers and
                     len(sw.movers & moving) >= 0.8 * max(len(sw.movers), len(moving), 1)), None) if moving else None
        if twin is not None:
            continue
        k = key_of(rec)
        new[k] = rec
        rows.append(r["row"])
        sw = r.get("sw")
        if sw is not None and (sw.round_only or not sw.error):
            it = _item(rec)
            store[it] = [sw] + [v for v in store.get(it, []) if v is not sw][:VARIANTS - 1]
    floor = None
    try:
        floor = _line_of_top(s, model)
    except Exception:
        floor = None
    # The floor is the line of the chassis' top, noted once. Taken anew with every keep="again", it was the
    # line of the body itself as soon as a body stood on the chassis: a delivered car's top lay "0.2 studs
    # above the floor" from end to end. It stays where the model has grown since by a quarter and more
    # (keep="floor" takes it anew all the same), and it carries the number of parts it was noted on.
    n_now = _n_parts(s, model)
    has = getattr(mdl, "floor", None)
    grown = bool(has and has.get("parts") and n_now > 1.25 * has["parts"])
    take = bool(floor) and (not has or (again and not grown))
    if new or again or take:
        s._snapshot()
        mdl = s.model(model)
        recs = rooms(s, model)
        if again:
            recs.clear()
        recs.update(new)
        if take:
            mdl.floor = dict(floor, parts=n_now)
    out = dict(noted=len(new), motions=rows, in_all=len(recs))
    if known:
        out["noted_before"] = [dict(motion=_name(r), unit=_unit_of(r), travel=_travel_of(r)) for r in known.values()]
    if skipped:
        out["not_noted"] = skipped
    if getattr(mdl, "floor", None):
        f = mdl.floor["middle"]
        out["floor"] = dict(studs=[round(v / 20.0, 1) for v in f["h"]],
                            read="the line of the model's top as it stands now, along its middle, a stud a place "
                                 "from the low end of its long axis, in studs above what it stands on: the floor "
                                 "under a body built on it (describe_model(like=\"car\") sets the body's line "
                                 "against it)")
        if mdl.floor.get("parts"):
            out["floor"]["noted_on_parts"] = int(mdl.floor["parts"])
        if again and grown:
            out["floor"]["kept"] = (f"the line stays the one noted on {int(has['parts'])} parts: the model has {n_now} "
                                    f"now, and what was built since stands on it. room(keep=\"floor\") takes the "
                                    f"line anew, of the model as it stands")
    out["rev"] = s.rev
    out["says"] = ("noted in the model (saved with it): room() takes each of these through this travel again and "
                   "names what has come to stand in its way; cover(), add_part and attach say when a part laid "
                   "there is in the room of one. Noted once, on the mechanism before its body goes on - a motion "
                   "built later (a door on its hinge) is noted by room(keep=True) again")
    try:
        # (kept for the next process; what was noted now has just been to its ends with contacts looked at -
        # travel() stops at the first - and is free through all of it)
        sws = swept(s, model, budget=max(20.0, t_end - time.time()), farm=True)
        mem = _members(s, model, sws)
        for sw in sws:
            if not sw.with_ and not sw.error and sw.key in new and sw.key in mem:
                sw.sig = mem[sw.key]
        _save(s, model)
        wh = _wheels(s, sws, model)
        if wh:
            out["wheels"] = [dict(tyre=w["tyre"], comes_up_studs=w["comes_up_studs"], moved_by=w["moved_by"]) for w in wh]
            out.update(_wheels_say(wh))
    except Exception:
        pass
    return out


def _members(s, model, sws) -> dict:
    """For each noted motion followed by itself: the ids of all parts that are one rigid piece with one of its
    moving pieces in the model as it is now. {} where the mechanism cannot be built."""
    from . import motion
    try:
        mech, insts, owners, _, _ = motion.build(s, model)
    except Exception:
        return {}
    body_k = {k: mech.body_of(k) for k in mech.parts}
    at, in_body = {}, {}
    for k, b in body_k.items():
        at.setdefault((owners[k], insts[k].part), []).append(k)
        in_body.setdefault(b, set()).add(owners[k])
    out = {}
    for sw in sws:
        if sw.error or sw.with_:
            continue
        bodies = set()
        for (o, part, _), M0 in zip(sw.ids, sw.base):
            for k in at.get((o, part), []):
                if np.allclose(np.asarray(insts[k].m, float), M0, atol=2e-3):
                    bodies.add(body_k[k])
        out[sw.key] = frozenset(o for b in bodies for o in in_body.get(b, ()))
    return out


def _wheels(s, sws, model=None) -> list:
    """Each tyre that a noted motion moves: how high it comes over its travel, and the box it goes through."""
    from .style import _surface
    scope = s.doc().scope
    by = {}
    for sw in sws:
        if sw.error:
            continue
        for j, (o, part, _) in enumerate(sw.ids):
            f = s.lib.file(part)
            t = ((f.title if f else "") or "").lower()
            if "tyre" not in t and "tire" not in t:
                continue
            q = _surface(scope, part)
            if not len(q):
                continue
            W = np.einsum("fij,kj->fki", sw.M[:, j, :3, :3], q) + sw.M[:, j, None, :3, 3]
            B = q @ sw.base[j][:3, :3].T + sw.base[j][:3, 3]
            r = by.setdefault(o, dict(lo=B.min(0), hi=B.max(0), top0=float(B[:, 1].min()), bot0=float(B[:, 1].max()),
                                      motions=[], title=t))
            r["lo"] = np.minimum(r["lo"], W.reshape(-1, 3).min(0))
            r["hi"] = np.maximum(r["hi"], W.reshape(-1, 3).max(0))
            if not sw.with_ and _name(sw.rec) not in r["motions"]:
                r["motions"].append(_name(sw.rec))
    rows = []
    for o, r in sorted(by.items()):
        up = r["top0"] - float(r["lo"][1])
        rows.append(dict(tyre=o, moved_by=r["motions"],
                         top_as_it_stands_y=round(r["top0"], 1), comes_up_ldu=round(up, 1),
                         comes_up_studs=round(up / 20.0, 2),
                         goes_through=[[round(float(v), 1) for v in r["lo"]], [round(float(v), 1) for v in r["hi"]]]))
    return rows


def _wheels_say(wh) -> dict:
    """How far the tyres come up, beside the room official cars leave over theirs."""
    from .style import OFFICIAL
    lo, q1, q3, hi = OFFICIAL["car"]["over_the_wheels"]
    most = max(w["comes_up_studs"] for w in wh)
    out = dict(wheels_read="comes_up_studs: how far above where it stands the tyre's top comes over all its noted "
                           "travel (lock and bump together) - what an arch over it has to clear; goes_through: "
                           "the box round every place the tyre is in")
    if most > q3 + 0.25:
        out["wheels_say"] = (f"a tyre comes up {most:g} studs: an arch that clears it stands higher over its tyre "
                             f"than the arches of most official Technic cars do ({lo:g} to {hi:g} studs on 12 of "
                             f"them, half of them {q1:g} to {q3:g}). The body's line over the wheels is set by "
                             f"this travel - a stop under the arm or a spring further out on it leaves the wheel "
                             f"less, and the arch comes down by as much")
    return out


def check(s, model=None, budget=240.0, motions=None, thorough=False) -> dict:
    """Each noted motion through its noted travel in the model as it is now. A motion whose moving pieces are
    as they were when it last went through its travel with contacts looked at, and met nothing, is not driven
    again: its kept poses are set against everything that stands (thorough: every motion is driven)."""
    from . import motion
    recs = rooms(s, model)
    if not recs:
        return dict(noted=0, says="no motion's room is noted in this model: room(keep=True) on the mechanism "
                                  "before its body goes on")
    t_end = time.time() + budget
    insts, owners, _ = _expanded(s, model)
    have = set(owners) | {o.split(".")[0] for o in owners}
    rows, in_room = [], []
    try:
        sws = swept(s, model, budget=max(10.0, 0.5 * budget))
    except Exception:
        sws = []
    alone = {sw.key: sw for sw in sws if not sw.with_}
    mem = {} if thorough else _members(s, model, sws)
    scene = {}

    def stands():
        if not scene:
            from .shape import _Scene
            sc = _Scene(s, None, None, None, model, need_leaf=False)
            pairs = set()
            for c in sc.rep.collisions:
                if c.kind == "collision":
                    pairs |= {(sc.owners[c.a], sc.owners[c.b]), (sc.owners[c.b], sc.owners[c.a])}
            joined = set(pairs)
            for j in sc.rep.joints:
                joined |= {(sc.owners[j.a], sc.owners[j.b]), (sc.owners[j.b], sc.owners[j.a])}
            scene.update(sc=sc, built=pairs, joined=joined, tst=_Tester(s, model, sws))
        return scene
    dirty = False
    for key, rec in recs.items():
        if motions and rec["part"] not in motions and key not in motions:
            continue
        row = dict(motion=_name(rec), what=rec.get("what", ""), unit=_unit_of(rec), noted=_travel_of(rec))
        gone = [x for x in (rec["part"], rec.get("about")) if x and x not in have]
        if gone:
            row["gone"] = (f"{', '.join(gone)} {'is' if len(gone) == 1 else 'are'} no longer in the model: the "
                           f"motion was noted on it. If it was meant to go, room(forget=[\"{rec['part']}\"]) drops "
                           f"the note; if the motion is still there on other parts, room(keep=True) notes it as it "
                           f"is now")
            rows.append(row)
            continue
        if getattr(alone.get(key), "round_only", False):
            # (a wheel on its axle, a shaft: it goes through no room but its own - what stands in that is a
            # collision as the model stands, and check() names it)
            row.update(now="goes on round" if rec["lo"] is None else _travel_of(rec), free=True,
                       turns_in_itself=True)
            rows.append(row)
            continue
        slide = rec["mode"] == "slide"
        sw = alone.get(key)
        if sw is not None and not sw.error and getattr(sw, "sig", None) is not None and mem.get(key) == sw.sig:
            # nothing has been put on what it moves, and nothing of it taken off: where its pieces go is where
            # they went - set against all that stands now
            sn = stands()
            got = _combo_hits(sn["tst"], sn["sc"], sw, set(sw.movers) | sw.owners(), sn["joined"])
            if rec["lo"] is None and rec["hi"] is None:
                row["now"] = "goes on round" if not got else f"meets something from {min(abs(g['from_']) for g in got):g} on"
            else:
                row["now"] = [max([g["from_"] for g in got if g["from_"] < 0], default=rec["lo"]),
                              min([g["from_"] for g in got if g["from_"] > 0], default=rec["hi"])]
            if got:
                row["in_its_room"] = got
                in_room += [g["part"] for g in got] + [g["meets"] for g in got]
            row["free"] = not got
            rows.append(row)
            continue
        now, met = [], []
        for sg, end in ((-1.0, rec["lo"]), (1.0, rec["hi"])):
            if end is None:
                if slide or sg < 0:
                    now.append(None)
                    continue
                end = float(rec.get("round") or 360.0)
            if abs(end) < 1e-6:
                now.append(0.0)
                continue
            if time.time() > t_end:
                row["not_looked_at"] = "the time for one call ran out: room(motions=[...]) takes them one by one"
                now.append(None)
                continue
            try:
                d = motion.drive(s, rec["part"], float(end), about=rec.get("about"), slide=slide, model=model,
                                 stop_at_contact=False, budget=max(8.0, min(60.0, t_end - time.time())))
            except (KeyError, ValueError) as e:
                row["cannot_be_followed"] = str(e.args[0] if e.args else e)[:200]
                break
            if d.get("error") and d.get("rides_in") is not None:
                # the part the motion was noted on is a pin in its holes now - a lamp on its pin changed for
                # another, a shaft with nothing left on it: turning it moves nothing, so it goes through no room
                # but its own. (It was "a noted motion that no longer has its travel", and a must-fix of
                # review(): four tail lights a designer had changed)
                row.update(now="goes on round" if rec["lo"] is None else _travel_of(rec), free=True,
                           turns_in_itself=True,
                           moves_nothing_now=f"{rec['part']} only turns in its holes now, and nothing goes with it: "
                                             f"room(forget=[\"{rec['part']}\"]) drops the note")
                break
            if d.get("error") or d.get("locked"):
                row["cannot_be_followed"] = str(d.get("error") or d.get("locked"))[:240]
                break
            first = None
            for c in d.get("collisions", []) or []:
                met.append(dict(a=c["a"], b=c["b"], from_=c["between"][0], to=c["between"][1]))
                if first is None or abs(c["between"][0]) < abs(first):
                    first = c["between"][0]
            st = d.get("stopped") or {}
            if not d.get("reached"):
                row.setdefault("stops_short", []).append(dict(at=d.get("done"), of=end, why=str(
                    st.get("why") or ("the time ran out" if st.get("time_ran_out") else "it gets no further"))[:200]))
                now.append(d.get("done") if first is None else first)
            else:
                now.append(end if first is None else first)
        if "cannot_be_followed" in row or row.get("turns_in_itself"):
            rows.append(row)
            continue
        if rec["lo"] is None and rec["hi"] is None:
            row["now"] = "goes on round" if not met else f"meets something from {met[0]['from_']:g} on"
        else:
            row["now"] = now
        if met:
            # (which of the two is the one that stands: named first, with what meets it)
            row["in_its_room"] = [dict(part=m["b"], meets=m["a"], from_=m["from_"]) for m in met][:12]
            in_room += [m["b"] for m in met] + [m["a"] for m in met]
        if met or "stops_short" in row:
            row["free"] = False
        elif "not_looked_at" not in row:
            row["free"] = True
            if sw is not None and not sw.error:
                if not mem:
                    mem = _members(s, model, sws)
                if key in mem:
                    sw.sig, dirty = mem[key], True
        # (not gone through in the time, and nothing met as far as it was: neither free nor not)
        rows.append(row)
    if dirty:
        _save(s, model)
    out = dict(noted=len(recs), motions=rows)
    # two motions that move one part, each through its travel with the other at its ends: by the poses kept
    combos = [sw for sw in sws if sw.with_ and (not motions or sw.rec["part"] in motions or sw.key in motions)]
    if combos:
        sn = stands()
        tst, sc, built = sn["tst"], sn["sc"], sn["built"]
        crow = []
        moving_all = set().union(*[sw.owners() for sw in sws if not sw.error]) if sws else set()
        for sw in combos:
            if sw.error:
                crow.append(dict(motion=sw.title(), not_looked_at=sw.error))
                continue
            got = _combo_hits(tst, sc, sw, moving_all, built)
            row = dict(motion=_name(sw.rec), with_=f"{sw.with_['name']} at {sw.with_['at']:g}", free=not got)
            if got:
                row["in_its_room"] = got
                in_room += [g["part"] for g in got]
            crow.append(row)
        out["two_at_once"] = crow
        out["two_at_once_read"] = ("a part that two noted motions move (a front wheel: its steering and its "
                                   "spring) is taken through the one with the other at each of its ends")
    wh = _wheels(s, sws, model)
    if wh:
        out["wheels"] = wh
        out.update(_wheels_say(wh))
    gone = [r for r in rows if r.get("gone")]
    late = [r for r in rows + out.get("two_at_once", []) if r.get("not_looked_at")]
    bad = [r for r in rows if r.get("free") is False or r.get("cannot_be_followed")]
    two = [r for r in out.get("two_at_once", []) if r.get("in_its_room")]
    out["ok"] = not bad and not two and not gone and not late
    says = []
    how = ("`in_its_room` names the parts that stand in the way (the part that stands, the moving part it meets, "
           "from where on the way) - move them out, or note the travel anew (room(keep=\"again\")) if less is "
           "meant now")
    if bad:
        # (the pairs are no motions of their own: a part in the way of one motion is, as a rule, in the way of
        # that motion with another at its end as well)
        says.append(f"{len(bad)} noted motion{'s' if len(bad) != 1 else ''} no longer "
                    f"{'have' if len(bad) != 1 else 'has'} the travel noted"
                    + (f" (and {len(two)} of the pairs taken two at once)" if two else "") + f": {how}")
    elif two:
        says.append(f"each noted motion has its travel when it goes alone; {len(two)} of the pairs taken two at "
                    f"once {'do' if len(two) != 1 else 'does'} not (`two_at_once`: a part that two motions move, "
                    f"the one through its travel with the other at an end): {how}")
    if late:
        says.append(f"{len(late)} not gone through in the time of this call (`not_looked_at`): "
                    f"room(motions=[...]) takes them one by one")
    if gone:
        says.append(f"{len(gone)} noted motion{'s were' if len(gone) != 1 else ' was'} of parts that are no longer "
                    f"in the model (`gone`): forget them if they were meant to go")
    out["says"] = ". ".join(says) if says else ("every noted motion goes through the travel noted for it, and "
                                                "nothing stands in its room")
    return out


def forget(s, which, model=None) -> dict:
    """Drop the notes of the motions named by their driver's id, by their key, or as room() prints them
    ("p2 turned against p1", or its beginning: a designer handed back what it had read, and was told "none
    of these is a noted motion's driver")."""
    recs = rooms(s, model)
    which = [str(w).strip() for w in ([which] if isinstance(which, str) else list(which or []))]
    hit = [k for k, r in recs.items() if r["part"] in which or k in which or
           any(" " in w and _name(r).startswith(w) for w in which)]
    if not hit:
        return dict(forgotten=[], noted=[_name(r) for r in recs.values()],
                    says="none of these is a noted motion: give its driver's id (\"p2\"), or the motion as "
                         "`noted` has it (\"p2 turned against p1\")")
    s._snapshot()
    recs = rooms(s, model)
    names = [_name(recs[k]) for k in hit]
    for k in hit:
        recs.pop(k, None)
    return dict(forgotten=names, in_all=len(recs), rev=s.rev)


def _combo_hits(tst, sc, sw, moving_all, built) -> list:
    """The standing parts that the pieces of `sw` are into at some pose of it."""
    from .document import Instance
    out, seen = [], set()
    zero = min(range(len(sw.q)), key=lambda i: abs(sw.q[i]))
    for j, (o, pname, colr) in enumerate(sw.ids):
        near = [int(k) for k in np.where(sc.solid & (sc.lo0 <= sw.bhi[j] + 0.5).all(1) & (sc.hi0 >= sw.blo[j] - 0.5).all(1))[0]]
        near = [k for k in near if sc.owners[k] not in moving_all and (o, sc.owners[k]) not in built
                and sc.owners[k].split(".")[0] != o.split(".")[0]]
        if not near:
            continue
        for fi in sorted(range(len(sw.q)), key=lambda i: abs(i - zero)):
            it = Instance(pname, colr, sw.M[fi, j], (), 0, 0, False, "part")
            for k in near:
                if (o, sc.owners[k]) in seen:
                    continue
                if not ((sc.lo0[k] <= sw.fhi[fi, j] + 0.5).all() and (sc.hi0[k] >= sw.flo[fi, j] - 0.5).all()):
                    continue
                if sc.col.test(it, sc.insts[k], tst.key(pname), sc.keys[k], delta=INTO) is not None:
                    seen.add((o, sc.owners[k]))
                    out.append(dict(part=sc.owners[k], meets=o, from_=sw.q[fi]))
    return out[:12]


def _n_parts(s, model=None) -> int:
    mname = s._model_name(model) if model else s.main
    return sum(1 for i in s._instances_of(mname)[0] if getattr(i, "role", "part") == "part")


def keep_floor(s, model=None) -> dict:
    """The floor line alone, taken anew of the model as it stands."""
    floor = _line_of_top(s, model)
    if not floor:
        return dict(error="no line of the top could be taken: the model does not stand on wheels along one axis")
    s._snapshot()
    mdl = s.model(model)
    rooms(s, model)
    mdl.floor = dict(floor, parts=_n_parts(s, model))
    return dict(floor=dict(studs=[round(v / 20.0, 1) for v in floor["middle"]["h"]], noted_on_parts=mdl.floor["parts"]),
                rev=s.rev, says="the floor line is the top of the model as it stands now: what is built from here "
                                "on is measured against it (describe_model(like=\"car\"))")


def room(s, model=None, keep_=False, motions=None, part=None, at=None, rot=None, budget=240.0, forget_=None,
         thorough=False) -> dict:
    """The tool: keep (note the motions), forget some, ask of a part not placed, or check."""
    if forget_:
        return forget(s, forget_, model)
    if str(keep_).lower() == "floor":
        return keep_floor(s, model)
    if keep_:
        return keep(s, model, again=(str(keep_).lower() == "again"), budget=budget)
    if part is not None:
        name = s._part_name(part)
        m = np.eye(4)
        if at is not None:
            m[:3, 3] = np.asarray(at, float)
        if rot is not None:
            m[:3, :3] = np.asarray(rot, float).reshape(3, 3)
        if not rooms(s, model):
            return dict(noted=0, says="no motion's room is noted in this model: room(keep=True) first")
        hits = into(s, name, m, model)
        return dict(part=name.removesuffix(".dat"), at=[round(float(v), 1) for v in m[:3, 3]], in_the_room_of=hits,
                    clear=not hits,
                    read="in_the_room_of: the noted motions that come to where this part would lie - the moving "
                         "part it meets and the driver's value there (the nearest to how the model stands)")
    return check(s, model, budget=budget, motions=motions, thorough=thorough)
