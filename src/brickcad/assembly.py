"""Can it be put together? A model can be one piece, free of collisions and standing, and still be impossible
to build: an axle that would have to pass through a wall that is already there, a plate under a roof it cannot
get under. For every part (a placed submodel goes in as one unit), in the order the model was built, this asks
whether it can be brought into place by a straight push - along one of its own joints' axes, or from above,
below or a side - without running through what is already there.

What stands in the way is told by sweeping the part out along each direction against the parts placed before
it. A joint the part slides out of along its own axis (a stud, a pin, an axle, a bar) is no obstacle; one that
lies across the direction holds it. Clips, hinges and balls snap off any way. What cannot be told: parts that
go in by a turn or a tilt, two parts that must go in together, flexible parts - so a finding is something to
look at, with the part and what blocks it named, not a proof."""
from __future__ import annotations

import collections
import math
import time

import numpy as np

DIRECTIONAL = ("stud", "pin", "axle", "bar")          # joints a part slides into along their axis
# How far outside a joint's own radius an overlap still counts as the joint itself while a part slides along
# it. A joint's radius is that of its widest section - 8 for a pin with a collar - so by this alone a collar
# pushed on into a bore passes for the joint: the collar has its own rule (Assembly.collar), by which side of
# it a part sits on.
JOINT_SLACK = 2.0
COLLAR_R = 7.5                                        # a round stretch this wide on a pin or an axle goes into no hole
GROUP_MOST = 40                                       # the most units looked for as one sub-assembly
# How far past the end of its joints a part has to slide before it may turn off another way. It was 6 LDU: a
# brick then needed 10 LDU of headroom to come off its studs and out sideways, and one in a slot a plate
# higher than itself (a battery behind a hatch) counted as shut in. Clear of its studs by a hair is clear.
CLEAR = 1.5
MERGES = 60                                           # the most groups taken as one piece in one search
SIDE_BUILD = 24                                       # parts: a group larger than this, built over three steps or more, keeps them
SNAP = ("clip", "hinge", "ball")                      # joints that snap on or off any way
SNAP_LEN = 12.0                                       # LDU over which a snapped partner is not an obstacle


def _name_dir(v) -> str:
    k = int(np.argmax(np.abs(v)))
    if abs(v[k]) > 0.98:
        return ("up" if v[1] < 0 else "down") if k == 1 else ("+" if v[k] > 0 else "-") + "xyz"[k]
    return "along [" + ", ".join(f"{x:.2f}" for x in v) + "]"



def _meets(lo: np.ndarray, hi: np.ndarray, top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    """(lo <= top).all(1) & (hi >= bottom).all(1) for boxes lo, hi (n, 3), a coordinate at a time (the same
    answers: numpy's all() along a row of three costs far more than three comparisons of whole columns)."""
    return ((lo[:, 0] <= top[0]) & (lo[:, 1] <= top[1]) & (lo[:, 2] <= top[2])
            & (hi[:, 0] >= bottom[0]) & (hi[:, 1] >= bottom[1]) & (hi[:, 2] >= bottom[2]))

class Assembly:
    def __init__(self, s, model=None, dissolve=()):
        """dissolve: ids of placed submodels to take part by part (each of their own parts a unit) instead of
        as one piece."""
        self.s = s
        self.dissolve = set(dissolve)
        self.mname = s._model_name(model) if model else s.main
        self.insts, self.owners = s._instances_of(self.mname)
        self.scope = s.doc().scope
        from .collide import Collider
        self.col = Collider(lambda ins: self.scope.flat(ins.part), s.an.cache)
        self.keys = [s.an._key(self.scope, i.part) for i in self.insts]
        self.lo, self.hi = self.col.aabbs(self.insts, self.keys)
        # (chains and treads are loops of links put on last and bent to fit: no straight push tells anything
        # about them, and they are in nobody's way)
        self.solid = np.array([i.role == "part" for i in self.insts])
        self.rep = s._report(self.mname)[2]                # (the same parts in the same order: kept with the document)
        self.pressed = []                                 # pairs taken as one unit: [(kept id, merged id)]
        unit = lambda o: o.split(".")[0] if o.split(".")[0] not in self.dissolve else ".".join(o.split(".")[:2])
        self._units([unit(o) for o in self.owners])
        # two parts neither of which can leave the other either way along the joint they share, with nothing
        # else there: they were pressed together and go in as one (a turntable's two halves)
        alias = self.alias = {}
        self._unit_of = unit
        find = self._find
        two = np.zeros(len(self.order), bool)
        # (each pair's verdict hangs on nothing but the two units' own parts where they stand and the way tried:
        # kept with the session, plan_steps' two dozen assemblies of one model - its steps rewritten in between,
        # its parts reordered - ask each pair once. 6,000 pairs a time on a 2,900-part site, round 33)
        memo_ = s.__dict__.setdefault("_pressed_memo", {})
        if len(memo_) > 200000:
            memo_.clear()
        sig_ = {}
        known_ = collections.defaultdict(list)
        for k_, q_ in self.known:
            known_[k_].append(q_)
            known_[q_].append(k_)
        for (a, b), kinds in list(self.joints.items()):
            if a not in self.gid or b not in self.gid or self.gid[a] >= self.gid[b] or find(a) == find(b):
                continue                          # (a chain's link or a hose is no unit here)
            axes = [ax for k, ax, _ in kinds if k in DIRECTIONAL and ax is not None]
            if not axes:
                continue
            key_ = self._pair_key(a, b, axes[0], sig_, known_)
            locked = memo_.get(key_)
            if locked is None:
                two[:] = False
                two[self.gid[b]] = True
                locked = True
                for v in (axes[0], -axes[0]):
                    ok, why = self.way_out(a, v, two)
                    if ok or why.get("blocked_by") != b:
                        locked = False
                        break
                memo_[key_] = locked
            if locked:
                alias[find(b)] = find(a)
                self.pressed.append((find(a), b))
        if alias:
            self._units([find(unit(o)) for o in self.owners])
        # how the units stand before any group is taken as one piece (a pressed pair is one unit from the start)
        self.alias0, self.pressed0, self.units0 = dict(self.alias), list(self.pressed), list(self.order)
        self.groups = []

    def _pair_key(self, a, b, ax, sig, known) -> tuple:
        """All that way_out(a, +-ax, with b alone present) hangs on: each unit's parts (name, role, where they
        stand), the way, the joints between the two (with the cylinders the sliding ones lie in, the collars),
        and which of their parts touch already (collisions reported elsewhere: no obstacle). Parts by their place
        in their unit: the same pair in a model whose parts were reordered is the same key."""
        for u in (a, b):
            if u not in sig:
                ks = self.members[u]
                sig[u] = ({k: i for i, k in enumerate(ks)},
                          (tuple(self.insts[k].part for k in ks), tuple(self.insts[k].role for k in ks),
                           np.stack([np.asarray(self.insts[k].m, float) for k in ks]).tobytes() if ks else b""))
        pa, sa = sig[a]
        pb, sb = sig[b]
        pos = lambda k: (0, pa[k]) if k in pa else (1, pb[k]) if k in pb else (2, -1)
        byt = lambda x: b"" if x is None else np.asarray(x, float).tobytes()
        jin = self.jinst.get((a, b), ())
        js = sorted((pos(ia), pos(ib), kd, byt(ax_), e_) for (kd, ax_, e_), (ia, ib) in zip(self.joints.get((a, b), ()), jin))
        rg = sorted((pos(i_), pos(j_), byt(p_), byt(w_), r_) for i_, j_ in {(min(ia, ib), max(ia, ib)) for ia, ib in jin}
                    for p_, w_, r_ in self.regs.get((i_, j_), ()))
        cs = sorted((byt(w_), ip_, pos(k_), -1 if wr_ is None else wr_, pos(q_))
                    for w_, ip_, k_, wr_, q_ in self.collar.get((a, b), ()))
        kn = tuple(sorted((pa[k], pb[q]) for k in pa for q in known.get(k, ()) if q in pb))
        return sa, sb, byt(ax), kn, tuple(js), tuple(rg), tuple(cs)

    def only(self, units) -> "Assembly":
        """The same model with nothing in it but these units (as they stood before any were grouped): a
        sub-assembly on the table. Shares everything that does not hang on which parts are there."""
        import copy
        B = copy.copy(self)
        keep = set(units)
        f0 = lambda x: B._find(x)
        B.alias, B.pressed, B.groups = dict(self.alias0), list(self.pressed0), []
        if hasattr(B, "knots"):
            del B.knots
        B.solid = self.solid & np.array([f0(self._unit_of(o)) in keep for o in self.owners])
        B._units([f0(self._unit_of(o)) for o in self.owners])
        B.units0 = list(B.order)
        return B

    def _collar_pairs(self) -> list:
        """(pin instance, instance on it, the way that one comes off it, which way round) for every sliding
        joint of a pin or an axle that has a collar between two stretches that go into holes. The collar goes
        through no hole: what sits on one end comes off away from the collar, and the pin leaves it the other
        way. Which way round: None - or, for a plain pin whose collar is not in its middle (a 3-long pin), 0 as
        it is drawn and 1 turned end for end: the two ends are alike, a builder puts it in whichever way
        round lets it in, and a file has it drawn one way or the other without that meaning anything."""
        if hasattr(self, "_cpairs"):
            return self._cpairs
        cdb, spec = self.s.an.cdb, {}

        def collars(part):
            # connector index -> (its origin, its axis, where along the axis each such collar has its middle,
            #                     where the one collar would sit with the pin turned end for end - or None)
            if part not in spec:
                got = {}
                try:
                    for i, c in enumerate(cdb.of(part, self.scope)):
                        if c.kind != "cyl" or not c.male or len(c.secs) < 3:
                            continue
                        wide = [sh == "R" and r >= COLLAR_R for sh, r, ln in c.secs]
                        goes = [not w_ and sh not in ("L_", "_L") for w_, (sh, r, ln) in zip(wide, c.secs)]
                        at, mids = float(c.s0), []
                        for n_, (sh, r, ln) in enumerate(c.secs):
                            if wide[n_] and any(goes[:n_]) and any(goes[n_ + 1:]):
                                mids.append(at + ln / 2)
                            at += ln
                        if mids:
                            other = None
                            plain = all(sh == "R" and 5.5 <= r <= 6.6 for g_, (sh, r, ln) in zip(goes, c.secs) if g_)
                            if len(mids) == 1 and plain:
                                turned = 2 * (float(c.s0) + float(c.total) / 2) - mids[0]
                                other = turned if abs(turned - mids[0]) > 1.0 else None
                            got[i] = (np.asarray(c.origin, float), np.asarray(c.axis, float), mids, other)
                except Exception:
                    pass
                spec[part] = got
            return spec[part]
        out = []
        for j in self.rep.joints:
            if j.kind not in DIRECTIONAL or j.point is None or j.axis is None:
                continue
            ax = np.asarray(j.axis, float)
            ax = ax / max(float(np.linalg.norm(ax)), 1e-9)
            mid = np.asarray(j.point, float) + ax * (float(j.lo) + float(j.hi)) / 2      # the middle of the stretch they share
            for k, ck, q in ((j.a, j.ca, j.b), (j.b, j.cb, j.a)):
                cs = collars(self.insts[k].part).get(ck)
                if cs is None:
                    continue
                M = self.insts[k].m
                u = M[:3, :3] @ cs[1]
                u = u / max(float(np.linalg.norm(u)), 1e-9)
                if abs(float(u @ ax)) < 0.985:
                    continue
                for c_mid, way_round in [(c_, None if cs[3] is None else 0) for c_ in cs[2]] + \
                        ([(cs[3], 1)] if cs[3] is not None else []):
                    pc = M[:3, :3] @ (cs[0] + cs[1] * c_mid) + M[:3, 3]
                    d = float((mid - pc) @ u)
                    if abs(d) > 1.0:
                        out.append((k, q, u * (1.0 if d > 0 else -1.0), way_round))
        self._cpairs = out
        return out

    def holds(self, x, p, v):
        """How unit p keeps unit x from leaving along v by the joints the two share - a sliding joint that lies
        across the way, a collar on the wrong side - or None."""
        kinds = self._kinds(x, p)
        across = [k for k, ax, _ in kinds if k in DIRECTIONAL and ax is not None and abs(float(ax @ v)) < 0.985]
        if across:
            return f"its {across[0]} joint with {p} lies across this way"
        bad = collections.defaultdict(set)
        for w, is_pin, k, way_round, q_ in self.collar.get((x, p), ()):
            if self._moved and (k in self._moved or q_ in self._moved):
                continue
            if float(w @ v) < 0.5:
                if way_round is None:
                    return self._collar_says(p, is_pin)
                bad[(k, is_pin)].add(way_round)       # (a long pin: barred only if barred either way round)
        for (k, is_pin), ways in bad.items():
            if len(ways) == 2:
                return self._collar_says(p, is_pin)
        return None

    def _kinds(self, x, p):
        """The joints between two units - without those of instances posed elsewhere for a moment (a lid
        swung open is joined to nothing it touched when shut)."""
        kinds = self.joints.get((x, p), ())
        if self._moved and kinds:
            mv = self._moved
            kinds = [kd for kd, (ia, ib) in zip(kinds, self.jinst[(x, p)]) if ia not in mv and ib not in mv]
        return kinds

    def posed(self, mats):
        """A context in which some instances stand elsewhere ({instance: 4x4}): a door swung open, an arm turned
        aside. Their joints do not count while it lasts; everything is put back after."""
        import contextlib
        import copy

        @contextlib.contextmanager
        def ctx():
            keep = {k: (self.insts[k], self.lo[k].copy(), self.hi[k].copy()) for k in mats}
            try:
                for k, M in mats.items():
                    mv = copy.copy(self.insts[k])
                    mv.m = np.asarray(M, float)
                    self.insts[k] = mv
                    lo, hi = self.col.aabbs([mv], [self.keys[k]])
                    self.lo[k], self.hi[k] = lo[0], hi[0]
                self._moved = set(mats)
                yield
            finally:
                for k, (ins, lo, hi) in keep.items():
                    self.insts[k] = ins
                    self.lo[k], self.hi[k] = lo, hi
                self._moved = set()
        return ctx()

    @staticmethod
    def _collar_says(p, is_pin):
        return (f"its collar goes through no hole: it comes out of {p} the other way" if is_pin else
                f"the collar of {p} is on this side of it: it comes off {p} the other way")

    def _find(self, x):
        while self.alias.get(x, x) != x:
            x = self.alias[x]
        return x

    def merge(self, groups):
        """Take each group of units as one from here on (its first member names it): parts no straight push
        separates from each other - a hinge's interleaved halves, a wheel snapped on its stand."""
        for g in groups:
            keep = self._find(g[0])
            for x in g[1:]:
                x = self._find(x)
                if x != keep:
                    self.alias[x] = keep
                    self.pressed.append((keep, x))
        self._units([self._find(self._unit_of(o)) for o in self.owners])

    def _units(self, top):
        """Everything that hangs on which instances make up one unit (`top`: the unit each instance is of)."""
        s, rep = self.s, self.rep
        self.top = top
        self.members = collections.defaultdict(list)
        for k, t in enumerate(self.top):
            if self.solid[k]:
                self.members[t].append(k)
        refs = [r for r in s.models[self.mname].refs if r.id in self.members]
        self.order = [r.id for r in refs]
        self.step = {r.id: r.step for r in refs}
        self.what = {r.id: r.name[:-4] if r.name.lower().endswith(".dat") else r.name for r in refs}
        if self.dissolve:
            # a submodel taken part by part: its parts stand where it stood in the order, in its own step
            order = []
            for r in s.models[self.mname].refs:
                if r.id in self.members:
                    order.append(r.id)
                elif r.id in self.dissolve:
                    subs = list(dict.fromkeys(t for t in self.top if t.startswith(r.id + ".") and t in self.members))
                    # its own steps count within the step it stands in (a small fraction on top of that step:
                    # the submodel's own order is one it can be built in - the parts go in in that order, in place)
                    inner = {x.id: x.step for x in s.models[r.name].refs} if r.name in s.models else {}
                    top_ = max(inner.values(), default=0) + 1
                    for t in subs:
                        k0 = self.members[t][0]
                        nm = self.insts[k0].part
                        self.step[t] = r.step + inner.get(t.split(".")[1], 0) / (10.0 * top_)
                        self.what[t] = (nm[:-4] if nm.lower().endswith(".dat") else nm) + f" (in {r.name})"
                    order += subs
            self.order = order
        # steps being tried, not the model's own (_mend_air): they hold through every regrouping. Set on the
        # assembly alone they were gone with the first group the search made - the rest of that search read
        # the model's steps again, and a part moved eight steps on past what bars its way was passed as
        # going in (plan_steps() moved it, assembly_check() then said it could not be put in where it stood)
        for u, st in (getattr(self, "steps_tried", None) or {}).items():
            if u in self.step:
                self.step[u] = st
        # (what each unit was called before any were merged: a merged-away unit keeps its name for the report)
        if not hasattr(self, "names"):
            self.names = {}
        for t_, w_ in self.what.items():
            self.names.setdefault(t_, w_)
        for keep, gone in self.pressed:
            if keep in self.what:
                other = next((r.name for r in s.models[self.mname].refs if r.id == gone), gone)
                self.what[keep] += f" + {gone} ({other[:-4] if other.lower().endswith('.dat') else other}): pressed together, one unit"
        # joints between units: (kind, axis) per pair - and, beside each, the two instances it is between
        self.joints = collections.defaultdict(list)
        self.jinst = collections.defaultdict(list)
        self._moved = set()                              # instances posed elsewhere for a moment (see posed())
        self.regs = collections.defaultdict(list)        # instance pair -> the lines its sliding joints lie on
        top = self.top
        for ja, jb, kind, ax, eng, reg in self._joint_rows():
            a, b = top[ja], top[jb]
            if a == b:
                continue
            self.joints[(a, b)].append((kind, ax, eng))
            self.joints[(b, a)].append((kind, ax, eng))
            self.jinst[(a, b)].append((ja, jb))
            self.jinst[(b, a)].append((ja, jb))
            if reg is not None:
                self.regs[(min(ja, jb), max(ja, jb))].append(reg)
        # collars: (unit that moves, unit it leaves) -> [(the only way it comes off that one, is it the pin,
        #                                                   the pin, which way round the pin is taken - see _collar_pairs)]
        self.collar = collections.defaultdict(list)
        for k, q, w, way_round in self._collar_pairs():
            if not (self.solid[k] and self.solid[q]) or self.top[k] == self.top[q]:
                continue
            self.collar[(self.top[q], self.top[k])].append((w, False, k, way_round, q))
            self.collar[(self.top[k], self.top[q])].append((-w, True, k, way_round, q))
        # (in the order of the joints - a dict, not a set: a set of ids is gone through in another order by each
        # Python process, and assembly_check() named another part holding a pin, tried the ways in another order,
        # each time the same model was looked at again - 8880, round 33)
        self.partners = collections.defaultdict(dict)
        for (a, b) in self.joints:
            self.partners[a][b] = None
        self.known = {(min(c.a, c.b), max(c.a, c.b)) for c in rep.collisions}       # reported elsewhere already
        self.gid = {t: i for i, t in enumerate(self.order)}
        self.inst_gid = np.array([self.gid.get(t, -1) if self.solid[k] else -1 for k, t in enumerate(self.top)])

    def _joint_rows(self) -> list:
        """The model's joints as _units reads them, worked out once - they hang on no unit, and _units is run at
        every group the search makes (285 times, 23 of plan_steps' 72 seconds on a city centre's site of 2,900
        parts, round 33): (instance a, instance b, kind, unit axis or None, engage, the line a sliding joint lies
        on or None), align joints left out. Shared by the copies only() makes."""
        rows = getattr(self, "_jrows", None)
        if rows is None:
            rows = []
            for j in self.rep.joints:
                if j.kind == "align":
                    continue
                ax = None if j.axis is None else np.asarray(j.axis, float) / max(np.linalg.norm(j.axis), 1e-9)
                reg = (np.asarray(j.point, float), ax, float(j.r or 6.0) + JOINT_SLACK) \
                    if j.kind in DIRECTIONAL and ax is not None and j.point is not None else None
                rows.append((j.a, j.b, j.kind, ax, float(j.engage or 0.0), reg))
            self._jrows = rows
        return rows

    def directions(self, g) -> list:
        """Ways to try: along each of the unit's own sliding joints, then straight up, down and to the sides."""
        out = []

        def add(v):
            v = np.asarray(v, float)
            if not any(float(v @ w) > 0.999 for w in out):
                out.append(v)
        for p in self.partners[g]:
            for kind, ax, _ in self.joints[(g, p)]:
                if kind in DIRECTIONAL and ax is not None:
                    add(ax)
                    add(-ax)
        for v in ([0, -1, 0], [0, 1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]):
            add(v)
        return out

    def _hits(self, moved, k, q, w, slide):
        """Does instance k (moved) run into q? Sliding along one of the joints the two share, overlap inside
        that joint's own cylinder is the joint - the stud leaving its tube, the pin its hole - and anything
        outside it is a collision: a brick lifted off its studs is free, one pushed up into the plate above its
        own studs is not."""
        regs = [r for r in self.regs.get((min(k, q), max(k, q)), ()) if abs(float(r[1] @ w)) > 0.985] \
            if slide and not (self._moved and (k in self._moved or q in self._moved)) else []
        if not regs:
            return self.col.test(moved, self.insts[q], self.keys[k], self.keys[q], delta=0.45) is not None
        pts = self.col.test(moved, self.insts[q], self.keys[k], self.keys[q], delta=0.45, max_contacts=4000)
        if pts is None:
            return False
        P = np.asarray(pts, float)
        out = np.ones(len(P), bool)
        for p0, ax, r in regs:
            d = P - p0
            rad = np.linalg.norm(d - np.outer(d @ ax, ax), axis=1)
            out &= rad > r
        return bool(out.any())

    def _sweep(self, ks, start, w, mask, excused, d_from=0.0, slide=False):
        """Move the instances ks from offset `start` on along w: (None, None) when they get clear of everything
        in `mask`, else (unit run into, how far along w). excused(d): group indices that are no obstacle at d."""
        import copy
        ext = max(float(((self.hi[k] - self.lo[k]) * np.abs(w)).sum()) for k in ks)
        stepd = float(np.clip(0.8 * ext, 8.0, 24.0))
        ds = [1.5, 3.0, 5.0, 8.0, 12.0, 16.0, 20.0]
        while ds[-1] < 900.0:
            ds.append(ds[-1] + stepd)
        ds = sorted(set(ds + ([d_from] if d_from > 0 else [])))
        # the boxes anywhere along the way, picked once: a box the moved one meets at some step lies in the box it
        # sweeps from the first step to the last (each coordinate of start + w d runs one way with d, in floats
        # too) - each step then looks among those, not among every part of the model (a 3,000-part review: a
        # third of its time in these box tests)
        o_a, o_b = start + w * ds[0], start + w * ds[-1]
        o_lo, o_hi = np.minimum(o_a, o_b), np.maximum(o_a, o_b)
        # (box against box a coordinate at a time, and each moved part's boxes among those that meet the box
        # round all their sweeps: the very parts in the same order - numpy's all() along rows of three took a
        # fifth of plan_steps' time on a 2,300-part bank; round 34)
        lo_, hi_ = self.lo, self.hi
        up = {k: self.hi[k] + o_hi + 0.5 for k in ks}
        down = {k: self.lo[k] + o_lo - 0.5 for k in ks}
        base = None
        if len(ks) > 1:
            # (a part with no box meets nothing either way: it has no say in the box round them all)
            box_ = [k for k in ks if not (np.isnan(up[k]).any() or np.isnan(down[k]).any())]
            if box_:
                base = np.nonzero(mask & _meets(lo_, hi_, np.max([up[k] for k in box_], 0),
                                                np.min([down[k] for k in box_], 0)))[0]
            else:
                base = np.zeros(0, int)
            blo_, bhi_ = lo_[base], hi_[base]
        along, plo, phi = {}, {}, {}
        for k in ks:
            if base is None:
                along[k] = np.nonzero(mask & _meets(lo_, hi_, up[k], down[k]))[0]
            else:
                along[k] = base[_meets(blo_, bhi_, up[k], down[k])]
            plo[k], phi[k] = lo_[along[k]], hi_[along[k]]
        for d in ds:
            off = start + w * d
            near, ex = False, excused(d)
            for k in ks:
                pool = along[k]
                if not len(pool):
                    continue
                a0, a1 = self.lo[k] + off, self.hi[k] + off
                cand = pool[_meets(plo[k], phi[k], a1 + 0.5, a0 - 0.5)]
                if not len(cand):
                    continue
                near = True
                moved = None
                for q in cand:
                    q = int(q)
                    if int(self.inst_gid[q]) in ex or (min(k, q), max(k, q)) in self.known:
                        continue
                    if moved is None:
                        moved = copy.copy(self.insts[k])
                        moved.m = self.insts[k].m.copy()
                        moved.m[:3, 3] = moved.m[:3, 3] + off
                    if self._hits(moved, k, q, w, slide):
                        self.last_meet = (int(k), q)          # (which of its parts meets which: whoever asks)
                        return self.top[q], d
            if not near and d >= 20.0:
                break
        return None, None

    def way_out(self, g, v, present: np.ndarray):
        """Can unit g leave along v past the units marked in `present` (by group index)? It has to slide clear of
        its own joints along v; from there it may go on along v or turn off any of six ways - a pin in a gap two
        studs wide comes out of its hole and is then lifted out, it need not travel on through the model.
        (True, None) or (False, reason). g: a unit, or several that move as one piece (a sub-assembly)."""
        us = (g,) if isinstance(g, str) else tuple(g)
        inside = set(us)
        free_partner, snap_partner = set(), set()
        need = 0.0
        turned = collections.defaultdict(dict)       # a long pin: (pin, is it what moves) -> {way round: who bars it}
        for x in us:
            for p in self.partners[x]:
                if p in inside or self.gid.get(p, -1) < 0 or not present[self.gid[p]]:
                    continue
                how = self.holds(x, p, v)
                if how:
                    return False, dict(held_by=p, how=how, **({"of": x} if len(us) > 1 else {}))
                for w, is_pin, k, way_round, q_ in self.collar.get((x, p), ()):
                    if self._moved and (k in self._moved or q_ in self._moved):
                        continue
                    if way_round is not None and float(w @ v) < 0.5:
                        turned[(k, is_pin)].setdefault(way_round, p)
                kinds = self._kinds(x, p)
                if any(k in DIRECTIONAL for k, _, _ in kinds):
                    # it slides out of this one: only what happens inside the joints' own cylinders is excused
                    need = max([need] + [e for k, _, e in kinds if k in DIRECTIONAL])
                elif any(k not in SNAP for k, _, _ in kinds):
                    free_partner.add(self.gid[p])       # a fit: meshing teeth, a tyre on its rim, glass in a frame
                else:
                    snap_partner.add(self.gid[p])
        for (k, is_pin), bars in turned.items():
            if len(bars) == 2:                        # one part bars it one way round, another the other
                return False, dict(held_by=bars[0], how=self._collar_says(bars[0], is_pin))
        ks = [k for x in us for k in self.members[x]]
        mask = self.solid & (self.inst_gid >= 0)
        mask[mask] = present[self.inst_gid[mask]]
        mask[ks] = False
        if not mask.any():
            return True, None
        stage = need + CLEAR
        ex1 = lambda d: free_partner | (snap_partner if d <= SNAP_LEN else set())
        self.last_meet = None
        hit, at = self._sweep(ks, np.zeros(3), v, mask, ex1, d_from=stage, slide=True)
        if hit is None:
            return True, None
        # which of its own parts meets which part of what stops it (a campus block's ground storey "ran into" a
        # portico's top, and which of its parts did - a door handle - took three probes; round 35)
        meet_ = {}
        if self.last_meet is not None:
            k_, q_ = self.last_meet
            meet_ = dict(its_part=self.owners[k_], meets=self.owners[q_])
        self.stopped_meet = meet_
        if at <= stage + 1e-6:
            return False, dict(blocked_by=hit, after=round(at, 1), **meet_)
        # clear of its seat, but something stands further along: can it turn off from there?
        also = []
        # ... from just clear of its seat, or from further along where there is room to go further (lifted
        # over a sill a plate high before it is drawn out forward)
        for far in [stage] + [need + x for x in (4.5, 8.5, 16.5) if need + x < at - 0.5]:
            start = v * far
            for w in ([0, -1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1], [0, 1, 0]):
                w = np.asarray(w, float)
                if abs(float(w @ v)) > 0.98:
                    continue
                h2, _ = self._sweep(ks, start, w, mask, lambda d: set())
                if h2 is None:
                    self.turned_off = (round(float(far), 1), w)       # (how far along, then which way: for whoever asks)
                    self.stopped_by = (hit, round(float(at), 1))      # (and what stopped it going on straight)
                    return True, None
                if h2 != hit and h2 not in also:
                    also.append(h2)
        # (what stands in the ways it could have turned off bars it as much as what stands straight ahead: a
        # battery lifted off its studs and stopped by the hatch in front of it)
        return False, dict(blocked_by=hit, after=round(at, 1), boxed_in=True, **meet_, **({"also": also} if also else {}))

    def goes_in(self, g, present: np.ndarray):
        """(True, direction) when the unit can be brought in past what is present, else (False, reasons)."""
        why = []
        for v in self.directions(g):
            self.turned_off = None
            ok, r = self.way_out(g, v, present)
            if ok:
                return True, v
            why.append(dict(way=_name_dir(v), **r))
        return False, why


def _row(A, g, why, movable) -> dict:
    row = dict(part=g, what=A.what[g], step=int(A.step[g]))        # (a part of a submodel taken apart: the step that stands in)
    by = []
    for w in why:
        o = w.get("blocked_by") or w.get("held_by")
        if o and o not in by:
            by.append(o)
    for w in why:
        for o in w.get("also", ()):                  # (what bars the ways it could turn off, after what bars it outright)
            if o not in by:
                by.append(o)
    row["in_the_way"] = by[:8]
    row["tried"] = [dict(way=w["way"], **({"runs_into": w["blocked_by"], "after_ldu": w["after"]} if "blocked_by" in w
                                          else {"held": w["how"]})) for w in why[:8]]
    mv = [o for o in by if o in movable]
    if mv:
        # part of something that moves: it may only need turning aside - or not (a gear or a turntable is in
        # the way however it is turned): said, not assumed
        row["or_turn_aside"] = dict(parts=mv, what="these, in its way, can turn or slide (they are part of a mechanism): "
                                                   "where moving one clears the way, this part goes in as it stands - "
                                                   "a gear, an axle or a turntable is in the way however it is turned")
    return row


def _bars(why) -> set:
    """Every unit that barred one of the ways tried: what it ran into or was held by, and what stood in the
    ways it could have turned off."""
    out = set()
    for w in why or ():
        o = w.get("blocked_by") or w.get("held_by")
        if o:
            out.add(o)
        out.update(w.get("also", ()))
    return out


def _knots(A, left, why_of, most=4) -> list:
    """Among the units that will not come out, the small groups held only by each other: every way out of each
    is barred by another of the group and by nothing else that is still there."""
    ids = set(left)
    # (what barred a unit when it was last tried may since have become part of a piece: it is that piece now)
    bars = {u: {A._find(x) for x in _bars(why_of.get(u, []))} - {u} for u in left}
    edges = {u: sorted(bars[u] & ids) for u in left}
    idx, low, st, on, comps, n = {}, {}, [], set(), [], [0]

    def dfs(v0):
        # (iterative: a big model's chain of blockers is deeper than the interpreter's stack)
        work = [(v0, iter(edges.get(v0, [])))]
        idx[v0] = low[v0] = n[0]; n[0] += 1; st.append(v0); on.add(v0)
        while work:
            v, it = work[-1]
            for w in it:
                if w not in idx:
                    idx[w] = low[w] = n[0]; n[0] += 1; st.append(w); on.add(w)
                    work.append((w, iter(edges.get(w, []))))
                    break
                if w in on:
                    low[v] = min(low[v], idx[w])
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[v])
                if low[v] == idx[v]:
                    c = []
                    while True:
                        w = st.pop(); on.discard(w); c.append(w)
                        if w == v:
                            break
                    comps.append(c)
    for u in sorted(ids, key=lambda u_: A.gid[u_]):
        if u not in idx:
            dfs(u)
    comp_of = {u: i for i, c in enumerate(comps) for u in c}
    return [sorted(c, key=lambda u_: A.gid[u_]) for i, c in enumerate(comps)
            if 2 <= len(c) <= most and all(comp_of.get(w) == i for u in c for w in bars[u])]


def _free_way(A, grp, present):
    """A way the units of grp leave as one piece past all that is present, or None."""
    seen = []
    for x in grp:
        for v in A.directions(x):
            if any(float(v @ w) > 0.999 for w in seen):
                continue
            seen.append(v)
            if A.way_out(grp, v, present)[0]:
                return v
    return None


def _free_knots(A, units, why_of, present, dead, n_left):
    """The knots among `units` that do come out as one piece: [(units, way)]. (A knot is told from what bars
    each of its units alone; whether the piece itself gets out is another matter - one that does not is left
    as it is, or it would swallow its neighbours one stall after the other.)"""
    out = []
    for kn in _knots(A, units, why_of):
        key = (frozenset(kn), n_left)
        if key in dead or len(kn) >= n_left:      # (all that is left comes out of nothing: that is no way out)
            continue
        v = _free_way(A, kn, present)
        if v is None:
            dead.add(key)
        else:
            out.append((kn, v))
    return out


def _goes_with(A, u, v, present, most, within=None):
    """What has to go along when unit u leaves along v: every unit one of them is joined to by a joint that
    does not let go that way (a sliding joint across it, a collar on the wrong side). None when that is more
    than `most` units, or one of them is not among `within`."""
    group, todo = {u}, [u]
    while todo:
        x = todo.pop()
        for p in A.partners[x]:
            if p in group or A.gid.get(p, -1) < 0 or not present[A.gid[p]]:
                continue
            if A.holds(x, p, v):
                if len(group) >= most or (within is not None and p not in within):
                    return None
                group.add(p)
                todo.append(p)
    return group


def _sub_assembly(A, left, present, t0, budget, n_all=None, within=None, most=GROUP_MOST, tries=160):
    """Among units none of which comes out alone: a group that comes out as one piece - a sub-assembly, built
    apart and put in whole (a frame of beams pinned crosswise that goes down onto its pins, a wheel on its
    axle). For every unit and way: what has to go along (_goes_with), the smallest such groups first; what the
    group then runs into and is joined to goes along as well. (units, way) or None."""
    n_all = len(left) if n_all is None else n_all
    cands = {}
    for u in reversed(left):
        for v in A.directions(u):
            g = _goes_with(A, u, v, present, most, within)
            if g is None or len(g) < 2 or len(g) >= n_all:
                continue
            cands.setdefault((frozenset(g), tuple(np.round(v, 3))), v)
    # a group that ran into something stays shut in while that stands: it is not pushed again until then
    fail = A.__dict__.setdefault("_gfail", {})

    def push(grp, v):
        key = (frozenset(grp), tuple(np.round(v, 3)))
        z = fail.get(key)
        if z is not None:
            z = A._find(z)
            if z not in grp and A.gid.get(z, -1) >= 0 and present[A.gid[z]]:
                return False, dict(blocked_by=z, again=True)
        ok, why = A.way_out(sorted(grp, key=lambda x: A.gid[x]), v, present)
        if not ok and (why.get("blocked_by") or why.get("held_by")):
            fail[key] = why.get("blocked_by") or why.get("held_by")
        return ok, why
    n_pushed = 0
    for (g, _), v in sorted(cands.items(), key=lambda kv: (len(kv[0][0]), min(A.gid[x] for x in kv[0][0]))):
        grp = set(g)
        for _ in range(4):
            if time.time() - t0 > budget:
                return None
            ok, why = push(grp, v)
            n_pushed += 0 if why and why.get("again") else 1
            if ok:
                return sorted(grp, key=lambda x: A.gid[x]), v
            if n_pushed >= tries:
                return None
            z = why.get("blocked_by") or why.get("held_by")
            if z is None or z in grp or not any(z in A.partners[x] for x in grp) or (within is not None and z not in within):
                break                             # (what is in its way is no part of it: not one piece)
            more = _goes_with(A, z, v, present, most, within)
            if more is None or len(grp | more) > most or len(grp | more) >= n_all:
                break
            grp |= more
    return None


def find_order(A, budget: float = 60.0, t0=None, steps: bool = False):
    """An order in which the model can be put together, found by taking it apart: again and again the latest
    unit that can leave past all that is still there is taken out. Where nothing more comes out, groups of
    units are taken as one piece each - small ones held only by each other (a hinge's halves, a steering wheel
    on its stand), then sub-assemblies that come out whole (_sub_assembly) - and the taking apart goes on from
    where it stood. Returns (order to build in, units that never came out, False when the time ran out).

    steps=True keeps to the model's own steps: the units of the last step are taken out first - in any order,
    or as groups of their own - with every earlier step standing, then those of the step before. What will
    not come out while its step is taken out is barred in the order as given: it is noted with what bars it
    and put out of the way. Returns (order, {barred unit: what barred it}, False when the time ran out)."""
    t0 = t0 or time.time()
    out = []                                     # ids, in the order they came out
    gone = set()
    merges = 0
    why_of, barred = {}, {}
    # a unit that could not leave is tried again only when one of the units that barred its ways has left:
    # each way out was stopped by the first thing it met, and while that stands nothing has changed for it
    waits = collections.defaultdict(set)          # unit -> units barred by it
    idle = set()                                  # units tried and barred, none of whose bars has left since
    rounds = sorted(set(A.step.values()), reverse=True) if steps else [None]
    ri = 0
    tried = set()                                 # sets of stuck units already looked at for a group
    dead = set()                                  # knots that did not come out as one piece (and with how much left)
    while ri < len(rounds):
        n = len(A.order)
        # "latest" is by step where the model has steps, then by where the part stands in the file: a part
        # given an early step after it was made (set_step) is an early part, whenever it was added
        left = sorted((u for u in A.order if u not in gone), key=lambda u: (A.step.get(u, 0), A.gid[u]))
        present = np.zeros(n, bool)
        present[[A.gid[u] for u in left]] = True
        cur = left if not steps else [u for u in left if A.step.get(u) == rounds[ri]]
        groups = []                               # [(units that come out as one piece, the way they do)]
        while cur and not groups:
            took = False
            for u in reversed(list(cur)):
                if time.time() - t0 > budget:
                    return list(reversed(out)), (barred if steps else list(left)), False
                if u in idle:
                    continue
                i = A.gid[u]
                present[i] = False
                ok_, why_ = (True, None) if not present.any() else A.goes_in(u, present)
                if ok_:
                    if not steps and merges < MERGES:
                        # this one comes out - but later ones are stuck above it: before the base is pulled from
                        # under a figure, or a wall from beside a frame, those get their chance to come out as
                        # one piece (the order then stays the one it was built in, with a piece put in whole)
                        rk = (A.step.get(u, 0), i)
                        later = [x for x in cur if x in idle and (A.step.get(x, 0), A.gid[x]) > rk]
                        key = frozenset(later)
                        if later and key not in tried:
                            tried.add(key)
                            present[i] = True
                            groups = _free_knots(A, later, why_of, present, dead, len(left))
                            if not groups:
                                got = _sub_assembly(A, later, present, t0, budget, n_all=len(left), tries=24,
                                                    within=set(later))
                                if got is not None:
                                    groups = [got]
                            if groups:
                                break
                            present[i] = False
                    out.append(u)
                    gone.add(u)
                    left.remove(u)
                    if cur is not left:
                        cur.remove(u)
                    idle -= waits.pop(u, set())
                    took = True
                    break                         # and back to the latest: what it shut in comes out next, so
                present[i] = True                 # the order stays as near the one it was built in as can be
                why_of[u] = why_
                bars = _bars(why_)
                if bars:
                    idle.add(u)
                    for b_ in bars:
                        waits[b_].add(u)
            if not took:
                break
        if not cur:
            ri += 1
            continue
        if not groups and merges < MERGES:
            groups = _free_knots(A, cur, why_of, present, dead, len(left))
        if not groups and merges < MERGES:
            got = _sub_assembly(A, cur, present, t0, budget, n_all=len(left), within=set(cur) if steps else None,
                                tries=40 if steps else 10 ** 6)
            if got is not None:
                groups = [got]
        if not groups and steps and merges < MERGES and 2 <= len(cur) < len(left) and time.time() - t0 <= budget:
            # what is left of the step, all of it as one piece: a step that is a sub-assembly (a wheel with its
            # gondolas, put on its stand whole) - the search above looks at the small pieces first and may
            # not get as far as this one
            v_ = _free_way(A, cur, present)
            if v_ is not None:
                groups = [(sorted(cur, key=lambda x: A.gid[x]), v_)]
        if time.time() - t0 > budget:
            return list(reversed(out)), (barred if steps else list(left)), False
        if not groups and merges < MERGES and not steps:
            # the last resort: a small knot that does not come out as it is - taken as one piece all the same
            # (two or three parts that snap into each other in ways no straight push tells; what bars the
            # piece may let it go later). Small: four parts at the most, counting what a piece is made of - or
            # knot would swallow knot until the whole model were one piece "fitted together"
            made_of = collections.Counter(A._find(x) for x in A.units0)
            groups = [(kn, None) for kn in _knots(A, cur, why_of) if sum(made_of[x] for x in kn) <= 4]
        if groups:
            A.merge([g for g, _ in groups])       # (the units that are out already are untouched by this)
            for g, way in groups:
                keep = A._find(g[0])
                for m in g:
                    idle.discard(m)
                    why_of.pop(m, None)
                    if m != keep and m in waits:
                        waits[keep] |= waits.pop(m)   # what waited for one of them waits for the piece
                A.groups.append(dict(keep=keep, way=way))
            A.knots = getattr(A, "knots", []) + [g for g, _ in groups]
            merges += 1
            continue
        if not steps:
            break
        for u in reversed(list(cur)):             # barred as the steps stand: noted, and out of the way
            barred[u] = why_of.get(u) or []
            out.append(u)
            gone.add(u)
            idle.discard(u)
            idle -= waits.pop(u, set())
        ri += 1
    if steps:
        return list(reversed(out)), barred, True
    return list(reversed(out)), [u for u in A.order if u not in gone], True


def _laid_out(A, order, budget, t0, depth=0):
    """The order with every group that goes in as one piece written out as a list in its place: the order the
    group itself is put together in, on its own, before it goes in (a group within it the same way). And what
    was found of each group: (order, [dict(parts, how, way)]) - how: "built apart" when its parts can be put
    together one by one with nothing else there, "fitted together" when no straight push separates them even
    then (a hinge's halves: snapped or fitted together in the hand), "stuck inside" when some come apart on
    the table and others do not (`stuck`: those, `rows`: what shuts each in, `n_stuck`: how many parts)."""
    final = collections.defaultdict(list)
    for x in A.units0:
        final[A._find(x)].append(x)
    ways = {}
    for g in A.groups:
        ways[A._find(g["keep"])] = g["way"]       # (the last way it was taken out as one piece)
    seq, found = [], []
    for u in order:
        mem = final.get(u, [u])
        if len(mem) < 2:
            seq.append(u)
            continue
        way = ways.get(u)
        row = dict(parts=list(mem), how="fitted together",
                   **({"goes_in": _name_dir(-np.asarray(way, float))} if way is not None else {}))
        if depth >= 3 or time.time() - t0 > budget:
            row["how"] = "not looked into"
            seq.append(list(mem))
        else:
            B = A.only(mem)
            o2, st2, done2 = find_order(B, budget, t0)
            if not done2:
                row["how"] = "not looked into"
                seq.append(list(mem))
            elif st2:
                st_set = set(st2)
                pres = np.array([o in st_set for o in B.order])
                rows = []
                for g_ in st2[:6]:
                    pr = pres.copy()
                    pr[B.gid[g_]] = False
                    ok_, why_ = B.goes_in(g_, pr)
                    rows.append(_row(B, g_, why_ if not ok_ else [], set()))
                row.update(how="stuck inside", stuck=[x for x in B.units0 if B._find(x) in st_set],
                           n_stuck=sum(len(B.members[u_]) for u_ in st2), rows=rows)
                seq.append(list(mem))
            elif len(o2) < 2:
                seq.append(list(mem))             # one knot: no straight push parts it
            else:
                sub, inner = _laid_out(B, o2, budget, t0, depth + 1)
                seq.append(sub)
                found += inner
                row["how"] = "built apart"
        found.append(row)
    return seq, found


def _flat(seq) -> list:
    out = []
    for x in seq:
        out += _flat(x) if isinstance(x, list) else [x]
    return out


def _pieces_to_parts(om: list, og: list) -> list | None:
    """For each of the mechanism's instances (owners `om`, motion.build's: a part LDraw gives whole is its
    pieces there, one after another under its id) the index of its part in `og` (the assembly's, one a part);
    None when the two do not line up so."""
    if len(set(og)) != len(og):
        return None
    gi = {o: i for i, o in enumerate(og)}
    out = [gi.get(o) for o in om]
    if any(i is None for i in out) or set(out) != set(range(len(og))) or any(b < a for a, b in zip(out, out[1:])):
        return None
    return out


def _turn_aside(G, s, model, g, present, blockers, cache, t0, budget):
    """Does unit g go in with one of the parts in its way moved out of it? Each blocker that rides on a body of
    a mechanism (a door on its hinge, an arm on its pin) is driven both ways as far as it goes without running
    into anything in the finished model, and g is tried again with it there. dict(part, by, unit, about) for
    the first pose that lets g in - the nearest to how it stands - or None."""
    import math
    from . import motion
    try:
        if "mech" not in cache:
            mech, insts, owners, rep, _ = motion.build(s, model)
            # the mechanism's pieces each to its part here: a part LDraw gives whole (a turntable 3680c01, an
            # actuator) is its pieces there, one by one - 6951's turntable, taken apart so, cost its rover and a
            # figure their turn aside when the two lists had to line up one for one (round 35)
            to_g = _pieces_to_parts(list(owners), list(G.owners))
            if to_g is None:
                cache["mech"] = None                  # (the two do not line up)
            else:
                body_k = {k: mech.body_of(k) for k in mech.parts}
                clash, of_body = motion._clasher(s, mech, insts, owners, rep, body_k)
                from_g = collections.defaultdict(list)
                for k_, g_ in enumerate(to_g):
                    from_g[g_].append(k_)
                cache.update(mech=mech, insts=insts, owners=owners, body_k=body_k, clash=clash, of_body=of_body,
                             tables={}, to_g=to_g, from_g=from_g)
        if cache["mech"] is None:
            return None
    except Exception:
        cache["mech"] = None
        return None
    mech, insts, body_k, clash, of_body = (cache[k] for k in ("mech", "insts", "body_k", "clash", "of_body"))
    to_g, from_g = cache["to_g"], cache["from_g"]
    t_end = t0 + budget

    def part_mats(T):
        # the parts here as the pose T stands them - None where it moves some pieces of a part and not the rest
        out = {}
        for x in T:
            Mx = motion._mat(T[x])
            for k in of_body.get(x, ()):
                gk = to_g[k]
                M_ = Mx @ G.insts[gk].m
                if gk in out and not np.allclose(out[gk], M_, atol=1e-3):
                    return None
                out[gk] = M_
        moved_ = {k for x in T for k in of_body.get(x, ())}
        if any(not set(from_g[gk]) <= moved_ for gk in out):
            return None
        return out

    def poses(bb):
        gb = mech.group_of(bb)
        cands = [d for d in gb.drivers() if bb in (d["a"], d["b"]) and not d.get("ball")] if gb is not None else []
        if not cands:
            return []
        # the joint drive() would take for this body, so that its answer to "how far does it go" is this sweep's
        other = lambda d: d["b"] if d["a"] == bb else d["a"]
        turn = any(d["mode"] == "turn" for d in cands)
        pool = sorted([d for d in cands if (d["mode"] == "turn") == turn], key=lambda d: other(d) not in mech.grounds)
        drv = dict(pool[0], a=bb, b=other(pool[0]))
        if len(gb.col) > 12:
            return []                                 # (a whole gear train or linkage: not a door to open for a moment)
        gf = gb.focus(drv)
        far, stp = (math.radians(120), math.radians(6)) if turn else (80.0, 4.0)
        movers = [k for x in gf.col for k in of_body.get(x, ())]
        who = cache["owners"][of_body[bb][0]]
        got = []
        for sgn in (1.0, -1.0):
            if time.time() > t_end:
                break
            # how far it goes that way before it meets something (its own hinge's stop included)
            try:
                d = motion.drive(s, who, by=sgn * (120.0 if turn else 80.0), slide=not turn, model=model,
                                 budget=max(0.3, min(1.0, t_end - time.time())), samples=12, hang=False)
                lim = abs(float(d.get("done", 0.0))) if not (d.get("error") or d.get("locked")) else 0.0
            except Exception:
                lim = 0.0
            if lim <= 0.0:
                continue
            lim = math.radians(lim) if turn else lim
            frames, _ = gf.sweep(drv, sgn * min(far, lim), stp, deadline=time.time() + 1.0)
            reach = []
            for q, T, _ in frames[1:]:
                if abs(q) > lim + 1e-6 or time.time() > t_end or clash(T, movers):
                    break
                reach.append((q, dict(T), turn, [round(float(v), 3) for v in drv["u"]]))
            got += reach[1::2] + (reach[-1:] if len(reach) % 2 else [])     # every other pose, and the furthest
        return sorted(got, key=lambda x: abs(x[0]))
    mine = set(G.members[g])
    for b in blockers:
        for bb in sorted({body_k.get(k_) for k in G.members.get(b, ()) for k_ in from_g.get(k, ())} - {None}
                         - set(mech.grounds), key=str):
            if time.time() > t_end:
                return None
            if bb not in cache["tables"]:
                try:
                    cache["tables"][bb] = poses(bb)
                except Exception:
                    cache["tables"][bb] = []
            for q, T, turn, axis in cache["tables"][bb]:
                if time.time() > t_end:
                    return None
                mats = part_mats(T)
                if mats is None:
                    continue                          # (a part some of whose pieces it moves, and not the rest)
                if mine & set(mats):
                    break                             # (it rides on that body itself)
                with G.posed(mats):
                    ok, _ = G.goes_in(g, present)
                if ok:
                    return dict(part=b, by=round(math.degrees(q)) if turn else round(float(q), 1),
                                unit="degrees" if turn else "ldu", about=axis)
    return None


_BODY = {"Torso", "Hips", "Leg", "Legs", "Arm", "Arms", "Hand", "Head", "Body", "Mechanical", "Baby", "Skeleton",
         "Robot"}
_LOWER = {"Hips", "Leg", "Legs"}


def _figure_units(A, g) -> list:
    """The units of the minifig that unit g is a part of, in the model's order: its body - the parts titled Minifig
    Hips, Leg, Torso, Arm, Hand, Head ... joined to it and to each other - and what is on the body above the hips
    and held by nothing else (a hat on its head, a tool in its hand, a backpack, a plume on its helmet). What its
    legs and hips stand or sit on is no part of it (a chair 4079 is titled Minifig Chair: it stays in the car).
    [] when g is no part of a figure's body; a placed submodel is taken out whole as it is."""
    words_ = {}

    def word(u):
        if u not in words_:
            ks = A.members.get(u) or []
            w_ = ""
            if len(ks) == 1 and "." not in u:
                try:
                    f_ = A.scope.file(A.insts[ks[0]].part)
                    t_ = " ".join(((f_.title if f_ else "") or "").lstrip("~=_ ").split()).split()
                    if len(t_) > 1 and t_[0] == "Minifig" and t_[1] in _BODY and "Truck" not in t_:
                        w_ = t_[1]
                except Exception:
                    w_ = ""
            words_[u] = w_
        return words_[u]

    if not word(g):
        return []
    adj = collections.defaultdict(set)
    for (a, b) in A.joints:
        if a != b:
            adj[a].add(b)
    body, todo = {g}, [g]
    while todo:
        x = todo.pop()
        for y in adj.get(x, ()):
            if y not in body and word(y):
                body.add(y)
                todo.append(y)
    fig, grew = set(body), True
    while grew:
        grew = False
        for x in list(fig):
            if x in body and word(x) in _LOWER:
                continue
            for y in adj.get(x, ()):
                if y not in fig and adj.get(y, set()) <= fig | {y}:
                    fig.add(y)
                    grew = True
    return sorted(fig, key=lambda u: A.gid.get(u, 0))


def take_out(s, part, model=None, budget: float = 20.0, without=None, A=None, up_too: bool = False) -> dict:
    """Can this part be taken out of the model as it stands - everything else in place - and which way? (A
    battery behind a hatch, a figure in a cockpit, a wheel to be changed: what goes out comes in the same
    way.) By a straight push along one of its joints' axes or up, down or to a side; where something that can
    move bars it, with that swung or slid out of the way. without: parts (or placed submodels) taken to be out
    already - the floors above, when a floor of a building is lifted off."""
    t0 = time.time()
    A = A or Assembly(s, model)
    top = part.split(".")[0]
    g = A._find(top) if top in A.gid or top in A.alias else None
    if g is None or g not in A.gid:
        raise KeyError(f"no part {part!r} in this model")
    fig_ = _figure_units(A, g)
    if len(fig_) > 1:
        # a figure comes out whole: asked of by its torso or its hips, the pilot of a racing car and of a
        # starfighter "did not come out", held by its own legs and arms, and nothing took the figure as one
        # (round 37's trials). Its parts joined to each other, each titled Minifig - what it holds and wears too
        keep_ = A._find(g)
        for u_ in fig_:
            if A._find(u_) != keep_:
                A.alias[A._find(u_)] = keep_
        A._units([A._find(A._unit_of(o)) for o in A.owners])
        g = keep_
    n = len(A.order)
    there = np.ones(n, bool)
    there[A.gid[g]] = False
    gone = []
    for w_ in without or []:
        wg = A._find(str(w_).split(".")[0]) if str(w_).split(".")[0] in A.gid or str(w_).split(".")[0] in A.alias else None
        if wg is None or wg not in A.gid:
            raise KeyError(f"no part {w_!r} in this model (without=)")
        there[A.gid[wg]] = False
        gone.append(wg)
    out = dict(part=g, what=A.what[g])
    if len(fig_) > 1:
        out["figure"] = fig_
        out["what"] = f"a minifig of {len(fig_)} parts ({', '.join(A.names.get(u_, u_) for u_ in fig_[:12])})"
    if gone:
        out["taken_off_first"] = gone
    if "." in part:
        out["note"] = f"{part} is one part of the placed submodel {top}: the whole of {top} is what is taken out here"
    if up_too:
        # what stops it going straight up, when it does not (a floor of a museum lifted a little and slid out
        # sideways: under its portico's roof, which belongs to the building's base - round 32's museum could not
        # tell what to change)
        A.turned_off, A.stopped_by = None, None
        ok_u, r_u = A.way_out(g, np.array([0.0, -1.0, 0.0]), there)
        if ok_u and A.stopped_by:
            out["up_stopped_by"] = dict(runs_into=A.stopped_by[0], after_ldu=A.stopped_by[1],
                                        **(getattr(A, "stopped_meet", None) or {}))
        elif not ok_u:
            out["up_stopped_by"] = {k_: v_ for k_, v_ in dict(
                runs_into=r_u.get("blocked_by"), held_by=r_u.get("held_by"), how=r_u.get("how"),
                after_ldu=r_u.get("after"), its_part=r_u.get("its_part"), meets=r_u.get("meets"),
                also=r_u.get("also")).items() if v_}
    ok, why = A.goes_in(g, there)
    if ok:
        v = np.asarray(why, float)
        bend = getattr(A, "turned_off", None)
        if bend:
            # two moves: clear of its seat (or over what stands before it), then off another way
            far, w = bend
            out.update(comes_out=True, way=[_name_dir(v), _name_dir(w)], first_ldu=far,
                       goes_in=[_name_dir(-w), _name_dir(-v)],
                       says=f"it comes out in two moves with everything else in place: {_name_dir(v)} by {far:g} LDU, then "
                            f"{_name_dir(w)} (and goes in the other way round: {_name_dir(-w)}, then {_name_dir(-v)})")
        else:
            out.update(comes_out=True, way=_name_dir(v), goes_in=_name_dir(-v),
                       says=f"it comes straight out {_name_dir(v)} (and goes in {_name_dir(-v)}) with everything else in place")
        out["seconds"] = round(time.time() - t0, 1)
        return out
    movable = set()
    try:
        from . import motion
        mech, _, owners_m, _, _ = motion.build(s, model)
        for k in mech.parts:
            b = mech.body_of(k)
            if b is not None and b not in mech.grounds:
                movable.add(A._find(owners_m[k].split(".")[0]))
    except Exception:
        pass
    row = _row(A, g, why, movable)
    if row.get("or_turn_aside"):
        got = _turn_aside(A, s, model, g, there, row["or_turn_aside"]["parts"][:3], {}, time.time(), max(3.0, budget / 2))
        if got is not None:
            with_ = f"{got['part']} {'turned' if got['unit'] == 'degrees' else 'slid'} {got['by']} {got['unit']}"
            # which way it then goes
            out.update(comes_out=True, with_turned_aside=got,
                       says=f"barred as the model stands, it comes out with {with_} out of the way (drive('{got['part']}', "
                            f"by={got['by']}, apply=True) poses it so; then ask again for the way)")
            out["barred_as_it_stands_by"] = row["in_the_way"]
            out["seconds"] = round(time.time() - t0, 1)
            return out
    out.update(comes_out=False, in_the_way=row["in_the_way"], tried=row["tried"],
               says="it does not come out by a straight push with everything else in place: " +
                    ", ".join(row["in_the_way"][:4]) + " bar" + ("s" if len(row["in_the_way"]) == 1 else "") + " every way "
                    "(what has to come off first is what was put on after it: assembly_check() gives an order)")
    if row.get("or_turn_aside"):
        out["or_turn_aside"] = row["or_turn_aside"]
    out["seconds"] = round(time.time() - t0, 1)
    return out


def _air_into(out: dict, air: list):
    """What the steps as given put in before anything holds it, into an assembly_check() reply."""
    long_ = [r for r in air if _in_the_air_for_real(r)]
    if long_:
        # (every id of a group, `ids`, where `parts` gives the first eight: a labs floor's builder moved the eight
        # of a group of 45 with set_step and cascaded into "NOT in the order as given" - round 35)
        out["built_in_the_air"] = dict(
            groups=[dict({k: v for k, v in r.items() if k not in ("all_", "own_step", "n_parts") and v is not None},
                         **({"ids": list(r["all_"])} if len(r.get("all_") or []) > len(r["parts"]) else {}))
                    for r in long_[:8]],
            what="by its steps these are drawn in place before anything holds them - two steps or more ahead, or "
                 "one step ahead among other things with nothing under them to lie on (window frames before the "
                 "plate above them): nobody can build that (they would have to be held in the air). plan_steps() "
                 "moves them to the step that ties them in; by hand, move a group with what ties it in "
                 "(set_step(ids + tied_in_by, from_step); `ids`: all of a group's, where `parts` gives its first "
                 "eight) - one moved alone to a later step can be shut out")
    short_ = [r for r in air if r["tied_in_at_step"] is not None and not _in_the_air_for_real(r)]
    if short_:
        out["a_step_ahead_of_what_holds_them"] = len(short_)


def _fitted_in_step(G, units) -> list:
    """Of the units a by-steps look could not put in: the groups that share a step and are kept out by each
    other only - each would go in past everything before it and the rest of its step if the others of its
    group were not there. They are fitted together in the hand and go in as one piece."""
    by_st = collections.defaultdict(list)
    for u in units:
        if u in G.gid:
            by_st[G.step[u]].append(u)
    out = []
    for st_, us in by_st.items():
        if len(us) < 2 or len(us) > 6:
            continue
        ok = True
        for u in us:
            there = np.array([(G.step[o] < st_ or (G.step[o] == st_ and o not in us)) for o in G.order])
            if there.any() and not G.goes_in(u, there)[0]:
                ok = False
                break
        if ok:
            out.append(list(us))
    return out


def _in_the_air_for_real(r) -> bool:
    """A loose group nobody can build as its steps have it: held by nothing for two steps or more, or for one
    step with nothing under it to lie on. (One step ahead and lying on something is how instructions often
    go: the axle is laid in, the next step's beam locks it. And a group that is the whole of the step before
    the one that ties it in is a piece built on the side and then brought in.)"""
    if r["tied_in_at_step"] is None or r.get("lies_inside"):
        return False                                  # (what lies inside a part waits there as long as it must)
    ahead = r["tied_in_at_step"] - r["from_step"]
    # (a piece built on the side is several parts: one part alone in a step of its own, with nothing under
    # it, is a part drawn in the air like any other)
    side_build = bool(r.get("own_step")) and r.get("n_parts", r.get("n", 1)) >= 2      # (a placed sub-assembly is one)
    return ahead >= 2 or (ahead == 1 and r.get("rests_on") is None and not side_build)


def check(s, model=None, budget: float = 60.0, most: int = 20) -> dict:
    """The model against the order it was built in - can every unit be put in past the ones before it? - and,
    where that fails, against any order at all."""
    t0 = t_real = time.time()                         # (t0 is moved on by time that is not the search's)
    A = Assembly(s, model)
    n = len(A.order)
    try:
        air = in_the_air(A.only(A.units0))            # (by the steps as given: what is put in onto nothing)
    except Exception:
        air = []
    by_steps = len(set(A.step.values())) > 1
    movable = set()
    try:
        from . import motion
        mech, _, owners_m, _, _ = motion.build(s, model)
        for k in mech.parts:
            b = mech.body_of(k)
            if b is not None and b not in mech.grounds:
                movable.add(A._find(owners_m[k].split(".")[0]))
    except Exception:
        movable = set()
    blocked, checked = [], 0
    G = A                                             # the model as the given order is looked at
    in_step = []                                      # groups that go in as one piece within their own step
    if by_steps:
        # step by step, the last first: the units of a step come out in some order - or as a piece put together
        # within the step - past all the steps before it (on a copy: the groups made here are this order's own)
        G = A.only(A.units0)
        order1, barred, done1 = find_order(G, budget / 2, t0, steps=True)
        checked = n if done1 else len(order1)
        failed = list(barred.items())
        if G.groups and done1:
            in_step = _laid_out(G, order1, budget, t0)[1]
            for g in in_step:
                if g["how"] == "stuck inside":
                    failed += [(r["part"], None, r) for r in g["rows"]]
            in_step = [g for g in in_step if g["how"] != "stuck inside"]
        failed = [x if len(x) == 3 else (x[0], x[1], None) for x in failed]
        # parts of one step that only each other keep from going in - a worm in its gearbox housing, the two
        # halves of a hinge: fitted together in the hand, as the any-order answer has them (plan_steps() had
        # given such a pair a step of its own, and this check then called that step out of order)
        try:
            for us in _fitted_in_step(G, [x[0] for x in failed if x[2] is None]):
                in_step.append(dict(parts=list(us), how="fitted together"))
                failed = [x for x in failed if x[0] not in us]
        except Exception:
            pass
    else:
        failed = []
        for i, g in enumerate(A.order):
            if time.time() - t0 > budget / 2:
                break
            present = np.zeros(n, bool)
            present[:i] = True
            checked += 1
            if not present.any():
                continue
            ok, why = A.goes_in(g, present)
            if not ok:
                failed.append((g, why, None))
    n_g = len(G.order)
    aside, mech_ = [], {}
    t_aside = 0.0
    for g, why, ready in failed:
        if ready is not None:
            blocked.append(dict(ready, shut_in="within the piece its step puts together"))
            continue
        row = _row(G, g, why, movable)
        row["step"] = int(row["step"]) if float(row["step"]).is_integer() else row["step"]
        if row.get("or_turn_aside") and g in G.gid and t_aside < 3.0 and mech_.get("tried", 0) < 12:
            # (a look, not a search: three seconds at the most, and not taken from the search's own time)
            mech_["tried"] = mech_.get("tried", 0) + 1
            t_in = time.time()
            # barred by something that can move: is it out of the way when swung or slid aside? (with all that
            # the order has there by then: the steps before it, and the rest of its own)
            if by_steps:
                there = np.array([G.step[o] <= G.step[g] and o != g for o in G.order])
            else:
                there = np.zeros(n_g, bool)
                there[:G.gid[g]] = True
            got = _turn_aside(G, s, model, g, there, row["or_turn_aside"]["parts"][:2], mech_, t_in, 3.0 - t_aside)
            t_aside += time.time() - t_in
            t0 += time.time() - t_in
            if got is not None:
                aside.append(dict(part=g, what=row["what"], step=row["step"], with_=got))
                continue
        # the latest moment it still goes in: before which of the parts in its way?
        for first in sorted((G.gid[o] for o in row["in_the_way"] if o in G.gid), reverse=True):
            earlier = np.zeros(n_g, bool)
            earlier[:first] = True
            if by_steps:
                earlier &= np.array([G.step[o] < G.step[G.order[first]] for o in G.order])
            if not earlier.any() or G.goes_in(g, earlier)[0]:
                row["goes_in_if"] = f"it is put in before {G.order[first]}" + (f" (step {G.step[G.order[first]]})" if by_steps else "")
                break
        blocked.append(row)
    given = "by step (the parts of one step in some order, or put together and pushed in as one piece)" if by_steps \
        else "the order the parts were added (or stand in the file)"
    out = dict(says="", units=n, order_looked_at=given, in_that_order=not blocked and checked == n)
    if checked < n:
        out["note"] = (f"stopped at its time budget ({budget:g} s) after {checked} of {n} units: "
                       f"assembly_check(budget=) more seconds")
    if aside:
        out["goes_in_with_something_turned_aside"] = dict(
            what="each of these is barred as the model stands, by a part that can move - and goes in with that part "
                 "swung or slid out of the way (tried: it gets there without running into anything, and the way is "
                 "then free). Say so in the instructions: open it, put the part in, shut it",
            parts=[dict(part=r["part"], what=r["what"], step=r["step"], turn_aside=r["with_"]) for r in aside[:most]],
            **({"more": len(aside) - most} if len(aside) > most else {}))
    if not blocked:
        out["in_that_order"] = checked == n
        out["can_be_put_together"] = checked == n
        out["says"] = ("it can be built in the order as given" +
                       (f" - {len(aside)} part{'s' if len(aside) != 1 else ''} with something swung out of the way first "
                        f"(goes_in_with_something_turned_aside)" if aside else "")) if checked == n else \
            f"not all looked at ({checked} of {n} units) before the time ran out: so far in order"
        if in_step:
            out["put_in_as_one"] = dict(
                groups=[dict(parts=[dict(part=u, what=G.names.get(u, u)) for u in g["parts"]], how=g["how"],
                             **({"goes_in": g["goes_in"]} if "goes_in" in g else {})) for g in in_step[:12]],
                what="within their step these go in as one piece: put together first, then pushed in whole (the "
                     "instructions should say so). `built apart`: the parts go together one by one on the table; "
                     "`fitted together`: no straight push separates them even there - snapped or fitted in the "
                     "hand (a hinge's halves, a wheel on its stand): see that this is so",
                **({"more": len(in_step) - 12} if len(in_step) > 12 else {}))
        _air_into(out, air)
        out["seconds"] = round(time.time() - t_real, 1)
        return out
    # not in that order: is there any order?
    def solve(A_, stepped=False):
        if stepped:
            # step by step - for submodels taken part by part: each part at its submodel's own step, in place
            order_, barred_, done_ = find_order(A_, budget, t0, steps=True)
            stuck_ = list(barred_)
        else:
            order_, stuck_, done_ = find_order(A_, budget, t0)
        seq_, found_ = _laid_out(A_, order_, budget, t0) if A_.groups else (list(order_), [])
        # what is not solved: the parts that never came out, and those shut inside a piece that came out whole
        left_ = sum(len(A_.members[u]) for u in stuck_) + sum(g.get("n_stuck", 0) for g in found_)
        return A_, order_, stuck_, done_, seq_, found_, left_
    A, order, stuck, done, seq, found, n_stuck = solve(A)
    # a placed submodel that cannot go in as one piece: taken part by part it may (built in place - or the file
    # groups what no builder would hold in one hand, a vehicle parked inside its garage). A stuck unit may be
    # a group the search made, and a submodel may be shut inside a piece that came out whole: those count too
    stuck0 = [x for x in A.units0 if A._find(x) in set(stuck)] + [x for g in found for x in g.get("stuck", [])]
    placed = {r.id for r in s.models[A.mname].refs if r.name in s.models}
    whole = [u for u in stuck0 if "." not in u and u in placed]
    if whole and done and time.time() - t0 < budget:
        A2 = Assembly(s, model, dissolve=whole)
        got2 = solve(A2.only(A2.units0), stepped=True)
        if got2[3] and got2[6] and time.time() - t0 < budget:
            got3 = solve(A2)                          # not by its steps: in any order, then
            if not got3[3] or got3[6] < got2[6]:
                got2 = got3
        if not got2[3]:
            # the time ran out with the submodels being tried part by part: what is left is not called stuck
            done = False
            out["note"] = (f"{len(whole)} placed submodels would not go in as one piece each; trying them part by part "
                           f"ran out of time")
        elif got2[6] < n_stuck:
            A, order, stuck, done, seq, found, n_stuck = got2
            out["built_in_place"] = dict(
                parts=[dict(part=u, what=next((r.name for r in s.models[A.mname].refs if r.id == u), u)) for u in whole[:12]],
                what="these placed submodels cannot be pushed in as one piece, but go in part by part: they are "
                     "built in place (or the file groups what a builder would not hold in one hand)")
            blocked = [r for r in blocked if r["part"] not in set(whole)]
    if not done and "note" not in out:
        out["note"] = "the search for another order stopped at its time budget"
    hard = [g for g in found if g["how"] == "stuck inside"]
    found = [g for g in found if g["how"] != "stuck inside"]
    if found:
        out["put_in_as_one"] = dict(
            groups=[dict(parts=[dict(part=u, what=A.names.get(u, u)) for u in g["parts"]], how=g["how"],
                         **({"goes_in": g["goes_in"]} if "goes_in" in g else {})) for g in found[:12]],
            what="none of these goes in alone past the rest, each group goes in as one piece. `built apart`: its "
                 "parts can be put together one by one on the table first (in the order of its list in "
                 "an_order_that_works), and the piece is then pushed in whole. `fitted together`: no straight push "
                 "separates its parts even on the table - they are snapped or fitted together in the hand (a "
                 "hinge's halves, a wheel on its stand): see that this is so",
            **({"more": len(found) - 12} if len(found) > 12 else {}))
        grouped = {u for g in found for u in g["parts"]}
        held_ = {r["part"] for r in blocked if r["part"] in grouped}
        blocked = [r for r in blocked if r["part"] not in grouped]
        if held_ and by_steps:
            # the pieces the given steps put in apart, where they go in as one: what is out of order is that (a
            # city centre's builder read `in_that_order` false with `out_of_order` null - five figures' hips and
            # legs, one leg a step after the rest; round 33)
            apart_ = [g for g in found if held_ & set(g["parts"]) and
                      len({G.step.get(u) for u in g["parts"] if u in G.step}) > 1]
            # (the least of pieces within pieces: a seated figure's hips and legs, not those with its chair)
            apart_ = [g for g in apart_ if not any(set(h["parts"]) < set(g["parts"]) for h in apart_)]
            if apart_:
                out["pieces_put_in_apart"] = dict(
                    what="each of these goes in as one piece, but the steps as given put its parts in apart: "
                         "give them one step (set_step(ids, step)) - plan_steps() does",
                    pieces=[dict(parts=list(g["parts"]), steps=sorted({int(G.step[u]) for u in g["parts"]
                                                                        if u in G.step})) for g in apart_[:12]],
                    **({"more": len(apart_) - 12} if len(apart_) > 12 else {}))
    stuck_set = set(stuck) | {u for g in hard for u in g["parts"]}
    solved = bool(done and not stuck and not hard)
    out["can_be_put_together"] = solved
    late = [r for r in blocked if r["part"] not in stuck_set]
    if late and solved:
        # what each has to come before, by the order found: the first unit after it there that the given order
        # has before it (two parts each barred by the other alone would each be told to go first)
        flat = _flat(seq)
        pos = {u: i for i, u in enumerate(flat)}
        rank = {u: ((G.step.get(u, 0), 0) if by_steps else (0, i)) for i, u in enumerate(G.order)}
        for r in late:
            g = r["part"]
            if g not in pos or g not in rank:
                continue
            w = next((x for x in flat[pos[g] + 1:] if x in rank and rank[x] < rank[g]), None)
            if w is not None:
                r["goes_in_if"] = f"it is put in before {w}" + (f" (step {G.step[w]})" if by_steps else "")
            else:
                r.pop("goes_in_if", None)
                r["goes_in"] = "where it stands in an_order_that_works: what bars it there is put in after it"
    if late:
        out["out_of_order"] = dict(
            what="these cannot be pushed straight into place past what was built before them, but the model can be "
                 "put together in another order: build each before the part named (or set_step it earlier)",
            parts=[{k: v for k, v in r.items() if k != "tried"} for r in late[:most]],
            **({"more": len(late) - most} if len(late) > most else {}))
    if solved:
        # (a list within the list: a group that is put together on its own, in that order, and goes in as one)
        out["an_order_that_works"] = seq if len(seq) <= 400 else seq[:400] + ["..."]
    out["parts_that_cannot_go_in"] = n_stuck if done else 0
    if stuck and not done:
        # out of time, not out of ways: what is left was not looked at, and is not called stuck
        out["not_looked_at"] = dict(units=len(stuck), what=f"the search stopped at its {budget:g} seconds with these "
                                    f"still to be taken out: budget= more seconds looks further")
    elif stuck or hard:
        rows = []
        present = np.array([o in set(stuck) for o in A.order])
        for g in stuck[:most]:
            pr = present.copy()
            pr[A.gid[g]] = False
            ok, why = A.goes_in(g, pr)
            rows.append(_row(A, g, why if not ok else [], movable))
        n_rows = len(stuck)
        for g in hard:
            # a piece that goes in whole, with parts no push gets out of it on the table
            for r in g["rows"]:
                if len(rows) < most:
                    rows.append(dict(r, inside=dict(a_piece_of=len(g["parts"]), that_goes_in_whole=g["parts"][:8])))
            n_rows += len(g["stuck"])
        out["cannot_go_in"] = dict(
            what="in no order can these be pushed straight into place - each is shut in by the others listed (one "
                 "with `inside`: within a piece that itself goes in whole). They go in by a turn or a tilt, or two "
                 "of them together (say so in the instructions), or the model cannot be built as drawn",
            parts=rows, **({"more": n_rows - len(rows)} if n_rows > len(rows) else {}))
    n_late, n_whole = len(late), len(found)
    # (named, where they are few: a cafe's builder read "1 part cannot be put in where it stands" and looked for it
    # - round 35)
    few_ = (": " + ", ".join(f"{r['part']} ({r.get('what')})" for r in late[:3])) if 0 < n_late <= 3 else ""
    what_ = ([f"{n_late} part{'s' if n_late != 1 else ''} cannot be put in where {'they stand' if n_late != 1 else 'it stands'} "
              f"(out_of_order{few_})"] if n_late else []) + \
            ([f"{n_whole} piece{'s' if n_whole != 1 else ''} of several parts go{'es' if n_whole == 1 else ''} in whole, put "
              f"together first (put_in_as_one)"] if n_whole else [])
    n_apart = len((out.get("pieces_put_in_apart") or {}).get("pieces", [])) + \
        int((out.get("pieces_put_in_apart") or {}).get("more", 0))
    if n_apart:
        what_.append(f"{n_apart} of {'them' if n_whole else 'those'} the steps put in apart (pieces_put_in_apart)")
    out["says"] = (
        ("NOT in the order as given: " + " and ".join(what_ or ["the order has to change"]) +
         " - another order works: plan_steps() sets it")
        if solved else
        "not looked at to the end: the time ran out (budget= more seconds)" if not done else
        f"{out['parts_that_cannot_go_in']} parts go in in NO order by straight pushes: see cannot_go_in")
    _air_into(out, air)
    out["seconds"] = round(time.time() - t_real, 1)
    return out


def _mend_air(A, steps: dict, budget: float, t0: float, fresh=None, side=None) -> tuple:
    """Steps in which nothing hangs in the air for long: a group put in place two steps or more before
    anything holds it is moved up to what ties it in, as long as every step can still be built so. A group
    that is a step of its own - a piece built on the side: a wheel, an actuator with its bracket - keeps its
    step, which is moved to just before the one that ties it in (the steps between come one earlier); a group
    that shares its step goes into the step that ties it in. A module of many parts built over steps of its
    own before it is joined to the rest keeps them (`side`, a list, takes a row for each). Returns (steps,
    what was moved, the order by those steps or None when nothing was moved)."""
    later, order = [], None
    steps = dict(steps)
    given_up = set()
    for _ in range(60):                               # (twelve were not enough for a chassis: a second plan moved two more)
        G0 = A.only(A.units0)
        G0.steps_tried = dict(steps)
        G0.step = dict(steps)
        air = [r_ for r_ in in_the_air(G0) if _in_the_air_for_real(r_) and tuple(r_["all_"]) not in given_up]
        if not air or time.time() - t0 > budget * 0.8:
            break
        if fresh is not None:
            # (an assembly the any-order search has grouped units in answers differently by steps: a new one)
            A, fresh = fresh(), None
        r_ = air[0]
        # groups that come to stand on the table on a base of their own (things put in before the baseplate they
        # stand on): all of them at once - one at a time, a campus's 38 baseplates ran plan_steps out of its time
        # three groups in (round 35)
        batch_ = [x for x in air if x.get("on_a_base") and x["tied_in_at_step"] is not None and
                  not (x["n"] > SIDE_BUILD and len({steps[u] for u in x["all_"]}) >= 3)]
        if len(batch_) > 1 and r_ in batch_:
            trial = dict(steps)
            for x in batch_:
                for u in x["all_"]:
                    trial[u] = max(trial[u], x["tied_in_at_step"])
            G2 = A.only(A.units0)
            G2.steps_tried = dict(trial)
            G2.step = dict(trial)
            order2, barred2, done2 = find_order(G2, budget / 4, time.time(), steps=True)
            try:
                left2 = set(barred2) - {u_ for grp_ in _fitted_in_step(G2, list(barred2)) for u_ in grp_}
            except Exception:
                left2 = set(barred2)
            if done2 and not left2:
                for x in batch_:
                    row_ = dict(parts=x["parts"], n=x["n"], was_step=x["from_step"], step=x["tied_in_at_step"],
                                tied_in_by=x["tied_in_by"], on_its_base="it goes in with the base it stands on")
                    if x["n"] >= 6:
                        row_["better_as_a_sub_assembly"] = (
                            f"these {x['n']} parts go in as one piece: make_submodel(ids=[...all of them], name=...) "
                            f"makes them a sub-assembly with steps of its own, and this step then shows one piece "
                            f"going in")
                    later.append(row_)
                steps, order = trial, (G2, order2)
                continue
        mem, tie = set(r_["all_"]), r_["tied_in_at_step"]
        own = {steps[u] for u in mem}
        trial = dict(steps)
        merged = False
        if len(own) == 1 and all(u in mem for u in steps if steps[u] == next(iter(own))) and next(iter(own)) == tie - 1:
            # a step of its own already, right before the one that ties it in - and still in the air (one
            # beam between two levers that come a step later): moving its step "to just before" moves
            # nothing (plan_steps() said moved_later a dozen times, from step 5 to step 5). It goes into the
            # step that ties it in, and the step it leaves empty is closed up
            s0 = tie - 1
            for u in trial:
                if trial[u] >= tie or u in mem:
                    trial[u] = (tie if u in mem else trial[u]) - 1
            to, merged = tie - 1, True
        elif len(own) == 1 and all(u in mem for u in steps if steps[u] == next(iter(own))):
            s0 = next(iter(own))
            for u in trial:
                if trial[u] == s0:
                    trial[u] = tie - 1
                elif s0 < trial[u] < tie:
                    trial[u] = trial[u] - 1
            to = tie - 1
        else:
            if r_["n"] > SIDE_BUILD and len(own) >= 3:
                # half a chassis built over a dozen steps before the beam that joins it to the other half: in
                # the step that ties it in it would be one page of eighty-six parts. It is a module built on
                # the side, as instructions build them - its steps stay, and the reply says so
                given_up.add(tuple(r_["all_"]))
                if side is not None:
                    # (every part of it by its id in the model, as make_submodel(ids=) takes them: the reply gave
                    # the first eight and said "make_submodel(ids=[...all of them])" - a mobile crane's boom of
                    # 42 units could not be made a sub-assembly, round 33)
                    ids_ = [x.id for x in A.s.models[A.mname].refs if G0._find(x.id) in mem]
                    side.append(dict(parts=r_["parts"], n=r_["n"], ids=ids_, steps=[min(own), max(own)],
                                     joined_at_step=tie, tied_in_by=r_["tied_in_by"],
                                     what="built on its own over these steps and joined to the rest at that one: "
                                          "left so. make_submodel(ids=<its ids>, name=...) makes it a "
                                          "sub-assembly with pages of its own"))
                continue
            for u in mem:
                trial[u] = max(trial[u], tie)
            to = tie
        G2 = A.only(A.units0)
        G2.steps_tried = dict(trial)
        G2.step = dict(trial)
        order2, barred2, done2 = find_order(G2, budget / 4, time.time(), steps=True)
        try:
            # (a pair fitted together in the hand within one step is no fault of the move)
            left2 = set(barred2) - {u_ for grp_ in _fitted_in_step(G2, list(barred2)) for u_ in grp_}
        except Exception:
            left2 = set(barred2)
        if not (done2 and not left2):
            # (this one cannot go in with what ties it in: it stays as it is, the others are still looked at)
            given_up.add(tuple(r_["all_"]))
            continue
        row_ = dict(parts=r_["parts"], n=r_["n"], was_step=r_["from_step"], step=to, tied_in_by=r_["tied_in_by"],
                    **({"goes_in_with": "what ties it in: its own step is closed up, the later ones come one earlier"}
                       if merged else {"steps_between": "come one earlier"} if to == tie - 1 else {}))
        if r_["n"] >= 6:
            # (a deck of twenty parts that goes in whole: as one step it is a page nobody can follow)
            row_["better_as_a_sub_assembly"] = (
                f"these {r_['n']} parts go in as one piece: make_submodel(ids=[...all of them], name=...) makes them "
                f"a sub-assembly with steps of its own, and this step then shows one piece going in")
        later.append(row_)
        steps, order = trial, (G2, order2)
    return steps, later, order


def _by_step(step_of, most=120) -> list:
    """The steps as a list a program can walk: [{step, parts}], in order."""
    rows = collections.defaultdict(list)
    for u, st in step_of.items():
        rows[st].append(u)
    key = lambda x: (len(str(x)), str(x))
    out = [dict(step=st, parts=sorted(rows[st], key=key)) for st in sorted(rows)]
    return out if len(out) <= most else out[:most] + [dict(more_steps=len(out) - most)]


def _from_below(A):
    """The order to build in from below, for steps cut anew: each unit after the units it stands on that stand on
    the table, or on what does (a window frame after the course under it), and otherwise as the model has it (its
    steps, then the file). A part hung under another (a lamp under a roof) stands on nothing and waits for
    nothing. -> {unit: rank} to sort by, or None where that is the order as it stands. (The station's ground
    floor, its file begun with a window frame and the fourth course, was cut in that order: 101 parts put in
    before what they stand on.)"""
    import heapq
    units = sorted(A.order, key=lambda u: (A.step.get(u, 0), A.gid[u]))
    LO, HI = np.asarray(A.lo, float), np.asarray(A.hi, float)
    ks, uk = [], []
    for k, t in enumerate(A.top):
        if not A.solid[k]:
            continue
        u = A._find(t) if (t in A.gid or A._find(t) in A.gid) else None
        if u is not None and u in A.gid:
            ks.append(k)
            uk.append(u)
    if len(set(uk)) < 2:
        return None
    ks = np.asarray(ks, int)
    B = 80.0
    cells = lambda k: [(bx, bz) for bx in range(int(np.floor(LO[k, 0] / B)), int(np.floor(HI[k, 0] / B)) + 1)
                       for bz in range(int(np.floor(LO[k, 2] / B)), int(np.floor(HI[k, 2] / B)) + 1)]
    buckets = collections.defaultdict(list)
    for n_, k in enumerate(ks):
        for c_ in cells(k):
            buckets[c_].append(n_)
    on = collections.defaultdict(set)                # unit -> the units it stands on
    for n_, k in enumerate(ks):
        cand = {j for c_ in cells(k) for j in buckets[c_]}
        cand.discard(n_)
        if not cand:
            continue
        c = np.fromiter(cand, int, len(cand))
        js = ks[c]
        ov = (np.minimum(HI[k, 0], HI[js, 0]) - np.maximum(LO[k, 0], LO[js, 0]) >= 2.0) & \
             (np.minimum(HI[k, 2], HI[js, 2]) - np.maximum(LO[k, 2], LO[js, 2]) >= 2.0)
        gap = HI[k, 1] - LO[js, 1]                    # its underside against their tops (+y is down; studs counted in)
        hit = ov & ((np.abs(gap) <= 1.0) | (np.abs(gap - 4.0) <= 1.0))
        for j in c[hit]:
            if uk[j] != uk[n_]:
                on[uk[n_]].add(uk[j])
    if not on:
        return None
    floor = float(HI[ks, 1].max())
    low = collections.defaultdict(lambda: -1e18)
    for n_, k in enumerate(ks):
        low[uk[n_]] = max(low[uk[n_]], float(HI[k, 1]))
    grounded = {u for u in low if low[u] >= floor - 2.5}
    above = collections.defaultdict(set)
    for u, vs in on.items():
        for v in vs:
            above[v].add(u)
    todo = list(grounded)
    while todo:
        v = todo.pop()
        for u in above[v]:
            if u not in grounded:
                grounded.add(u)
                todo.append(u)
    pos = {u: i for i, u in enumerate(units)}
    indeg = dict.fromkeys(units, 0)
    succ = collections.defaultdict(list)
    for u, vs in on.items():
        if u not in indeg:
            continue
        for v in vs:
            if v in grounded and v in indeg:
                succ[v].append(u)
                indeg[u] += 1
    if not any(indeg.values()):
        return None
    heap = [pos[u] for u in units if indeg[u] == 0]
    heapq.heapify(heap)
    out = []
    while heap:
        u = units[heapq.heappop(heap)]
        out.append(u)
        for w in succ[u]:
            indeg[w] -= 1
            if indeg[w] == 0:
                heapq.heappush(heap, pos[w])
    if len(out) < len(units):                         # (a ring - nothing stands on itself; were it so: as they were)
        seen = set(out)
        out += [u for u in units if u not in seen]
    if out == units:
        return None
    return {u: i for i, u in enumerate(out)}


def plan_steps(s, model=None, max_parts: int = 6, apply: bool = True, budget: float = 60.0, keep: bool = True) -> dict:
    """Building steps a model can really be put together in. An order in which every unit can be pushed into
    place is found (the order it was built in, mended where a part would be shut out), and the steps follow it:
    a model that has steps keeps them, each part taking the earliest step of anything that has to come after
    it; one without is cut into steps of at most `max_parts` units. Written into the model unless apply is
    False. What cannot be pushed in in any order goes last and is named."""
    t0 = time.time()
    A = Assembly(s, model)
    n = len(A.order)
    if not n:
        try:
            mn_ = s._model_name(model) if model else s.main
            hd_ = " ".join(s.models[mn_].header or [])
        except Exception:
            hd_ = ""
        if "GENERATED [generator=brickcad flex" in hd_:
            # (a sports day's designer asked for a string of flags' 67 sections in steps and got {} - round 34)
            import re as _re
            pt_ = _re.search(r"\[part=([^\]]+)\]", hd_)
            return dict(units=0, note=(f"{mn_} is a flexible part drawn out of its sections" +
                                       (f" ({pt_.group(1)})" if pt_ else "") +
                                       ": one part in the parts list, put on whole in one step - nothing in it to "
                                       "build in steps (its step is the step of the model that places it)"))
        return dict(units=0, note="nothing to build")
    A0 = A.only(A.units0)                             # (the units as they stand, before the search groups any)
    if keep and len(set(A0.step.values())) > 1:
        # the steps it has: where every one of them can be built as it stands, nothing is to be done
        G = A.only(A.units0)
        order1, barred, done1 = find_order(G, budget / 2, t0, steps=True)
        if done1 and not barred:
            # ... every part can be pushed in - but is each put in onto something? A group drawn in place steps
            # before what holds it (an actuator three steps ahead of the shaft it hangs on) goes to the step that
            # ties it in, where the steps can still be built so
            side_ = []
            steps_m, later, got_ = _mend_air(A, A0.step, budget, t0, side=side_)
            if later:
                A0.step, (G, order1) = steps_m, got_
            nested1, found1 = _laid_out(G, order1, budget, t0) if G.groups else (list(order1), [])
            out = dict(units=n, steps=len(set(A0.step.values())), by_step=_by_step(A0.step), had_steps=True,
                       changed=sum(x["n"] for x in later),
                       moved_earlier=[],
                       order=nested1 if len(nested1) <= 300 else nested1[:300] + ["..."],
                       note="the steps it has can be built as they stand: nothing was changed" if not later else
                            "the steps it has can be built as they stand; parts that were drawn in place before "
                            "anything held them go in with what ties them in (moved_later)")
            if side_:
                out["built_on_the_side"] = side_
            if later:
                out["moved_later"] = later
                if apply:
                    s._snapshot()
                    _write_steps(s, model, A, A0.step, _flat(nested1), later)
                    out["steps"] = len({r.step for r in s.model(model).refs})
                    # (the steps as they were written: with empty ones closed up the numbers have shifted)
                    out["by_step"] = _by_step({r.id: r.step for r in s.model(model).refs})
            if found1:
                out["put_in_as_one"] = dict(
                    groups=[dict(parts=g["parts"], how=g["how"], **({"goes_in": g["goes_in"]} if "goes_in" in g else {}))
                            for g in found1[:12]],
                    what="within their step these go in as one piece: put together first (a list within `order`), "
                         "then pushed in whole - assembly_check() says more")
            if not apply:
                out["dry_run"] = "nothing was changed"
            out["seconds"] = round(time.time() - t0, 1)
            return out
    step0 = dict(A0.step)
    if not (len(set(step0.values())) > 1 and keep):
        # steps cut anew: from below - nothing before what it stands on (find_order takes the latest out first,
        # by step and then by the file: the order from below is given it as the steps)
        try:
            ranks = _from_below(A)
        except Exception:
            ranks = None
        if ranks:
            A.step = ranks                            # (a new table: A0's - the model's own steps - stays as it was)
    order, stuck, done = find_order(A, budget, t0)
    top = order + [u for u in stuck if u not in order]
    nested, found = _laid_out(A, top, budget, t0) if A.groups else (list(top), [])
    seq = _flat(nested)                               # every unit as it stood before any were grouped
    had = len(set(step0.values())) > 1 and keep       # (keep=False: the steps it has are cut anew)
    new = {}
    recut = None
    if had:
        # along the order that works a step number may never fall: each unit takes the least of its own step and
        # of every unit after it (a brick that must go in before the roof takes the roof's step, the rest stay);
        # a group that goes in as one piece is all in one step
        low = None
        for x in reversed(nested):
            mem = _flat([x])
            low = min([step0[u] for u in mem] + ([low] if low is not None else []))
            for u in mem:
                new[u] = low
        sizes, was = collections.Counter(new.values()), collections.Counter(step0.values())
        if len(sizes) < 0.75 * len(was) or max(sizes.values()) > max(2 * max_parts, 12, max(was.values())):
            # that would fold many steps into one (the order found runs across them): the steps are then cut
            # along the order found instead - a new step wherever the next unit comes from another of the old
            # steps, and for every group that goes in as one piece
            recut = dict(steps_kept=len(sizes), of=len(was), biggest=max(sizes.values()))
            new, k, last = {}, 0, None
            for x in nested:
                mem = _flat([x])
                key = ("group", id(x)) if isinstance(x, list) else ("step", step0[x])
                if key != last:
                    k, last = k + 1, key
                for u in mem:
                    new[u] = k
    else:
        k, in_step = 1, 0
        for x in nested:
            mem = _flat([x])
            alone = len(mem) > 1 or len(A0.members[mem[0]]) > 1     # a placed submodel, or a group built apart: a step of its own
            if in_step and (in_step + len(mem) > max_parts or alone):
                k, in_step = k + 1, 0
            for u in mem:
                new[u] = k
            in_step += len(mem)
            if alone:
                k, in_step = k + 1, 0
    # a pressed-together pair goes in as one: the same step for both
    alias = {gone: keep_ for keep_, gone in A.pressed0}
    changed = [u for u in seq if new[u] != step0[u]]
    # why a part was moved: the first part after it in the order found that has an earlier step - with that one
    # in place this one could no longer be pushed in
    pos_ = {u: i for i, u in enumerate(seq)}
    what0 = A0.what

    def shut_out_by(u):
        w = next((x for x in seq[pos_[u] + 1:] if step0[x] < step0[u]), None)
        return dict(part=w, what=what0[w], step=step0[w]) if w is not None else None
    if recut:
        # (the numbers all shift: what counts as moved is what now comes before a unit of an earlier old step)
        changed = [u for u in seq if shut_out_by(u)]
    out = dict(units=n, steps=len(set(new.values())), by_step=_by_step(new),
               had_steps=had or len(set(step0.values())) > 1, changed=len(changed),
               moved_earlier=[dict(part=u, what=what0[u], step=new[u], was=step0[u],
                                   **({"has_to_go_in_before": shut_out_by(u)} if shut_out_by(u) else {}))
                              for u in changed[:40]] if had else None,
               **({"more_moved": len(changed) - 40} if had and len(changed) > 40 else {}),
               order=nested if len(nested) <= 300 else nested[:300] + ["..."])
    if found:
        out["put_in_as_one"] = dict(
            groups=[dict(parts=g["parts"], how=g["how"], **({"goes_in": g["goes_in"]} if "goes_in" in g else {}))
                    for g in found[:12]],
            what="each group is a step of its own: put together on the table (a list within `order`), then pushed "
                 "in as one piece - assembly_check() says more")
    if out["moved_earlier"] is None:
        out.pop("moved_earlier")
    if recut:
        out["steps_cut_anew"] = (f"keeping the old steps would have folded them into {recut['steps_kept']} (of {recut['of']}, "
                                 f"the biggest {recut['biggest']} parts): the order found runs across them, so the steps "
                                 f"follow that order - a new step wherever the old step changes, one for each piece "
                                 f"that goes in whole")
    if not done:
        out["note"] = "the search for an order stopped at its time budget: the rest keep the order they were built in"
    if stuck:
        out["cannot_go_in"] = dict(parts=[dict(part=u, what=A.what.get(u, what0.get(u, u))) for u in stuck[:20]],
                                   what="these could not be pushed into place in any order: they are put last - they go "
                                        "in by a turn or together with a neighbour, or the model wants changing "
                                        "(assembly_check() says what shuts each in)")
    # the order the parts stand in the file is the order found, step by step - also where no step number
    # changes: six parts of one step with the rim listed after the bush that shuts it out stayed as they were
    # ("changed: 0"), and assembly_check(), which reads a model of one step in the file's order, went on
    # saying so
    pos = {u: i for i, u in enumerate(seq)}
    mdl = s.model(model)
    want_ = sorted(mdl.refs, key=lambda r: (new.get(alias.get(r.id, r.id), r.step), pos.get(alias.get(r.id, r.id), 10 ** 9)))
    reorder = [w.id for r, w in zip(mdl.refs, want_) if r is not w] if not stuck else []
    if reorder and not (changed or recut):
        out["file_order"] = dict(parts=len(reorder), what=(
            "no step number changes, but within their steps the parts " + ("now stand" if apply else "would stand") +
            " in the file in the order found (`order`): the order assembly_check() reads when a model is one step"))
    if apply and (changed or recut or reorder):
        s._snapshot()
        for r in mdl.refs:
            u = alias.get(r.id, r.id)
            if u in new:
                r.step = new[u]
        # the file's order follows the steps, each step in the order found
        mdl.refs.sort(key=lambda r: (r.step, pos.get(alias.get(r.id, r.id), 10 ** 9)))
        loops = _loops_after_their_wheels(mdl, A)
        if loops:
            mdl.refs.sort(key=lambda r: (r.step, pos.get(alias.get(r.id, r.id), 10 ** 9)))
            out["steps"] = len({r.step for r in mdl.refs})
            out["by_step"] = _by_step({r.id: r.step for r in mdl.refs})
            out["laid_on_after_their_wheels"] = [dict(part=x, step=next(r.step for r in mdl.refs if r.id == x))
                                                 for x in loops]
        s._doc_cache = None
        # ... and nothing put in long before what holds it: looked at on the steps just written (the same undo
        # step). A piece that is a step of its own keeps it, just before the step that ties it in.
        try:
            if not stuck:
                A2 = Assembly(s, model)
                side_ = []
                steps_m, later, got_ = _mend_air(A2, A2.only(A2.units0).step, budget, t0, side=side_)
                if side_:
                    out["built_on_the_side"] = side_
                if later:
                    _write_steps(s, model, A2, steps_m, _flat(got_[1]), later)
                    # (a step the parts moved into took past max_parts: cut again, where it can be. Steps the
                    # model had and kept are the designer's: cut again only past twelve parts, a page nobody can
                    # follow - a step of five given three moved in was cut in two)
                    cut_ = _recut_full_steps(s, model, max(max_parts, 12) if had else max_parts, later, budget, t0,
                                             whole=[p_ for g in found for p_ in g.get("parts", [])] if found else ())
                    if cut_:
                        out["cut_again"] = cut_
                    out["moved_later"] = later
                    out["steps"] = len({r.step for r in mdl.refs})
                    # (`by_step` was the cut before these went later: p3-p5 listed in step 1 and, two keys on,
                    # as moved to step 4 - the steps as they are in the model now)
                    out["by_step"] = _by_step({r.id: r.step for r in mdl.refs})
        except Exception:
            pass
        out["rev"] = s.rev
    elif not apply:
        out["dry_run"] = "nothing was changed"
    out["seconds"] = round(time.time() - t0, 1)
    return out


def bring_forward_hidden(s, model=None, budget: float = 60.0, lat: float = 30.0, lon: float = 45.0,
                         max_parts: int | None = None) -> dict:
    """Parts the booklet would draw hidden on the page that adds them - put in behind or inside what is built by
    then: small parts under a canopy, figures in a room put in after its roof, tiles under an overhang - each
    moved to a step of its own right after the earliest part it is joined to, where less stands round it (those
    of one step together, a pressed pair together). A move is kept where the part is seen on its new page and
    every step can still be built (the steps are taken apart as find_order does, and nothing more is barred than
    before); the rest stay where they were. Changes the model's steps (renumbered, the file's order following
    them). A part the move would leave held by nothing (put in before what it rests on: a figure set down
    before its floor) goes right after the last part it is joined to that came before it, or stays; those moved
    to one place go in steps of at most `max_parts` (59 tiles and flowers in one step were a page nobody could
    follow). -> {brought_forward: [{part, what, step, was}], still_hidden: {id: step}, seconds}"""
    from .session import instructions
    t0 = time.time()
    mname = s._model_name(model) if model else s.main
    mdl = s.models[mname]
    if not mdl.refs:
        return dict(brought_forward=[], seconds=0.0)

    def hidden_now() -> dict:
        r = instructions(s, None, lat=lat, lon=lon, check_only=True, models={mname})
        out = {}
        for key, ids in (r.get("hidden_by_step") or {}).items():
            m_, n_ = key.rsplit(":", 1)             # (the model's own step: the booklet says it so)
            if m_ == mname:
                for u in ids:
                    out[u] = int(n_)
        return out

    hid = hidden_now()
    if not hid:
        return dict(brought_forward=[], seconds=round(time.time() - t0, 1))
    step0 = {r.id: r.step for r in mdl.refs}
    pos0 = {r.id: i for i, r in enumerate(mdl.refs)}
    insts, owners, rep = s._report(mname, True)
    top = [o.split(".")[0] for o in owners]
    partners = collections.defaultdict(set)
    for j in rep.joints:
        a, b = top[j.a], top[j.b]
        if a != b:
            partners[a].add(b)
            partners[b].add(a)
    moves = {}                                       # id -> the step it goes to (half a step after its holder's)
    # (by where its partners go: a figure's legs follow the plate it stands on to that plate's new step - put
    # half a step after the plate's old one, they were as hidden as before)
    for _ in range(6):
        changed_ = False
        for u, st_u in sorted(hid.items(), key=lambda kv: kv[1]):
            ps = [moves.get(p, step0[p]) for p in partners.get(u, ()) if p in step0]
            if u in step0 and ps and min(ps) < moves.get(u, st_u):
                to_ = math.floor(min(ps)) + 0.5
                if to_ < moves.get(u, st_u):
                    moves[u] = to_
                    changed_ = True
        if not changed_:
            break
    # the other place to try, for a part the earliest one leaves in the air: right after the last part it is
    # joined to that came before it (all it was put onto still comes first)
    alt = {}
    for u, st_u in hid.items():
        before_ = [step0[p] for p in partners.get(u, ()) if p in step0 and step0[p] < st_u]
        if u in moves and before_:
            to_ = math.floor(max(before_)) + 0.5
            if to_ < st_u and to_ != moves[u]:
                alt[u] = to_

    def pairs_of(mv) -> dict:
        # (two parts pressed together go in as one: the other goes with it)
        try:
            A_ = Assembly(s, mname)
            for keep_, gone_ in A_.pressed0:
                for x, y in ((keep_, gone_), (gone_, keep_)):
                    if x in mv and y in step0 and y not in mv:
                        mv[y] = mv[x]
        except Exception:
            pass
        return mv

    titles_: dict = {}

    def is_fig(u) -> bool:
        if u not in titles_:
            try:
                f_ = s.doc().scope.file(next(r.name for r in mdl.refs if r.id == u))
                titles_[u] = " ".join(((f_.title if f_ else "") or "").lstrip("~=_ ").split())
            except Exception:
                titles_[u] = ""
        return titles_[u].startswith("Minifig")

    def figures_of(mv) -> dict:
        # (a figure goes in whole: its legs alone were brought forward from a kiosk's last pages to the page of
        # its floor, and its torso and head stayed under the roof, still hidden - round 32's town square. The
        # figure's parts that come later than the part moved go with it)
        mv = dict(mv)
        for u in list(mv):
            if not is_fig(u):
                continue
            seen_, todo_ = {u}, [u]
            while todo_:
                x = todo_.pop()
                for y in partners.get(x, ()):
                    if y not in seen_ and y in step0 and is_fig(y):
                        seen_.add(y)
                        todo_.append(y)
            for y in seen_:
                if y != u and step0[y] > mv[u] and mv.get(y, step0[y]) > mv[u]:
                    mv[y] = mv[u]
        return mv

    pressed_: list = []

    def whole_of(us) -> list:
        # the parts moved to one place in the pieces that go in whole, each in the order it was built: a figure
        # (its parts joined to each other) and a pressed pair - so that no step of max_parts parts cuts one
        uset, par = set(us), {u: u for u in us}

        def f(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x
        for u in us:
            if is_fig(u):
                for y in partners.get(u, ()):
                    if y in uset and is_fig(y):
                        par[f(y)] = f(u)
        if not pressed_:
            try:
                pressed_.append(list(Assembly(s, mname).pressed0))
            except Exception:
                pressed_.append([])
        for a_, b_ in pressed_[0]:
            if a_ in uset and b_ in uset:
                par[f(b_)] = f(a_)
        grp = collections.defaultdict(list)
        for u in us:
            grp[f(u)].append(u)
        return sorted((sorted(g, key=lambda x: pos0[x]) for g in grp.values()), key=lambda g: pos0[g[0]])

    def write(mv) -> None:
        mv = dict(mv)
        if max_parts and max_parts > 0:
            # those moved to one place go in steps of at most max_parts, in the order they were built - a piece
            # that goes in whole kept in one step (cut by six, a figure's arm went in a step before its hand, and
            # two figures brought forward together had a leg in the step after its hips: assembly_check() then
            # said the plan_steps() just made was not in order - a city centre's site planner, round 33)
            by_to = collections.defaultdict(list)
            for u, v in mv.items():
                by_to[v].append(u)
            for v, us in by_to.items():
                if len(us) > max_parts:
                    k_, n_in = 0, 0
                    for g in whole_of(us):
                        if n_in and n_in + len(g) > max_parts:
                            k_, n_in = k_ + 1, 0
                        for u in g:
                            mv[u] = v + 0.001 * k_
                        n_in += len(g)
        for r in mdl.refs:
            r.step = mv.get(r.id, step0[r.id])
        renum = {v: i + 1 for i, v in enumerate(sorted({r.step for r in mdl.refs}))}
        for r in mdl.refs:
            r.step = renum[r.step]
        mdl.refs.sort(key=lambda r: (r.step, pos0[r.id]))
        s._doc_cache = None

    def barred_now() -> tuple:
        A_ = Assembly(s, mname)
        _, barred_, done_ = find_order(A_.only(A_.units0), budget, time.time(), steps=True)
        # (and what is put in onto nothing by the steps as they stand: a part brought before the part it rests
        # on - "built in the air" by assembly_check - is no better than one barred)
        try:
            air_ = {x for r_ in in_the_air(A_.only(A_.units0)) if _in_the_air_for_real(r_) for x in r_["all_"]}
        except Exception:
            air_ = set()
        return set(barred_) | {("air", x) for x in air_}, {u: _bars(w) for u, w in barred_.items()}, done_

    if not moves:
        return dict(brought_forward=[], still_hidden=hid, seconds=round(time.time() - t0, 1))
    # (an undo step of its own, or the one it is part of: steps written without one were taken back by an undo()
    # together with the change before them)
    s._snapshot()
    write({})
    barred0, _, done0 = barred_now()
    if not done0:
        write({})
        return dict(brought_forward=[], still_hidden=hid, seconds=round(time.time() - t0, 1),
                    note="the steps could not be taken apart in the time given: nothing was moved")
    moves = figures_of(pairs_of(moves))
    tried_alt = set()
    verified = False
    for _ in range(5):
        write(moves)
        barred1, why1, done1 = barred_now()
        more = barred1 - barred0
        if done1 and not more:
            verified = True
            break
        # what the moves bar: the moved parts barred or left in the air, and those that bar a part barred now
        air_more = {x for k_, x in (b for b in more if isinstance(b, tuple))}
        culprits = {u for u in moves if u in more or u in air_more or
                    any(u in why1.get(b, ()) for b in more if not isinstance(b, tuple))}
        if not done1 or not culprits:
            moves = {}
            break
        # a part left in the air tries the later place (after all it was put onto); then it stays
        nxt = {}
        for u, v in moves.items():
            if u not in culprits:
                nxt[u] = v
            elif u in alt and u not in tried_alt:
                nxt[u] = alt[u]
                tried_alt.add(u)
        moves = figures_of(pairs_of(nxt))
        if not moves:
            break
    if moves and not verified:
        # (the moves the fifth round left were written unlooked-at)
        write(moves)
        barred1, _, done1 = barred_now()
        if not done1 or barred1 - barred0:
            moves = {}
    if not moves:
        write({})
        return dict(brought_forward=[], still_hidden=hid, seconds=round(time.time() - t0, 1))
    write(moves)
    hid2 = hidden_now()
    # a part no better seen on its new page goes back (it is inside what holds it: a pin in its beam)
    back = {u for u in moves if u in hid2}
    # ... but a figure goes back whole or not at all: its torso still hidden behind a counter on the page of its
    # floor went back under the roof, its legs stayed (round 32's town square) - whole on the page of its floor it
    # is seen there, in part, and not at all under the roof
    figs_ = [u for u in moves if is_fig(u)]
    done_f: set = set()
    for u in figs_:
        if u in done_f:
            continue
        grp, todo_ = {u}, [u]
        while todo_:
            x = todo_.pop()
            for y in partners.get(x, ()):
                if y not in grp and y in moves and is_fig(y):
                    grp.add(y)
                    todo_.append(y)
        done_f |= grp
        if grp & back and grp - back:
            back -= grp
    if back:
        moves = {u: v for u, v in moves.items() if u not in back}
        write(moves)
        if moves:
            barred2, _, done2 = barred_now()
            if not done2 or barred2 - barred0:
                moves = {}
                write({})
        hid2 = hidden_now()
    names = {r.id: r.name for r in mdl.refs}
    now = {r.id: r.step for r in mdl.refs}

    def layout(st) -> tuple:
        # each part's step-mates and the parts of the steps before its own, as one number each
        by_ = collections.defaultdict(list)
        for u_, k_ in st.items():
            by_[k_].append(u_)
        mates_, before_, acc_ = {}, {}, 0
        for k_ in sorted(by_):
            h_ = 0
            for u_ in by_[k_]:
                h_ ^= hash(u_)
            for u_ in by_[k_]:
                mates_[u_], before_[u_] = h_, acc_
            acc_ ^= h_
        return mates_, before_
    # (a part put half a step before its own into a step of its own, which numbered anew is the step it had - the
    # same parts with it, the same before it - was not moved: a gelato shop's figure's arm and hand were "brought
    # forward" to step 72 from 72 by every plan_steps(), and the merged scene's file never settled - round 34)
    m0_, b0_ = layout(step0)
    m1_, b1_ = layout(now)
    real_ = [u for u in moves if (m0_.get(u), b0_.get(u)) != (m1_.get(u), b1_.get(u))]
    if not real_:
        write({})
        out = dict(brought_forward=[], seconds=round(time.time() - t0, 1))
        if hid:
            out["still_hidden"] = dict(sorted(hid.items())[:40])
        return out
    # (`was`: the step it had, numbered as the steps were before - they are numbered anew after the moves)
    brought = [dict(part=u, what=names[u].removesuffix(".dat"), step=now[u], was=step0[u])
               for u in sorted(real_, key=lambda x: (now[x], x))]
    out = dict(brought_forward=brought[:60], seconds=round(time.time() - t0, 1))
    if len(brought) > 60:
        out["more_brought_forward"] = len(brought) - 60
    if hid2:
        out["still_hidden"] = dict(sorted(hid2.items())[:40])
    return out


def _loops_after_their_wheels(mdl, A) -> list:
    """A loop of links (a tread, a chain) is no unit of the plan - nothing pushes it on, it is laid round its
    wheels - so no plan gives it a step: it kept the number it had, which after a new plan is a step long before
    its wheels. It gets a step of its own right after the last of what it lies on. -> the ids moved."""
    by_ref = collections.defaultdict(list)
    for k, o in enumerate(A.owners):
        by_ref[o.split(".")[0]].append(k)
    moved = []
    for r in list(mdl.refs):
        ks = by_ref.get(r.id, [])
        if not ks or any(A.insts[k].role != "chain" for k in ks):
            continue
        mine = set(ks)
        on = {A.owners[j.b if j.a in mine else j.a].split(".")[0] for j in A.rep.joints if (j.a in mine) != (j.b in mine)}
        step_now = {x.id: x.step for x in mdl.refs}
        after = [step_now[o] for o in on if o in step_now]
        if not after or r.step > max(after):
            continue
        last = max(after)
        for x in mdl.refs:
            if x.step > last:
                x.step += 1
        r.step = last + 1
        moved.append(r.id)
    return moved


def stickers_with_their_parts(s, model=None) -> list:
    """A sticker goes on in the step its part comes in, as a set's instructions show it, right after its part.
    (No plan gives a sticker a step - nothing is pushed in for it - and a step it kept could lie after what
    covers its face: a sign's tile under the floor above, the booklet's picture of it showing nothing.) Steps
    left empty are closed up. -> the stickers moved."""
    mdl = s.model(model)
    st = s.stuck(mdl.name)
    if not st:
        return []
    step_of = {r.id: r.step for r in mdl.refs}
    moved = [r.id for r in mdl.refs if st.get(r.id) in step_of and r.step != step_of[st[r.id]]]
    if not moved:
        return []
    s._snapshot()
    for r in mdl.refs:
        if r.id in st and st[r.id] in step_of:
            r.step = step_of[st[r.id]]
    renum = {x: i + 1 for i, x in enumerate(sorted({r.step for r in mdl.refs}))}
    pos = {r.id: i for i, r in enumerate(mdl.refs)}
    for r in mdl.refs:
        r.step = renum[r.step]
    mdl.refs.sort(key=lambda r: (r.step, pos[st[r.id]] + 0.5 if st.get(r.id) in pos else pos[r.id]))
    s._doc_cache = None
    return moved


def _recut_full_steps(s, model, max_parts: int, later: list, budget: float, t0: float, whole=()) -> list:
    """A step that parts moved into it (moved_later: into the step that ties them in) took past `max_parts`, cut
    again: its units in the file's order - each one moved in put after what ties it in - into steps of at most
    max_parts parts, kept only where every step can still be built and nothing more is left in the air. The
    street block asked for steps of 12 and got steps of 14 and 15: two parts put into a full step with the
    bricks that lock them (round 32). `whole`: units of a piece that goes in as one (a step of its own) - not
    cut. Returns a row for each step looked at."""
    if not later or not max_parts or max_parts <= 0:
        return []
    mdl = s.model(model)
    A = Assembly(s, model)
    alias_ = {gone: keep_ for keep_, gone in A.pressed0}
    un = lambda x: alias_.get(x, x)
    step_of, pos, size = {}, {}, collections.Counter()
    for i, r in enumerate(mdl.refs):
        u = un(r.id)
        step_of.setdefault(u, r.step)
        pos.setdefault(u, i)
        size[u] += 1
    moved_in = {}
    for row in later:
        for p_ in row.get("parts") or []:
            moved_in[un(p_)] = {un(t) for t in row.get("tied_in_by") or []}
    whole = {un(x) for x in whole}
    by = collections.defaultdict(list)
    for u, k in step_of.items():
        by[k].append(u)
    rows = []

    def air(steps_):
        G = A.only(A.units0)
        G.steps_tried = dict(steps_)
        G.step = dict(steps_)
        return {tuple(r_["all_"]) for r_ in in_the_air(G) if _in_the_air_for_real(r_)}, G
    for k in sorted(by, reverse=True):
        us = sorted(by[k], key=pos.get)
        n = sum(size[u] for u in us)
        if n <= max_parts or not any(u in moved_in for u in us):
            continue
        if any(u in whole for u in us):
            rows.append(dict(step=k, parts=n, not_cut="a piece that goes in as one is in it"))
            continue
        if time.time() - t0 > budget:
            rows.append(dict(step=k, parts=n, not_cut="the time budget ran out"))
            continue
        seq = [u for u in us if u not in moved_in]
        for u in [u for u in us if u in moved_in]:
            at = max((seq.index(t) for t in moved_in[u] if t in seq), default=-1) + 1
            seq.insert(at, u)
        chunks, cur, c_n = [], [], 0
        for u in seq:
            if cur and c_n + size[u] > max_parts:
                chunks.append(cur)
                cur, c_n = [], 0
            cur.append(u)
            c_n += size[u]
        if cur:
            chunks.append(cur)
        if len(chunks) < 2:
            continue
        trial = {u: (kk + len(chunks) - 1 if kk > k else kk) for u, kk in step_of.items()}
        for j, ch in enumerate(chunks):
            for u in ch:
                trial[u] = k + j
        air0, _ = air(step_of)
        air1, G = air(trial)
        order2, barred2, done2 = find_order(G, budget / 4, time.time(), steps=True)
        try:
            left2 = set(barred2) - {u_ for grp_ in _fitted_in_step(G, list(barred2)) for u_ in grp_}
        except Exception:
            left2 = set(barred2)
        if air1 - air0 or not done2 or left2:
            rows.append(dict(step=k, parts=n, not_cut=(
                "cut in the order found, a part of it would stand in the air" if air1 - air0 else
                "cut in the order found, a part of it could not be pushed in")))
            continue
        step_of = trial
        rows.append(dict(step=k, parts=n, cut_into=[sum(size[u] for u in ch) for ch in chunks]))
    if any("cut_into" in r_ for r_ in rows):
        renum = {st_: i_ + 1 for i_, st_ in enumerate(sorted(set(step_of.values())))}
        for r in mdl.refs:
            r.step = renum[step_of[un(r.id)]]
        for x in later:
            if x.get("parts"):
                x["step"] = renum[step_of[un(x["parts"][0])]]
        for r_ in rows:
            r_["step"] = renum.get(r_["step"], r_["step"]) if "not_cut" in r_ else r_["step"]
        mdl.refs.sort(key=lambda r: (r.step, pos.get(un(r.id), 10 ** 9)))
        s._doc_cache = None
    return rows


def _write_steps(s, model, A, steps: dict, order: list, later: list):
    """Steps into the model (whole numbers only: a dissolved submodel's parts keep theirs), empty ones closed up,
    the file's order following them; the rows of `later` take the new numbers."""
    mdl = s.model(model)
    alias_ = {gone: keep_ for keep_, gone in A.pressed0}
    pos1 = {u: i for i, u in enumerate(order)}
    for r in mdl.refs:
        u = alias_.get(r.id, r.id)
        if u in steps and float(steps[u]) == int(steps[u]):
            r.step = int(steps[u])
    _loops_after_their_wheels(mdl, A)
    renum = {st_: i_ + 1 for i_, st_ in enumerate(sorted({r.step for r in mdl.refs}))}
    for r in mdl.refs:
        r.step = renum[r.step]
    for x in later:
        x["step"] = renum.get(x["step"], x["step"])
    mdl.refs.sort(key=lambda r: (r.step, pos1.get(alias_.get(r.id, r.id), 10 ** 9)))
    s._doc_cache = None


def in_the_air(A) -> list:
    """By the model's own steps: the parts that are joined to nothing of the piece being built when their step is
    done - an actuator drawn in place three steps before the shaft it hangs on. Each group with the step it
    first stands alone in, the step that ties it in (None: never - the model is in pieces) and what ties it.
    A group tied in within its own step is not listed. Nor is one that lies as low as anything built so far:
    that stands on the table beside the rest until it is tied in (a base's plates before the bricks that lock
    them, a walker's four legs before its body, the two sides of a chassis)."""
    units = sorted(A.order, key=lambda u: (A.step.get(u, 0), A.gid[u]))
    if len(units) < 2:
        return []
    adj = collections.defaultdict(set)
    for (a, b) in A.joints:
        fa, fb = A._find(a), A._find(b)
        if fa != fb and fa in A.gid and fb in A.gid:
            adj[fa].add(fb)
            adj[fb].add(fa)
    steps_ = sorted(set(A.step.get(u, 0) for u in units))
    if len(steps_) < 2:
        return []
    built, base = set(), units[0]
    alone = {}                                       # representative (earliest unit of a loose group) -> first step
    rows = []
    tabled = set()                                   # units of loose groups that stand on the table
    low = collections.defaultdict(lambda: -1e18)     # unit -> its lowest point (+y is down)
    inst_of = collections.defaultdict(list)          # unit -> its solid parts
    for k, t in enumerate(A.top):
        if A.solid[k]:
            u_ = A._find(t) if t in A.gid or A._find(t) in A.gid else None
            if u_ is not None:
                low[u_] = max(low[u_], float(A.hi[k][1]))
                inst_of[u_].append(k)
    LO, HI = np.asarray(A.lo, float), np.asarray(A.hi, float)
    # units that are a base of their own lying on the table - a baseplate, a big plate, at the model's lowest: what
    # is joined to one stands on the table from the step it is joined so (a campus's figure put in at step 5 on a
    # baseplate of step 9 was "tied in" only at step 45, by the plates laid over the seams between the baseplates:
    # plan_steps left 186 parts in the air - round 35)
    bases_ = set()
    try:
        sol_ = [k for k in range(len(A.top)) if A.solid[k]]
        if sol_:
            table_ = float(HI[sol_, 1].max())
            for u_, ks_ in inst_of.items():
                for k in ks_:
                    sz_ = HI[k] - LO[k]
                    if sz_[0] >= 159.0 and sz_[2] >= 159.0 and sz_[1] <= 12.5 and HI[k, 1] >= table_ - 0.5:
                        bases_.add(u_)
                        break
    except Exception:
        bases_ = set()

    def rests_on(c, others):
        """A built unit that the loose group c lies on: under one of its parts, top to underside (a window
        frame on a ledge of plates, a beam laid across two bricks, a brick on smooth tiles). None: nothing is
        under it - it would have to be held in the air."""
        # (the units in the order they were built: with two under it, the same one named every time - taken in the
        # order of a set of their ids, a helicopter's rotor head rested on p54 in one run and on p60 in the next)
        js = np.array([j for v in sorted(others, key=lambda x: A.gid[x]) for j in inst_of[v]], int)
        if not len(js):
            return None
        for u in c:
            for i in inst_of[u]:
                over = (np.minimum(HI[i, 0], HI[js, 0]) - np.maximum(LO[i, 0], LO[js, 0]) >= 2.0) & \
                       (np.minimum(HI[i, 2], HI[js, 2]) - np.maximum(LO[i, 2], LO[js, 2]) >= 2.0)
                gap = HI[i, 1] - LO[js, 1]            # its underside against their tops (studs counted in)
                hit = over & ((np.abs(gap) <= 1.0) | (np.abs(gap - 4.0) <= 1.0))
                if hit.any():
                    return A._find(A.top[int(js[int(np.argmax(hit))])])
        # ... or lies inside one of them: a worm in its gearbox housing, a ball in a cup - it cannot fall out
        mine = [i for u in c for i in inst_of[u]]
        if mine:
            lo_c, hi_c = LO[mine].min(0), HI[mine].max(0)
            holds = ((LO[js] <= lo_c + 1.0).all(1)) & ((HI[js] >= hi_c - 1.0).all(1))
            if holds.any():
                inside.add(min(c, key=lambda x: A.gid[x]))
                return A._find(A.top[int(js[int(np.argmax(holds))])])
        return None
    rest = {}                                        # representative -> what its group lay on when first alone
    inside = set()                                   # representatives of groups that lie inside a built part
    by_step = collections.defaultdict(set)
    for u in units:
        by_step[A.step.get(u, 0)].add(u)
    # (a group that is the whole of one step: a piece built on the side, then brought in)
    own_step = lambda members, st0: by_step.get(st0, set()) == set(members)

    def comps(S):
        seen, out = set(), []
        for u in sorted(S, key=lambda x: A.gid[x]):
            if u in seen:
                continue
            c, todo = {u}, [u]
            while todo:
                x = todo.pop()
                for y in adj[x]:
                    if y in S and y not in c:
                        c.add(y)
                        todo.append(y)
            seen |= c
            out.append(c)
        return out
    for st in steps_:
        new = {u for u in units if A.step.get(u, 0) == st}
        built |= new
        cs = comps(built)
        main = next(c for c in cs if base in c)
        loose_now = {min(c, key=lambda x: A.gid[x]): c for c in cs if c is not main}
        # groups that stood alone and are part of the main piece now: tied in at this step
        for rep, (st0, members) in list(alone.items()):
            if rep in main:
                tie = sorted((u for u in new if u in main and any(y in members for y in adj[u])), key=lambda x: A.gid[x])
                if st0 < st:
                    rows.append(dict(parts=sorted(members, key=lambda x: A.gid[x])[:8], n=len(members), from_step=st0,
                                     tied_in_at_step=st, tied_in_by=tie[:4], all_=sorted(members, key=lambda x: A.gid[x]),
                                     rests_on=rest.get(rep), own_step=own_step(members, st0),
                                     n_parts=sum(len(A.members.get(u_, [u_])) for u_ in members),
                                     **({"lies_inside": rest.get(rep)} if rep in inside else {})))
                del alone[rep]
        floor_now = max((low[u] for u in built), default=-1e18)
        for rep, c in loose_now.items():
            # (a loose group keeps its first step as it grows; two that join each other keep the earlier)
            olds = [(r_, alone.pop(r_)) for r_ in list(alone) if r_ in c]
            if c & tabled or c & bases_ or (max(low[u] for u in c) >= floor_now - 2.5 and not olds):
                # it stands on the table like the rest - and goes on standing there when something lower (a
                # wheel) is built elsewhere. What stood alone before and is joined now to what stood on the
                # table is tied in at this step. (A group joined so to a baseplate made the baseplate and all
                # on it "built in the air" until the base's seam tiles tied it to the first one - 572 parts of
                # a town square, from step 25 to step 142; round 33.) A group in the air that only grows down
                # to the table's height is still in the air: a crane's actuator hung by its bracket, its
                # lower end at the floor, until the crank's shaft went through the bracket.
                for r_, (st0, members) in olds:
                    if st0 < st:
                        tie = sorted((u for u in new if u in c and any(y in members for y in adj[u])),
                                     key=lambda x: A.gid[x])
                        rows.append(dict(parts=sorted(members, key=lambda x: A.gid[x])[:8], n=len(members),
                                         from_step=st0, tied_in_at_step=st, tied_in_by=tie[:4],
                                         all_=sorted(members, key=lambda x: A.gid[x]), rests_on=rest.get(r_),
                                         own_step=own_step(members, st0),
                                         n_parts=sum(len(A.members.get(u_, [u_])) for u_ in members),
                                         **({"on_a_base": True} if c & bases_ else {}),
                                         **({"lies_inside": rest.get(r_)} if r_ in inside else {})))
                tabled.update(c)
                continue
            olds = [o_ for _, o_ in olds]
            st0 = min([o[0] for o in olds] + [st])
            if rep not in alone:
                try:
                    rest[rep] = rests_on(c, built - c)
                except Exception:
                    rest[rep] = None
            alone[rep] = (st0, set(c))
    for rep, (st0, members) in alone.items():
        rows.append(dict(parts=sorted(members, key=lambda x: A.gid[x])[:8], n=len(members), from_step=st0,
                         tied_in_at_step=None, tied_in_by=[], all_=sorted(members, key=lambda x: A.gid[x]),
                         rests_on=rest.get(rep), own_step=own_step(members, st0),
                                     n_parts=sum(len(A.members.get(u_, [u_])) for u_ in members)))
    rows.sort(key=lambda r: (r["from_step"], -r["n"]))
    return rows
