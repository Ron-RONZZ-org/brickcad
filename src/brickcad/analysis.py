"""Whole-model checks: joints, collisions (with joint-region excuses), connected pieces."""
from __future__ import annotations

import collections
import dataclasses
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .collide import DELTA, DEPTHS, Collider, Collision, MeshCache
from .connect import Joint, components, find_joints
from .fits import Kinds, explain, seated

_SEATED = {"tyre", "glass"}     # fits found even when the parts do not touch
from .snap import Connectors


# parts LDraw draws a little into each other where the sets join them, deeper than a file's rounding: a saddle
# or a barding on a horse (0.9 to 2 LDU, in every official castle set with a rider - 6021, 6035, 6074, 6085,
# 10176). Joined to each other, so overlapping, they are "tight"; a horse's rider could not be put on before
# (round 31: a castle's and a fair's designers)
_DRAWN_INTO = ((("4493", "10509"), ("4491", "6125", "2490")),)


def _drawn_into(na: str, nb: str) -> bool:
    na, nb = str(na).lower(), str(nb).lower()
    return any((na.startswith(A) and nb.startswith(B)) or (nb.startswith(A) and na.startswith(B))
               for A, B in _DRAWN_INTO)


# a train bogie plate's pin (4092a / 4092b) goes up through the base's round hole and its end stands out over the
# base's top, into the underside of whatever is laid over the hole: the official files draw it so - 10001, 10183,
# 10194, 10022, 7745, 7750 and 4558 lay a plate, a tile or a figure right over it, each 0.9 LDU into the pin's end.
# Within 1 LDU, and within the pin's end (over the plate, on its axis), it is the pin in the part's underside
_PIN_UP = {"4092a": 18.0, "4092b": 14.0}           # how far the pin's end stands over the plate's origin


def _pin_end_into(ia, ib, hit) -> bool:
    for P, Q in ((ia, ib), (ib, ia)):
        top = _PIN_UP.get(str(P.part).lower().removesuffix(".dat"))
        if top is None or not hit:
            continue
        M = np.asarray(P.m, float)
        loc = (np.asarray(hit, float) - M[:3, 3]) @ M[:3, :3]            # (rotation's inverse: its transpose)
        if np.all((np.hypot(loc[:, 0], loc[:, 2]) <= 7.5) & (loc[:, 1] <= -top + 4.5)):
            return True
    return False


# what a figure wears on its head (hair, hats, helmets): LDraw draws some a little into the head under them and,
# long, onto the shoulders of the torso below - 92081 into the standard head 0.9 LDU deep, in an official cinema
# (10232) as on every figure an agent gave it; 59363 onto the torso. A designer saw "collisions" check() found
# in its own figures that minifig() had not said (round 33): within 1 LDU they are the figure's, not a clash
_HEADWEAR = ("hair", "hat", "cap", "helmet", "headdress", "headgear", "hood", "crown", "bandana", "turban", "beard",
             "visor", "headband", "hairpiece", "wig", "tiara")


# what a figure wears round its neck, between its torso and its head (a backpack, airtanks, a cape, a vest): the
# sets stand the head 2 or 3 LDU up on it, and LDraw draws a cap or hair 0.9 LDU into a backpack's top all the
# same - an official 2150's figure among them. A campus's planner put backpacks on 30 students and tried hair after
# hair on each (round 35)
_NECKWEAR = ("backpack", "airtanks", "air tanks", "cape", "vest", "lifevest", "quiver", "breastplate", "scarf",
             "neckwear", "armour", "armor", "jetpack", "jet pack")


def _fig(title: str) -> str:
    t = str(title).lower().lstrip("~_= ")
    return t if t.startswith("minifig") else ""


def _worn_on_its_figure(ta: str, tb: str, ia, ib) -> bool:
    """Is one of the two what a figure wears on its head, and the other that figure's head or torso - joined to
    it, or standing right under it (its origin a head's height below the headwear's, on its line)?"""
    fa, fb = _fig(ta), _fig(tb)
    if not fa or not fb:
        return False
    for h, t, fh, ft in ((ia, ib, fa, fb), (ib, ia, fb, fa)):
        if not any(w in fh for w in _HEADWEAR) or not ("minifig torso" in ft or "minifig head" in ft):
            continue
        try:
            loc = np.asarray(t.m, float)[:3, :3].T @ (np.asarray(h.m, float)[:3, 3] - np.asarray(t.m, float)[:3, 3])
        except Exception:
            continue
        up = -24.0 if "minifig torso" in ft else 0.0         # (the head's origin is the headwear's)
        if abs(loc[0]) < 3.0 and abs(loc[2]) < 3.0 and abs(loc[1] - up) < 6.0:
            return True
    # (what is worn round the neck, and that figure's head or what is on it: the head's origin 22 to 29 LDU up
    # from the piece's, on its line)
    for h, t, fh, ft in ((ia, ib, fa, fb), (ib, ia, fb, fa)):
        if not any(w in ft for w in _NECKWEAR) or "minifig torso" in ft or \
                not (any(w in fh for w in _HEADWEAR) or "minifig head" in fh):
            continue
        try:
            loc = np.asarray(t.m, float)[:3, :3].T @ (np.asarray(h.m, float)[:3, 3] - np.asarray(t.m, float)[:3, 3])
        except Exception:
            continue
        if abs(loc[0]) < 3.0 and abs(loc[2]) < 3.0 and -31.0 < loc[1] < -20.0:
            return True
    return False


@dataclass
class Report:
    joints: list[Joint]                  # includes approximate ones (Joint.exact False)
    collisions: list[Collision]
    pieces: list[list[int]]          # connected groups of part instances (joints only)
    isolated: list[int]
    timings: dict = field(default_factory=dict)


APPROX_HOLDS = 1.05        # LDU: a rigid joint (pin, axle, ball, stud) further off than this does not hold
APPROX_HOLDS_LOOSE = 3.0   # clips, hinges, chain and tread links: posed with play in real models
DRAWN_OFF = 2.3            # a joint drawn up to this far off is read as meant by the mechanism (connect.LOOSE)
from .connect import SPIN_TOL


def grouped(instances, joints) -> tuple:
    """(pieces, isolated): the parts in groups that joints hold together, and those no joint holds."""
    parts = [k for k, i in enumerate(instances) if i.role in ("part", "chain")]
    # a joint more than 1 LDU off does not hold (a ball 2.4 LDU from its socket); within 1 LDU it is a file's
    # rounding or play, and counts
    good = [(j.a, j.b) for j in joints if j.kind != "align" and joint_holds(j)]
    deg = collections.Counter()
    for a, b in good:
        deg[a] += 1; deg[b] += 1
    return components(len(instances), good, parts), [k for k in parts if deg[k] == 0]


def joint_holds(j) -> bool:
    """Does this joint hold the two parts together? Exact ones do; approximate ones within the play of their kind."""
    if j.exact:
        return True
    loose = j.kind in ("clip", "hinge", "chain", "fgr", "clp", "track", "tread")
    return j.err <= (APPROX_HOLDS_LOOSE if loose else APPROX_HOLDS)


BALL_POSED = 3.0           # LDU: a ball drawn this far from the middle of its socket is in it all the same


def joint_moves(j) -> bool:
    """Is this a joint of the mechanism? One that holds - and a ball drawn a little out of its socket. The pose
    of a linkage is drawn by eye: 8880's steering links are 2.0 LDU longer than the distance between their
    balls, 42056's selector link 1.6. Left out, the link was no link, the ball's touch on its socket an end
    stop, and the steering was said not to move. check() still says such a joint does not hold as drawn (that
    is what a builder has to put right in a model of their own); what the model does is read with it.
    So with a part drawn a step of the grid off what it sits on (DRAWN_OFF): 42082's 24-tooth gear 2.0 LDU off
    the axle through it - without that joint the gear turned free in the air, and the crane's one motor
    reached neither its outriggers nor its slewing ring."""
    return joint_holds(j) or j.err <= (BALL_POSED if j.kind == "ball" else DRAWN_OFF)


class Analyzer:
    def __init__(self, lib, cdb: Connectors | None = None, cache: MeshCache | None = None):
        self.lib = lib
        self.cdb = cdb or Connectors(lib)
        self.cache = cache or MeshCache()
        self.kinds = Kinds(self.cdb)
        # the parts of the model being worked on (a Session says, as it reads its model): what the checks keep - each
        # pair of parts' answer - is let go only past a few times what a model that big needs
        self.room = 0
        from . import diskmemo
        diskmemo.attach(self)          # (what earlier processes worked out for the same parts and poses)

    def title_of(self, ins, scope) -> str:
        """The title that says what the part is (through "~Moved to" aliases and parts embedded in a model file).
        Kept with the scope, a kind of part at a time (a scene's mechanism asked it 9.7 million times; round 36)."""
        memo = None
        if scope is not None and getattr(scope, "lib", None) is self.lib:
            memo = scope.__dict__.get("_titles")
            if memo is None:
                memo = scope.__dict__["_titles"] = {}
            got = memo.get(ins.part)
            if got is not None:
                return got
        title = self._title_of(ins, scope)
        if memo is not None:
            memo[ins.part] = title
        return title

    def _title_of(self, ins, scope) -> str:
        f = scope.file(ins.part) if scope is not None else self.lib.file(ins.part)
        title = f.title if f else ""
        seen = 0
        while f is not None and f.alias_of and seen < 4:       # "~Moved to 6014a": the target's title says what it is
            f = scope.file(f.alias_of) if scope is not None else self.lib.file(f.alias_of)
            title = f.title if f else title
            seen += 1
        from .fits import classify
        from .ldraw import base_name
        if classify(title) == "other" and base_name(ins.part) != ins.part:
            # a part embedded in a model file ("42102 - 92402.dat", titled "92402"): the library's own title
            lf = self.lib.file(base_name(ins.part))
            seen = 0
            while lf is not None and lf.alias_of and seen < 4:
                # ... which may itself have moved since the model was drawn ("42082 - 32198.dat": the library's
                # 32198 is "~Moved to 32198a" - the file's own 20-tooth bevels were no gears, and the motor of
                # 42082 reached neither its winch nor its boom)
                lf = self.lib.file(lf.alias_of)
                seen += 1
            if lf is not None and lf.title:
                title = lf.title
        return title

    def kind_of(self, ins, scope):
        # (what Kinds keeps already, read before the part's title is looked up again: a check asks it of every
        # part of the model - round 31)
        hit = self.kinds._cache.get(scope.key(ins.part) if scope is not None else ins.part)
        if hit is not None:
            return hit
        flat = scope.flat(ins.part) if scope is not None else self.lib.flat(ins.part)
        return self.kinds.of(ins.part, scope, flat, self.title_of(ins, scope))

    def _tyre_on_shaft(self, ia, ib, ka, kb, scope):
        """A tyre on something that is not called a wheel: a bush, a 1L beam, a plate with wheels built in.
        Seated when the other part has a round connector on the tyre's axis, inside the tyre's width."""
        ty, other, it, io = (ka, ia, ib, ib) if ka.kind == "tyre" else (kb, ib, ia, ia)
        it, io = (ia, ib) if ka.kind == "tyre" else (ib, ia)
        if ty.axis is None:
            return None
        a = it.m[:3, :3] @ ty.axis
        a = a / np.linalg.norm(a)
        c = it.m[:3, :3] @ ty.center + it.m[:3, 3]
        for cn in self.cdb.of(io.part, scope):
            if cn.kind != "cyl":
                continue
            ax = io.m[:3, :3] @ cn.axis
            ax = ax / np.linalg.norm(ax)
            if abs(ax @ a) < 0.99:
                continue
            mid = io.m[:3, :3] @ (cn.origin + cn.axis * (cn.s0 + cn.total / 2)) + io.m[:3, 3]
            d = mid - c
            if np.linalg.norm(d - a * (d @ a)) <= 2.0 and abs(d @ a) <= ty.half + 4.0:
                return "tyre"
        # a part with wheels built in (122c01 "Plate 2 x 2 with Red Wheels (Complete)"): its wheel sub-files
        import copy as _copy
        f = scope.file(io.part) if scope is not None else self.lib.file(io.part)
        for ref in (f.refs if f is not None else [])[:24]:
            sub = _copy.copy(io)
            sub.part, sub.m = ref.name, io.m @ ref.m
            sk = self.kind_of(sub, scope)
            if sk.kind == "rim":
                pair = (it, sub, ty, sk) if True else None
                if seated(pair[0], pair[1], pair[2], pair[3], None, None) == "tyre":
                    return "tyre"
        return None

    def turned_alias(self, scope, part):
        """(target, 4x4) when LDraw moved `part` to another number with a turn or offset, else None."""
        f = scope.file(part) if scope is not None else self.lib.file(part)
        if f is None or not f.alias_of or not f.refs:
            return None
        M = f.refs[0].m
        if np.allclose(M, np.eye(4), atol=1e-6):
            return None
        return f.alias_of, M

    def _note_turned_aliases(self, instances, scope, out):
        """A collision of a moved-and-turned part (32531 -> 32531a turned 90 deg in 2022) that goes away when
        the file's pose is read as the new part unturned: the file was made for the old orientation."""
        import copy
        memo = {}
        for c in out:
            if c.kind != "collision" or c.note:
                continue
            for x, y in ((c.a, c.b), (c.b, c.a)):
                ta = self.turned_alias(scope, instances[x].part)
                if ta is None:
                    continue
                rel = np.linalg.inv(instances[x].m) @ instances[y].m
                key = (ta[0], instances[y].part, np.round(rel, 2).tobytes())
                if key not in memo:
                    alt = copy.copy(instances[x])
                    alt.part = ta[0]
                    r = self.check([alt, instances[y]], scope, depth=False)
                    memo[key] = not any(cc.kind == "collision" for cc in r.collisions) and bool(r.joints)
                if memo[key]:
                    c.note = "moved part turned"
                    break

    def _key(self, scope, part):
        return scope.key(part) if scope is not None else part

    def world(self, instances, scope=None, skip=None):
        """world_connectors() of the instances, each part's connectors kept by its part and very matrix (as
        check() keeps them): what a verdict and a placement ask of a model that has not moved."""
        from .connect import world_connectors
        keys = [self._key(scope, i.part) for i in instances]
        return world_connectors(instances, self.cdb, scope, skip, keys=keys,
                                memo=self.__dict__.setdefault("_joint_memo", {}).setdefault("world", {}),
                                room=self.room)

    def closed_ends(self, part, scope=None) -> dict:
        """Holes of a part that a shaft cannot go through, though their connector says no such thing: a wheel's
        axle hole with the hub's face behind it, an axle hole that ends in a narrower bore. {connector index:
        (closed at its start, closed at its end)} for the holes a shaft slides in whose mesh stands in the way
        of that shaft within a few LDU beyond the end. (The part data gives such a hole as its primitive is:
        open. An 8-long axle between two such wheels ran 10 LDU through each hub, and nothing said why they
        collided; a wheel asked onto a bare axle had no seat, the place it was slid to being one where the
        mesh barely let it through.)"""
        memo = self.__dict__.setdefault("_closed_ends", {})
        key = self._key(scope, part)
        if key not in memo:
            out = {}
            try:
                fl = scope.flat(part) if scope is not None else self.lib.flat(part)
                tris = None if fl is None or not len(fl.tris) else np.asarray(fl.tris, float)
                if tris is not None and len(tris) <= 60000:
                    for i, c in enumerate(self.cdb.of(part, scope) or []):
                        if c.kind != "cyl" or c.male or not c.slide or not c.secs or c.total < 8.0:
                            continue
                        ends = _closed_ends(tris, c)
                        if any(ends):
                            out[i] = ends
            except Exception:
                out = {}
            memo[key] = out
        return memo[key]

    def _through_closed_end(self, instances, scope, j) -> float:
        """How far (LDU) the shaft of a joint runs past an end of its hole that is closed; 0 where it does not."""
        try:
            ia, ib = instances[j.a], instances[j.b]
            m, f = self.cdb.of(ia.part, scope)[j.ca], self.cdb.of(ib.part, scope)[j.cb]
            if m.kind != "cyl" or f.kind != "cyl" or not m.male or f.male:
                return 0.0
            shut = self.hole_closed(ib.part, scope, j.cb)
            if not any(shut):
                return 0.0
            fo = ib.m[:3, :3] @ np.asarray(f.origin, float) + ib.m[:3, 3]
            fa = ib.m[:3, :3] @ np.asarray(f.axis, float)
            sc = float(np.linalg.norm(fa))
            fa = fa / max(sc, 1e-9)
            mo = ia.m[:3, :3] @ np.asarray(m.origin, float) + ia.m[:3, 3]
            ma = ia.m[:3, :3] @ np.asarray(m.axis, float)
            e0, e1 = sorted((float((mo + ma * m.s0 - fo) @ fa), float((mo + ma * (m.s0 + m.total) - fo) @ fa)))
            f0, f1 = f.s0 * sc, (f.s0 + f.total) * sc
            return max(f0 - e0 if shut[0] else 0.0, e1 - f1 if shut[1] else 0.0, 0.0)
        except Exception:
            return 0.0

    def hole_closed(self, part, scope, i: int) -> tuple:
        """(closed at its start, closed at its end) for connector i of a part, a hole a shaft slides in: as the
        part data says it (an axle joiner's two holes with the wall between them), or as the mesh shows it."""
        try:
            c = self.cdb.of(part, scope)[i]
        except Exception:
            return (False, False)
        if c.kind != "cyl" or c.male:
            return (False, False)
        m = self.closed_ends(part, scope).get(i, (False, False))
        return (bool(c.capA or m[0]), bool(c.capB or m[1]))

    @staticmethod
    def _off_its_hole(w, of, a, b, most=4.5, least=0.45):
        """A shaft of one of the two parts that runs through a hole of the other beside the hole's line: how
        far off (LDU), or None. Through: along the hole for 6 LDU or more, within 6 degrees of its line, a
        section that would sit snug in it - and more than a joint allows off it, less than leaves it clear."""
        from .connect import _intervals, _shape, fit
        best = None
        for x, y in ((a, b), (b, a)):
            for im in of.get(int(x), ()):
                cm = w.conns[im]
                if cm.kind != "cyl" or not cm.male or cm.total < 16:
                    continue
                for jf in of.get(int(y), ()):
                    cf = w.conns[jf]
                    if cf.kind != "cyl" or cf.male:
                        continue
                    Af = w.A[jf] / max(float(np.linalg.norm(w.A[jf])), 1e-9)
                    Am = w.A[im] / max(float(np.linalg.norm(w.A[im])), 1e-9)
                    ca = float(Af @ Am)
                    if abs(ca) < 0.9945:
                        continue
                    dd = w.O[im] - w.O[jf]
                    lat = float(np.linalg.norm(dd - (dd @ Af) * Af))
                    if not least < lat <= most:
                        continue
                    fsec = _intervals(cf, 1.0, 0.0)
                    inside = 0.0
                    for m0, m1, msh, mr in _intervals(cm, 1.0 if ca > 0 else -1.0, float(dd @ Af)):
                        for f0, f1, fsh, fr in fsec:
                            ov = min(m1, f1) - max(m0, f0)
                            if ov > 0.05 and fit(msh, mr * w.rscale[im], fsh, fr * w.rscale[jf])[0] == "snug":
                                inside += ov
                    if inside >= 6.0 and (best is None or lat < best):
                        best = lat
        return best

    def check(self, instances, scope=None, depth=True, subset=None, local=False, per_pose=True) -> Report:
        """local=True with a subset: only joints touching the subset (pieces/isolated then cover only it).
        per_pose=False: a model posed through a motion - its mirrored parts share one tree across the poses
        (collide.MeshCache.shaped), not one baked for every frame."""
        t0 = time.time()
        solid = lambda i: i.role not in ("part", "chain")
        keys = [self._key(scope, i.part) for i in instances]
        joints, wc_ = find_joints(instances, self.cdb, scope, skip=solid,
                                  only=subset if (local and subset is not None) else None,
                                  memo=self.__dict__.setdefault("_joint_memo", {}), keys=keys, room=self.room)
        t1 = time.time()
        flat_of = (lambda ins: scope.flat(ins.part)) if scope is not None else (lambda ins: self.lib.flat(ins.part))
        col = Collider(flat_of, self.cache, per_pose=per_pose)
        lo, hi = col.aabbs(instances, keys)
        for k, i in enumerate(instances):
            if i.role not in ("part", "chain"):
                lo[k], hi[k] = np.inf, -np.inf
        pairs = col.overlapping(lo, hi, subset)
        if subset is not None and not local:
            # designed fits (tyres on rims, glass in frames, meshing gears, tracks on sprockets) are found from
            # overlapping pairs, and a subset check only looks at pairs touching the subset: the rest of the
            # model's wheels and gears then counted as loose pieces (a verdict said "pieces: 6" where check()
            # said 2). Look at the other fit-kind pairs too (their collisions are dropped below).
            mesh = {"gear", "worm", "rack", "chain", "sprocket", "rim"}
            kd = {k: self.kind_of(i, scope).kind for k, i in enumerate(instances)
                  if k not in subset and i.role in ("part", "chain")}
            fit_idx = {k for k, v in kd.items() if v in _SEATED or v in mesh}
            if fit_idx:
                seen = {(min(a, b), max(a, b)) for a, b in pairs}
                pairs = list(pairs) + [
                    (a, b) for a, b in col.overlapping(lo, hi, fit_idx)
                    if a in kd and b in kd and (min(a, b), max(a, b)) not in seen
                    and (kd[a] in _SEATED or kd[b] in _SEATED or (kd[a] in mesh and kd[b] in mesh))]
        # what the joints say about the pairs looked at below: the region each excuses, how far an approximate one
        # is off, a shaft sliding in its hole, two parts on one connector of a third. Each is asked of a pair by
        # its two parts, so a check of a few parts (a verdict, in an 8,000-part street) reads only the joints
        # that touch a part of those pairs - the same for them as all 20,000 (round 31)
        js_ = joints
        if subset is not None:
            members = set()
            for a_, b_ in pairs:
                members.add(int(a_))
                members.add(int(b_))
            js_ = [j for j in joints if j.a in members or j.b in members]
        approx = collections.defaultdict(list)
        on_conn = collections.defaultdict(list)     # (part, connector, side) -> [(other part, region)]
        sliding = collections.defaultdict(list)     # pair -> the joints in which a shaft slides in a hole
        seated_ = []                                # well-seated joints that excuse, on connectors of their own
        for j in js_:
            if j.slide and j.ca >= 0 and j.cb >= 0 and j.axis is not None:
                sliding[(min(j.a, j.b), max(j.a, j.b))].append(j)
            if j.excuses:
                if j.ca >= 0 and j.cb >= 0 and j.err <= 0.3:     # well seated only
                    seated_.append(j)
            else:                             # an approximate joint never excuses; it explains as "misaligned"
                approx[(min(j.a, j.b), max(j.a, j.b))].append((j.region(), j.err, j.exact))   # exact here: a collar
        # driven into the hole. Two parts on one connector of a third come only from a connector with two users: the
        # regions and spans are worked out for those (a scene of 375,000 parts made 2 million of them, for nothing)
        if seated_:
            q_ = np.array([(j.a, j.ca, j.b, j.cb) for j in seated_], np.int64)
            kc_ = int(max(q_[:, 1].max(), q_[:, 3].max())) + 1
            km_, kf_ = q_[:, 0] * kc_ + q_[:, 1], q_[:, 2] * kc_ + q_[:, 3]
            um_, cm_ = np.unique(km_, return_counts=True)
            uf_, cf_ = np.unique(kf_, return_counts=True)
            two = np.isin(km_, um_[cm_ > 1]) | np.isin(kf_, uf_[cf_ > 1])
            for i_ in np.nonzero(two)[0].tolist():
                j = seated_[i_]
                rg = j.region()
                span = (j.point + j.axis * j.lo, j.point + j.axis * j.hi, j.axis)
                on_conn[(j.a, j.ca, "m")].append((j.b, rg, span))
                on_conn[(j.b, j.cb, "f")].append((j.a, rg, span))
        # the regions the joints of a pair excuse: worked out for a pair when it is looked at (the pairs whose meshes
        # meet - a few of the hundreds of thousands of joined pairs)
        by_pair_ = []

        def regions_of(key):
            if not by_pair_:
                d_ = collections.defaultdict(list)
                for j in js_:
                    if j.excuses:
                        d_[(min(j.a, j.b), max(j.a, j.b))].append(j)
                by_pair_.append(d_)
            got_ = by_pair_[0].get(key)
            return [j.region() for j in got_] if got_ else None
        # parts stacked on one connector of a third part (airtanks and head on a neck stud, two beams on a pin)
        shared = collections.defaultdict(list)
        for users in on_conn.values():
            if len(users) > 1:
                for x in range(len(users)):
                    for y in range(x + 1, len(users)):
                        (p, rp, sp), (q, rq, sq) = users[x], users[y]
                        k2 = (min(p, q), max(p, q))
                        ax = sp[2] / np.linalg.norm(sp[2])
                        u, v = sorted((sp[0] @ ax, sp[1] @ ax)), sorted((sq[0] @ ax, sq[1] @ ax))
                        # how much of the connector both claim: 1 LDU is file tolerance, more is a real clash
                        if min(u[1], v[1]) - max(u[0], v[0]) <= 1.05:
                            shared[k2] += [rp, rq]
        joined_pairs = {(min(j.a, j.b), max(j.a, j.b)) for j in joints}
        t2 = time.time()
        def one_pair(a, b):
            """What a pair of overlapping parts is: (the fit that seats them, or None; the collision, or None)."""
            ia, ib = instances[a], instances[b]
            hit = col.test(ia, ib, keys[a], keys[b])
            if hit is None:
                if (min(a, b), max(a, b)) not in joined_pairs:
                    ka, kb = self.kind_of(ia, scope), self.kind_of(ib, scope)
                    if ka.kind in _SEATED or kb.kind in _SEATED:
                        why = seated(ia, ib, ka, kb, (lo[a], hi[a]), (lo[b], hi[b]))
                        if why is None and "tyre" in (ka.kind, kb.kind) and "rim" not in (ka.kind, kb.kind):
                            why = self._tyre_on_shaft(ia, ib, ka, kb, scope)
                        if why is not None:
                            return why, None
                return None, None
            regs = regions_of((a, b))
            excused = 0
            if regs:
                hit = col.test(ia, ib, keys[a], keys[b], max_contacts=4000)
                if hit is None:
                    return None, None
                keep = []
                for pt in hit:
                    if any(r.contains(pt) for r in regs):
                        excused += 1
                    else:
                        keep.append(pt)
                if not keep:
                    return None, None
                hit = keep
            ka, kb = self.kind_of(ia, scope), self.kind_of(ib, scope)
            if ka.kind != "other" and kb.kind != "other":
                if not regs:
                    hit = col.test(ia, ib, keys[a], keys[b], max_contacts=4000) or hit
                why = explain(ia, ib, ka, kb, np.array(hit))
                if why is not None:
                    return why, None
            kind, err, note = "collision", 0.0, ""
            ap = approx.get((a, b))
            if ap:
                if not regs:
                    hit = col.test(ia, ib, keys[a], keys[b], max_contacts=4000) or hit
                if all(any(r.contains(pt) for r, _, _ in ap) for pt in hit):
                    kind, err = "misaligned", max(e for _, e, _ in ap)
                    note = "blocked" if any(x for _, _, x in ap) else ""
            if kind == "collision" and regs:
                # exactly joined parts: their relative pose is fixed by the joint, so a shallow overlap away
                # from it is the meshes' modelling tolerance (hair on heads, accessories), not a clash
                if col.test(ia, ib, keys[a], keys[b], delta=0.45) is None:
                    kind = "tight"
                elif (_drawn_into(ia.part, ib.part) or
                      _worn_on_its_figure(self.title_of(ia, scope), self.title_of(ib, scope), ia, ib)) and \
                        col.test(ia, ib, keys[a], keys[b], delta=1.0) is None:
                    kind = "tight"
            if kind == "collision" and not regs and \
                    _worn_on_its_figure(self.title_of(ia, scope), self.title_of(ib, scope), ia, ib) and \
                    col.test(ia, ib, keys[a], keys[b], delta=1.0) is None:
                kind = "tight"                        # (long hair on its own figure's shoulders)
            if kind == "collision" and not regs and _pin_end_into(ia, ib, hit) and \
                    col.test(ia, ib, keys[a], keys[b], delta=1.0) is None:
                kind = "tight"                        # (a bogie plate's pin end in the plate laid over it)
            if kind == "collision" and not regs and (min(a, b), max(a, b)) in shared:
                # stacked on one connector, claiming at most 1 LDU of it in common, and less than 2 LDU deep
                # (the depth test alone cannot see coaxial equal-radius parts; the span test alone cannot see a
                # part with a short hole and a wider body): file tolerance
                sr = shared[(min(a, b), max(a, b))]
                if all(any(r.contains(pt) for r in sr) for pt in hit) and \
                        col.test(ia, ib, keys[a], keys[b], delta=1.0) is None:
                    kind = "tight"
            if kind == "collision" and (ka.kind == "tyre" or kb.kind == "tyre"):
                # rubber gives: a tyre pressed less than 1 LDU into something is fine
                if col.test(ia, ib, keys[a], keys[b], delta=0.5) is None:
                    return None, None
            d = 2 * DELTA
            if depth:
                for dl in DEPTHS:
                    h = col.test(ia, ib, keys[a], keys[b], delta=dl, max_contacts=4000 if regs else 1)
                    if h is not None and regs:
                        h = [pt for pt in h if not any(r.contains(pt) for r in regs)]
                    if not h:
                        break
                    d = 2 * dl
            # the depth probe steps 0.5, 0.9, 2, 4, 8: the 0.5 step is a file's rounding (34 of 313 official
            # collisions on the quick set), agents' errors start at 0.9
            if kind == "collision" and depth and d <= 0.5:
                kind = "tight"
            if kind == "collision" and not note:
                # a shaft run on through the closed end of the hole it is in: said, with how far (the collision
                # alone - an axle and a wheel, 0.9 LDU - does not say what to do about it)
                for j in sliding.get((min(a, b), max(a, b)), ()):
                    over = self._through_closed_end(instances, scope, j)
                    if over > 0.5:
                        note = (f"a shaft through the closed end of a hole: the axle or pin runs {over:.1f} LDU past "
                                f"the end of the other part's hole, which is closed there (connectors() calls it "
                                f"blind) - a shorter shaft, or that part {over:.1f} LDU further out along it")
                        break
            return None, (len(hit), hit[0], d, excused, kind, round(err, 2), note)
        # each pair's answer kept by what decides it - the two parts, their very matrices and roles, what a third
        # part on a shared connector claims of them - so a check after an edit tests only the pairs it changed
        # (a 9,000-part model's narrow phase: 21,000 pairs, 0.6 s - round 31)
        memo = self.__dict__.setdefault("_narrow_memo", {})
        if len(memo) > max(400000, 6 * self.room):         # (a campus of 375,000 parts has 600,000 such pairs)
            memo.clear()
        sig: dict = {}
        out = []
        for a, b in pairs:
            a, b = int(a), int(b)
            ia, ib = instances[a], instances[b]
            if ia.role == "chain" and ib.role == "chain":
                continue            # links of a chain or tread interlock by design
            sa = sig.get(a)
            if sa is None:
                sa = sig[a] = (keys[a], ia.role, ia.m.tobytes())
            sb = sig.get(b)
            if sb is None:
                sb = sig[b] = (keys[b], ib.role, ib.m.tobytes())
            sh = shared.get((min(a, b), max(a, b)))
            mk = (sa, sb, bool(depth), bool(per_pose), _regions_key(sh) if sh else None)
            got = memo.get(mk)
            if got is None:
                got = memo[mk] = one_pair(a, b)
            why, cl = got
            if why is not None:
                joints.append(Joint(a, b, -1, -1, why, 0.0))
            if cl is not None:
                out.append(Collision(a, b, cl[0], np.array(cl[1], float), *cl[2:]))
        # a shaft drawn off the hole it runs through: no joint is made of it, and the collision alone ("an axle
        # and a beam, 2 LDU") does not say that a hinge is missing there - the right push arm of 42131-1's
        # blade is drawn 2.5 LDU off its pivot at the back and 3.4 at the front: it hangs on the ball of its
        # tilt drive's shaft alone (one joint where the left arm has five), and the blade's lift ends on it
        try:
            cand = [c for c in out if c.kind == "collision" and not c.note
                    and (min(c.a, c.b), max(c.a, c.b)) not in joined_pairs]
            if cand:
                of_ = collections.defaultdict(list)
                for K_, k_ in enumerate(wc_.inst):
                    of_[int(k_)].append(K_)
                for c in cand:
                    off = self._off_its_hole(wc_, of_, c.a, c.b)
                    if off is not None:
                        c.err = round(off, 2)
                        c.note = (f"a shaft drawn off its hole: the axle or pin runs through the other part's hole "
                                  f"{off:.1f} LDU off its line - too far to be in it, so no joint is made there and "
                                  f"what should turn on it is loose")
        except Exception:
            pass
        # teeth in mesh: as the files draw them they run a little into each other at some point of the turn (a
        # 20-tooth bevel on a differential's ring: up to 1.2 LDU) - a mesh is that contact, and no clash until
        # it is deeper than teeth can be off
        try:
            toothed = lambda k_: self.kind_of(instances[k_], scope).kind in ("gear", "worm", "rack")
            cand = [c for c in out if c.kind == "collision" and c.depth < 2.0 and toothed(c.a) and toothed(c.b)]
            if cand:
                from .gears import Gears, find_meshes
                gears_ = getattr(self, "_gears", None) or Gears(self)
                in_mesh = {(min(m_.a, m_.b), max(m_.a, m_.b)) for m_ in find_meshes(instances, scope, gears_)[0]}
                for c in cand:
                    if (min(c.a, c.b), max(c.a, c.b)) in in_mesh and \
                            col.test(instances[c.a], instances[c.b], keys[c.a], keys[c.b], delta=0.75) is None:
                        c.kind = "tight"
        except Exception:
            pass
        # a driving ring's teeth in the clutch of the gear it stands in: the files draw that gear at whatever
        # angle, and the old ring's four dogs then cut into the gear's between its slots - built, the gear turns
        # a little and takes them. (Not a gear turned its smooth face to the ring: that is a clash)
        try:
            from . import shifting as _sh
            cand = [c for c in out if c.kind == "collision" and
                    {_sh.stem(instances[c.a]), _sh.stem(instances[c.b])} & set(_sh.RINGS)]
            if cand:
                seats = {(min(st_["ring"], x_["first"]), max(st_["ring"], x_["first"]))
                         for st_ in _sh.sites(instances) for x_ in st_["sides"].values()
                         if not x_["wrong_way"] and -_sh.DEEP <= x_["gap"] < 0.0}
                for c in cand:
                    if (min(c.a, c.b), max(c.a, c.b)) in seats:
                        c.kind = "tight"
        except Exception:
            pass
        self._note_turned_aliases(instances, scope, out)
        # an axle turned in the cross-shaped hole it locks in cannot go in at all: the mesh test may not see it
        # (the joint's region excuses overlap there), so it is listed from the joint itself. 45 degrees is left
        # out: a few parts' data (x-orientation axle holes, 6538b) are a half step off.
        have = {(min(c.a, c.b), max(c.a, c.b)) for c in out if c.kind in ("misaligned", "collision")}
        free = getattr(self, "spins_free", None)           # (part name, connector) -> the hole turns inside its part
        for j in joints:
            if SPIN_TOL < j.spin < 45.0 - SPIN_TOL and j.exact and (min(j.a, j.b), max(j.a, j.b)) not in have:
                if subset is not None and j.a not in subset and j.b not in subset:
                    continue
                if free is not None and (free(instances[j.a].part, j.ca) or free(instances[j.b].part, j.cb)):
                    continue                              # an actuator's input: the cross turns with the axle
                have.add((min(j.a, j.b), max(j.a, j.b)))
                out.append(Collision(int(j.a), int(j.b), 0, j.point.copy(), 0.0, 0, "misaligned", 0.0,
                                     f"axle turned {j.spin:.0f} degrees from the cross of the hole it is in "
                                     f"(snap_part(<the axle>) turns a free axle to fit): a "
                                     f"real axle does not go in like that - one of the two is in the wrong place "
                                     f"or turned wrongly (not a rounding of the file)"))
        if subset is not None and not local:
            out = [c for c in out if c.a in subset or c.b in subset]
        t3 = time.time()
        pieces, isolated = grouped(instances, joints)
        return Report(joints, out, pieces, isolated,
                      dict(joints=round(t1 - t0, 3), broadphase=round(t2 - t1, 3), narrow=round(t3 - t2, 3),
                           pairs=len(pairs)))


def _regions_key(regs) -> tuple:
    """What a list of regions is, as a dict key (each one's numbers, exactly)."""
    out = []
    for r in regs:
        out.append(tuple(v.tobytes() if isinstance(v, np.ndarray) else v
                         for v in (getattr(r, f.name) for f in dataclasses.fields(r))))
    return tuple(out)


def _closed_ends(tris: np.ndarray, c, reach: float = 4.0, most: float = 0.75) -> tuple:
    """Is the bore of a hole closed to a shaft of its own section just beyond its start, and beyond its end?
    Rays along the hole's line, from 1 LDU inside each end outwards, where the outer part of such a shaft runs
    (on the arms of an axle's cross, near the wall of a round bore): closed where three in four of them meet
    the part itself within `reach` LDU of the end."""
    from .connect import _shape
    o, a = np.asarray(c.origin, float), np.asarray(c.axis, float)
    a = a / max(float(np.linalg.norm(a)), 1e-9)
    x = np.asarray(c.m[:3, 0], float)
    x = x - a * float(x @ a)
    if float(np.linalg.norm(x)) < 1e-6:
        return (False, False)
    x = x / float(np.linalg.norm(x))
    y = np.cross(a, x)
    e1, e2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]

    def blocked(p, d, far):
        # (Moeller-Trumbore, one ray against all the triangles)
        h = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, h)
        ok = np.abs(det) > 1e-9
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s_ = p - tris[:, 0]
        u = np.einsum("ij,ij->i", s_, h) * inv
        q = np.cross(s_, e1)
        v = (q @ d) * inv
        t = np.einsum("ij,ij->i", q, e2) * inv
        return bool((ok & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (t > 1e-6) & (t <= far)).any())
    out = []
    secs = list(c.secs)
    for at_end in (False, True):
        sh, r, _ = secs[-1] if at_end else secs[0]
        r = float(r)
        if _shape(sh) == "A":
            ring = [(5.0 * math.cos(t_), 5.0 * math.sin(t_)) for t_ in (0.0, math.pi / 2, math.pi, 3 * math.pi / 2)]
        else:
            rr = max(0.8 * r, r - 1.2)
            ring = [(rr * math.cos(t_), rr * math.sin(t_)) for t_ in np.arange(8) * (math.pi / 4) + math.pi / 8]
        s_end = c.s0 + c.total if at_end else c.s0
        d = a if at_end else -a
        base = o + a * s_end - d * 1.0
        n = sum(1 for px, py in ring if blocked(base + x * px + y * py, d, reach + 1.0))
        out.append(n >= most * len(ring))
    return (out[0], out[1])
