"""How a model moves.

Parts joined so that nothing can move between them make a rigid body. The joints left between bodies let them
turn (a pin clicked into a hole), turn and slide (a smooth axle or a piston in a round hole) or swivel (a ball
in a socket); toothed parts in mesh tie two bodies' speeds together. From these:

  Mechanism.motions()  what can move at all: each independent motion, the bodies in it and how fast each goes
  Mechanism.drive()    turn or slide one body by an amount: where every body goes on the way, at what ratio,
                       and where the motion ends

The bodies' velocities are solved from the joint constraints (the null space of their Jacobian), stepped, and
pulled back onto the constraints. Closed loops (crank and piston, steering links), gear trains on moving
carriers (differentials, planetary sets), worms and racks are therefore not special cases; nor is a model with
several independent motions.

Assumptions, stated because an agent has to know them: an axle in a cross hole, a stud in a tube and a tyre
on a rim do not move (friction holds them); a pin with a click ridge turns but does not slide; a smooth round
shaft in a round hole turns and slides, but a bar in a clip or a hole only turns (it is a friction fit); a
motor's axle hole and a linear actuator's turn in their housings; a CV joint bends and passes the spin on; a shaft with gears on it that
nothing holds is taken to turn in place (and reported); a tread or chain drawn link by link makes the wheels
it runs round turn rim for rim (gears.find_belts), its links stay where they are drawn.
"""
from __future__ import annotations

import collections
import math
import time as _time
from dataclasses import dataclass

import numpy as np
import scipy.linalg as _sl

from .analysis import joint_moves
from .connect import DSU, _intervals, _shape
from .gears import Gears, find_meshes, _rot, _unit

LC = 40.0       # LDU per radian: sets turning against shifting (a lever arm of two studs)
SPLIT_TOL = 1.0     # LDU: a step of a sweep whose two velocities disagree by more than this is taken in halves
SPLIT_MOST = 10     # ... down to a thousandth of it
ROUGH_MOST = 32     # ... and for that alone so many times in one step: a velocity that still jumps is not growing
STRETCH = 0.01      # LDU the joints of an exactly drawn model may come off by before a motion is stretching it
OFF_MOST = 0.3      # ... and those of any model (drawn by hand, its joints a few tenths off as it stands)
ONSET = 1e-4        # LDU more than before that they are off by where the stretching is taken to have begun
CREEP = 2.0         # ... but joints that have come off in step with the way gone, from its very start, may go on
                    # doing so - up to this many times that rate, and to OFF_MOST: the looseness of real parts
NEAR_OFF = 0.9      # of what the joints may be off by: a piece of a step that begins with them that far off and
                    # ends with them further is where the motion ends, not a piece to take in halves
LIMIT_TOL = 1e-4    # LDU past the end of its travel that a slider counts as past it (above what a pose is
                    # pulled back onto its joints to: a slider that only stands at its end is not past it)
FREE = 2e-3     # singular values below this are motion: the slop of real pins (exact models give 1e-12)
THIN = 10.5     # a body no part of which stands further than this from its one axis is a pin or an axle
IDLE = 12.5     # ... and one this slim, spinning on its own, does nothing worth a word (a round piston is 12)
I3 = np.eye(3)
Z3 = np.zeros(3)


def _cr(a, b):
    """Cross product of two 3-vectors (numpy's is ten times slower on single vectors)."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def _perp(a):
    e = _cr(a, (1.0, 0.0, 0.0) if abs(a[0]) < 0.9 else (0.0, 1.0, 0.0))
    return e / math.sqrt(float(e @ e))


# (eq=False, here and for Screw and gears.Mesh: one joint is one object. Compared field by field, two joints of
# the same two bodies and kind went on to compare their points - arrays - and `r in some_list` raised, inside a
# step that was skipped whole when it failed: every body held by faces was lost in a model where one body had
# two axles to another and a slider besides)
@dataclass(eq=False)
class Rel:
    a: int                      # body ids
    b: int
    kind: str                   # rev | cyl | ball | pri (slides along u without turning: an unheld rack) |
                                # cv (a ball that also passes the spin about u on: a constant-velocity joint)
    p: np.ndarray               # a point of the joint (on its axis), world, as built
    u: np.ndarray | None        # its axis
    pa: int = -1                # the parts it joins (instance indices; through a pin: the two parts the pin joins)
    pb: int = -1
    via: tuple = ()             # the parts of the pin or axle it goes through, when it is not a direct joint
    lim: tuple | None = None    # pri: how far a may slide along u against b, (lo, hi) from where it is built
    fric: bool = False          # made with a friction pin, a clip or a click hinge: it stays as it is put
    span: tuple = (0.0, 0.0)    # the stretch of the axis, from p along u, over which the two are in each other
    made: str = ""              # the kind of joint it comes from: hinge, clip, bar, pin, axle ...
    ub: np.ndarray | None = None  # cv: the shaft of b as built, where it is drawn bent (u is the shaft of a)
    ends: tuple | None = None   # cyl: (fa, fb, ma, mb) - the hole's and the shaft's stretch along u from p, as built
    rails: bool = False         # one of two or more parallel shafts a part slides on at once (Mechanism's rails):
                                # its lim is where the shaft would come out of its hole


@dataclass(eq=False)
class Screw:
    """A lead screw and its nut: a linear actuator's input and its piston. The nut travels `lead` LDU along the
    axis for each turn it makes against the screw (a right-handed thread: lead > 0). Before the bodies are
    made a and b are parts; after, bodies."""
    a: int                      # the screw: the actuator's input
    b: int                      # the nut: its piston
    p: np.ndarray               # a point of the axis, world, as built
    u: np.ndarray               # the axis, pointing the way the piston goes out
    lead: float
    pa: int = -1                # the parts: input, piston, and the body both sit in
    pb: int = -1
    pc: int = -1
    rel: "Rel | None" = None    # the piston's slide in the body
    out: tuple | None = None    # how far out the piston stands as built, and its whole stroke (LDU)


_AXIAL = ("rev", "cyl", "pri")     # joints with a line; "ball" and "cv" have a point
TELESCOPE = 40.0                   # LDU of a square bar inside its square sleeve from which the two are a slider
CV_POSED = 6.5                     # LDU a CV joint's ball may be drawn from the middle of its cup (it plunges)
TELESCOPE_IN = 10.0                # LDU of an axle that stay in a sliding axle hole: less, and it carries no turn
RAIL_IN = 10.0                     # LDU of a shaft that stay in its hole at either end of a slide on parallel shafts
PACK_GAP = 1.0                     # LDU between two parts on one shaft that still lie against each other
BALL_AXES = ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))      # the ways a ball joint is driven: about these


def _ends(j, instances, scope, cdb):
    """A shaft in its hole: (fa, fb, ma, mb), the stretch of the hole and of the shaft along the joint's axis,
    from its point, as built - how far the one may slide in the other before it comes out. None if unknown."""
    try:
        cm = cdb.of(instances[j.a].part, scope)[j.ca]
        cf = cdb.of(instances[j.b].part, scope)[j.cb]
        u = _unit(np.asarray(j.axis, float))
        p = np.asarray(j.point, float)

        def span(ins, c):
            R, t = ins.m[:3, :3], ins.m[:3, 3]
            o = R @ np.asarray(c.origin, float) + t
            ax = R @ np.asarray(c.axis, float)
            sg = 1.0 if float(ax @ u) >= 0 else -1.0
            off = float((o - p) @ u)
            x0, x1 = off + sg * float(c.s0), off + sg * float(c.s0 + c.total)
            return min(x0, x1), max(x0, x1)
        fa, fb = span(instances[j.b], cf)
        ma, mb = span(instances[j.a], cm)
        if fb - fa < 0.5 or mb - ma < 0.5:
            return None
        return (fa, fb, ma, mb)
    except Exception:
        return None


def is_cv(title: str) -> bool:
    t = title.lower()
    # (the grooved ball 2907 in the large wheel hub 2999: the constant-velocity joint of the cars of the 1990s -
    # it is what lets 8880 drive, steer and spring the same wheel)
    return "constant velocity" in t or "spindle axle driver" in t or "hub for portal axle" in t or \
        "ball with grooves" in t


def cv_shafts(j, instances, scope, cdb):
    """The two shafts of a constant-velocity joint as built: each half's own axle line through the ball, both
    pointing the same way along the drive. The ball's connector says nothing of it - in the part data of the
    small joint (92906 in 32494) and of the portal hub it lies across the shaft, and the spin was passed on
    about that line: the steering wheel of 42056 turned no rack, its wheels no differential, and its paddles
    no selector. A half with no axle line through its ball is taken to lie along the other."""
    P = np.asarray(j.point, float)
    got = []
    for k in (j.a, j.b):
        i = instances[k]
        R, t = i.m[:3, :3], i.m[:3, 3]
        best = None
        try:
            for c in cdb.of(i.part, scope):
                if c.kind != "cyl":
                    continue
                a = _unit(R @ np.asarray(c.axis, float))
                off = float(np.linalg.norm(np.cross(P - (R @ np.asarray(c.origin, float) + t), a)))
                if best is None or off < best[0] - 1e-9:
                    best = (off, a)
        except Exception:
            best = None
        got.append(best[1] if best is not None and best[0] <= 4.0 else None)
    ua, ub = got
    if ua is None and ub is None:
        ua = ub = _unit(np.asarray(j.axis, float))
    elif ua is None:
        ua = ub
    elif ub is None:
        ub = ua
    return ua, (ub if float(ua @ ub) >= 0 else -ub)


def upright(u):
    """An axis turned the way people read a turn: one that is mostly vertical points up (-y in LDraw), any
    other points toward +x - or +z when that is its largest part. A positive turn is then counter-clockwise
    seen from above, from the +x side, or from the +z side: one rule for drive(), travel(), turn_joint() and
    every `about` in a reply, so the sense of a turn can be told without trying it."""
    u = _unit(u)
    k = int(np.argmax(np.abs(u)))
    return u if (u[k] < 0) == (k == 1) else -u


def _line(p, u):
    u = upright(u)
    return u, p - u * float(p @ u)


def _same_line(l1, l2, tol=0.8):
    return abs(abs(float(l1[0] @ l2[0])) - 1) < 2e-3 and float(np.linalg.norm(l1[1] - l2[1])) < tol


def _coaxial(r1, r2, tol=1.5) -> bool:
    """Do two joints lie on one line - within what a hand-posed file or a real pin's slop allows (3.6 degrees,
    1.5 LDU, measured where the joints are, not at the far-off origin)?"""
    u1, u2 = _unit(r1.u), _unit(r2.u)
    if abs(abs(float(u1 @ u2)) - 1) > 2e-3:
        return False
    d = r2.p - r1.p
    return float(np.linalg.norm(d - u1 * float(d @ u1))) <= tol and float(np.linalg.norm(d - u2 * float(d @ u2))) <= tol


def is_motor(title: str) -> bool:
    """A part whose axle hole turns inside it: a motor's output, a linear actuator's input (LDraw gives each
    as one rigid part; without this every gear train that ends in one would be locked)."""
    t = title.lower()
    if any(w in t for w in ("bracket", "holder", "cover", "plate for", "base for", "frame for", "mount")):
        return False
    return "linear actuator" in t or ("motor" in t and ("electric" in t or "powered up" in t))


# connectors that read as a round peg in a round socket and are keyed: the body of a linear actuator in its
# holder 61904 (the part library's "linearActBody"). Turned 2 degrees about its own axis the body is in the
# holder's cheeks, at 90 and 180 as well: it goes in one way and stays so.
KEYED = {"linearActBody"}


def _clip_len(j, instances, scope, cdb) -> float:
    """The length of the clip of a clip joint (its clp connector, on either side), 0 if there is none."""
    for k_, c_ in ((j.a, j.ca), (j.b, j.cb)):
        if c_ < 0:
            continue
        try:
            cn = cdb.of(instances[k_].part, scope)[c_]
        except Exception:
            continue
        if cn.kind == "clp":
            return float(cn.length or 0.0)
    return 0.0


def held_on_the_hand(j, ta: str, tb: str) -> bool:
    """A thing held on the outside of a minifig's hand - the hand's peg in its hole (a tray, a round plate, an ice
    cream's cone): it turns in the hand as the hand turns in the wrist, and stays as it is put. A seaside
    restaurant's waiter (round 34) had its tray "rigid with" the hand: turn_joint would not turn it."""
    return j.kind == "pin" and j.axis is not None and ("Minifig Hand" in ta) != ("Minifig Hand" in tb)


def joint_freedom(j, instances, scope, cdb) -> str | None:
    """What a joint leaves free between its two parts: fixed | rev | cyl | ball, or None when it holds nothing
    or is not a joint of this kind (gear contacts, treads)."""
    if j.kind in ("align", "gear", "track") or not joint_moves(j):
        return None
    if j.kind == "ball":
        return "ball"
    if j.axis is None or j.lock or j.dof() == "fixed":
        return "fixed"
    ridge = axle = False
    total = 0.0
    if j.ca >= 0:
        try:
            if getattr(cdb.of(instances[j.a].part, scope)[j.ca], "group", None) in KEYED:
                return "fixed"
            secs = cdb.of(instances[j.a].part, scope)[j.ca].secs
            ridge = any(_shape(sh) == "L" for sh, _, _ in secs)
            axle = any(_shape(sh) == "A" for sh, _, _ in secs)
            total = float(sum(ln for _, _, ln in secs))
        except Exception:
            pass
    if not axle and not ridge and 0 < j.r <= 6.5 and j.engage <= 6.5:
        if j.kind == "clip" and _clip_len(j, instances, scope, cdb) > 6.5:
            # a clip only partly on a bar - at its end, or where two bars meet on one line - turns on it as a clip
            # does (a row of flags on handles end to end, each flag's clips at the bars' ends: "rigid with each
            # other", none would swing; round 33's market)
            return "rev"
        return "fixed"      # a stud by any other name (the data marks some as pins that slide): friction holds it
    if j.kind in ("bar", "clip") or 0 < j.r <= 4.6:
        return "rev"        # a bar in a clip or a hole is a friction fit: it turns when pushed, it does not slide
    if j.ca >= 0 and j.cb >= 0:
        # a round bar in an axle hole (an antenna in a cross block) is a tight fit, as in a clip: the joint's radius
        # is the hole's, and the bar "slid" in it - free to fall out when tilted (round 38, a crane's antennas)
        try:
            ca_ = cdb.of(instances[j.a].part, scope)[j.ca]
            cb_ = cdb.of(instances[j.b].part, scope)[j.cb]
            for hole_, shaft_ in ((ca_, cb_), (cb_, ca_)):
                if not hole_.male and shaft_.male and any(_shape(sh) == "A" for sh, _, _ in hole_.secs) and \
                        not any(_shape(sh) == "A" for sh, _, _ in shaft_.secs) and \
                        any(_shape(sh) == "R" and 0 < float(r_) <= 4.6 for sh, r_, _ in shaft_.secs):
                    return "rev"
        except Exception:
            pass
    # what slides in LEGO is Technic: an axle in a round hole, a long smooth pin (a piston) in a bore; a short
    # peg in a socket (a minifig's neck in its head) turns and stays
    return "cyl" if (j.slide and not ridge and (axle or total >= 16)) else "rev"


def packed_on_shafts(on_shaft, instances, scope, cdb, body) -> list:
    """The shafts that cannot slide in their holes because of what stands on them: (shaft part, a part it
    cannot slide against).
    on_shaft: (shaft part, its connector) -> [(joint, what the joint leaves free, its Rel or None)]; body: the
    rigid piece a part belongs to. Along each shaft its own shoulders (an axle's stop), what is fixed on it (a
    bush, a gear on its cross) and what is threaded on it through round holes are laid out as stretches of the
    shaft's line; stretches that lie against each other (PACK_GAP) make a run. Within a run, a piece that
    stands between two stretches of the shaft's own piece cannot slide along it - a beam between an axle's
    stop and a bush, the cheeks of a fork with the tongue between them - and neither can the shaft where a
    stretch of its own stands between two of one other piece: an axle with a gear on it between two beams of
    a frame.
    motion._followers asks this of every slim shaft: one whose stack is full is no piston standing on its
    cam. (The pivot of a bulldozer's push arm - an upright axle with a stop, the arm's fork round the beam of
    a turntable, a bush under it - was taken for one, a slider with 20 LDU either way: the arm rose 0.7 LDU a
    radian up that axle as the blade was lifted, straight into the beam its fork stands round. 42131-1: "the
    blade's lift meets p525 at once".)"""
    out = []
    for (a, ca), rows in on_shaft.items():
        if not any(rel is not None and rel.kind == "cyl" for _, _, rel in rows):
            continue
        try:
            cm = cdb.of(instances[a].part, scope)[ca]
        except Exception:
            continue
        r_ax = min((float(r) for sh, r, _ in cm.secs if _shape(sh) == "A"), default=None)
        if r_ax is None:
            continue                                        # (no axle: a pin keeps its parts by its own collar)
        Mm = instances[a].m @ cm.m
        Pm, Am = Mm[:3, 3], _unit(-Mm[:3, 1])
        sb = body(a)
        els = [[lo, hi, sb, False, a] for lo, hi, _, r in _intervals(cm, 1.0, 0.0) if float(r) > r_ax + 1.0]
        for j, f, rel in rows:
            try:
                cf = cdb.of(instances[j.b].part, scope)[j.cb]
            except Exception:
                continue
            Af = _unit(np.asarray(j.axis, float))
            if abs(float(Af @ Am)) < 0.99:
                continue
            iv = _intervals(cf, 1.0 if float(Af @ Am) >= 0 else -1.0, float((np.asarray(j.point, float) - Pm) @ Am))
            lo, hi = min(x[0] for x in iv), max(x[1] for x in iv)
            if rel is not None and rel.kind == "cyl":
                els.append([lo, hi, body(j.b), True, j.b])  # (threaded on: it could slide)
            elif f in ("fixed", "rev"):
                els.append([lo, hi, sb, False, j.b])        # (along the shaft it goes with it)
        els.sort(key=lambda e: e[0] + e[1])
        runs, run = [], []
        for e in els:
            if run and e[0] - max(x[1] for x in run) > PACK_GAP:
                runs.append(run)
                run = []
            run.append(e)
        if run:
            runs.append(run)
        for run in runs:
            where = collections.defaultdict(list)
            for n, e in enumerate(run):
                where[e[2]].append(n)
            held = set()                                    # (the pieces the shaft cannot slide against)
            for X, at in where.items():
                for n in range(at[0] + 1, at[-1]):
                    Y = run[n][2]
                    if Y != X and sb in (X, Y):
                        held.add(Y if X == sb else X)
            for e in run:
                if e[3] and e[2] in held and (a, e[4]) not in out:
                    out.append((a, e[4]))
    return out


class Mechanism:
    """Bodies, joints and meshes of one model, as built."""

    def __init__(self, instances, scope, joints, an, gears: Gears | None = None, ground: int | None = None,
                 fixed_groups=(), sliders=(), skip_meshes=(), screws=(), sliding=(), belts=(), apart=(),
                 keep=(), struts=(), rails=()):
        """fixed_groups: sets of instances that are one piece though no connector joins them; sliders:
        (moving instance, static instance, direction, point, lo, hi[, kind]) - both for the insides of parts
        that LDraw gives as one assembly (a linear actuator's piston in its body); lo and hi None: a slider
        with no ends. screws: Screw records by part - an actuator's input turns in its body and its piston
        goes out by the screw's lead per turn. apart: instances that are one piece with nothing by their
        connectors - a driving ring, which slides on its joiner (given as a slider). keep: parts of slim
        shafts that are bodies all the same (made to slide in their holes: motion._followers). rails: parts that
        slide on two or more parallel shafts at once (an outrigger on its two axles, asked to slide): a body of
        their own as `sliding`'s are, their travel ending where a shaft would come out of its hole."""
        self.instances, self.scope, self.an = instances, scope, an
        self._keep = set(keep)
        # parts said to slide on rails (what a string lifts: a gate, a lift's car): held to the rest by
        # shafts in round holes on parallel lines only, they are a body of their own - where two such lines
        # otherwise make two parts one (what they could slide along their shafts is taken for play)
        self._rails = set(rails)
        self._sliding = set(sliding) | self._rails
        self._not_ground = set(sliding) | self._rails   # (what a string lifts is never what stands still)
        self.gears = gears or Gears(an)
        n = len(instances)
        self.parts = [k for k, i in enumerate(instances) if i.role in ("part", "chain")]
        d = DSU(n)
        # each time two pieces were made one, in order, and why (why_rigid: a crank one piece with its frame
        # says by what - "neither can turn as the model stands" named no joint, and a designer had a handle's
        # pin down in the plate under it; round 33); and every fixed joint, for the shortest chain of them
        self._merges, self._fixed_js = [], []
        rels = []
        self.not_simulated = []
        # (the same for a shortcut part that holds a motor or an actuator as a subfile: its title says so too)
        self.motors = {k for k in self.parts if is_motor(an.title_of(instances[k], scope))}
        # (an actuator's input is not one: it is the screw itself, and turns with the axle in it. Nor are its
        # body and its piston, where the screw is a piece of its own: their cross holes grip like any other -
        # an actuator hung on an axle through its body's cross hole, the axle locked in two cross-hole bricks,
        # is held stiff, and was taken to swing)
        self.motors -= {x for sc in screws for x in (sc.pa, sc.pb, sc.pc)}
        bores = {frozenset((sc.pb, sc.pc)) for sc in screws}
        kind = lambda k: an.kind_of(instances[k], scope).kind
        _grip: dict = {}

        def grips(k):
            if k not in _grip:
                from .catalog import rebrickable_names
                from .ldraw import base_name as _bn
                stem = _bn(instances[k].part).removesuffix(".dat").lower()
                names = rebrickable_names()
                # LDraw's title, and Rebrickable's name where there is one (it says "with Friction Ridges" for
                # the long pin with stop bush and the pin hubs, whose LDraw titles do not)
                t = an.title_of(instances[k], scope).lower() + " | " + \
                    (names.get(stem) or names.get(stem.rstrip("abcdef")) or "").lower()
                _grip[k] = (("friction" in t or "pin ridges" in t) and "without friction" not in t) or \
                    "pin long with stop bush" in t
            return _grip[k]

        def hinge_brick(k):
            # a hinge brick or plate whose two halves turn on a peg (3830/3831, 3937/3938's kin): the title says so
            return "hinge brick" in an.title_of(instances[k], scope).lower()
        self.grips = grips
        self.sleeves = []                   # (bar, sleeve): square bars taken to slide in their square sleeves
        self.telescopes = []                # (axle, sleeve, (in, out)): axles in sliding axle holes; LDU they can still go

        def square(j):
            try:
                secs = [an.cdb.of(instances[k_].part, scope)[c_].secs for k_, c_ in ((j.a, j.ca), (j.b, j.cb))]
                return all(sc_ and all(_shape(sh) == "S" for sh, _, _ in sc_) for sc_ in secs)
            except Exception:
                return False
        joined = set()
        # a shock absorber's rod in its cylinder, a pneumatic piston in its body: the slider with its stroke (and
        # its spring) is what joins the two, whatever the part data makes of the fit - the old 9L shock
        # absorber's rod 2910 has a square peg in the square bore of 2909, "a bar in its sleeve", which stays
        # where it is put: every corner of 8880's suspension was locked by its own shock absorbers
        # (`struts`: those pairs, two parts of the file each. Not every slider: a driving ring on its joiner is
        # one too, and the joint between those two is what makes the ring turn with its shaft)
        struts_ = {frozenset(int(x_) for x_ in p_) for p_ in struts}
        on_shaft = collections.defaultdict(list)
        for j in joints:
            f = joint_freedom(j, instances, scope, an.cdb)
            if f is None:
                if j.kind == "track":
                    self.not_simulated.append((j.a, j.b))
                continue
            joined.add(frozenset((j.a, j.b)))
            if frozenset((int(j.a), int(j.b))) in struts_:
                continue
            if j.kind == "tyre" and "rim" not in (kind(j.a), kind(j.b)) and kind(j.a) != kind(j.b):
                # a tyre sits on its rim; "tyre" between a tyre and the bearing or axle inside the wheel only
                # says they belong together (42039's wheel bearings: the wheels could not turn)
                continue
            if f == "fixed" and j.lock and j.axis is not None and (j.a in self.motors) != (j.b in self.motors):
                f = "rev"                   # an axle in a motor: the hole is the motor's output and turns in it
            if f in ("fixed", "rev") and j.axis is not None and frozenset((j.a, j.b)) in bores:
                f = "cyl"                   # a piston in its actuator slides, however little of it is still in
            figure = False
            if f == "fixed" and j.axis is not None and j.kind != "fixed":
                # a minifig's arm turns in its shoulder and its hand in the wrist, and stay as they are put
                # (short pegs that read as studs otherwise)
                ta, tb = an.title_of(instances[j.a], scope), an.title_of(instances[j.b], scope)
                if "Minifig" in ta and "Minifig" in tb:
                    pair = {next((w for w in ("Arm", "Hand", "Torso") if f"Minifig {w}" in t_), "") for t_ in (ta, tb)}
                    if pair in ({"Arm", "Torso"}, {"Arm", "Hand"}):
                        f, figure = "rev", True
                if not figure and held_on_the_hand(j, ta, tb):
                    f, figure = "rev", True
            if f == "fixed" and j.kind == "fixed" and j.axis is not None and j.point is not None and \
                    (is_cv(an.title_of(instances[j.a], scope)) or is_cv(an.title_of(instances[j.b], scope))):
                f = "cv"                    # the ball of a CV joint in its cup: it bends, and carries the spin over
            if f == "ball" and j.point is not None and is_cv(an.title_of(instances[j.a], scope)) and \
                    is_cv(an.title_of(instances[j.b], scope)):
                # the wheel spindle's driver 32494 in the portal hub 92909: given as a plain ball in its socket,
                # the wheels of 42110 turned freely on their drive shafts - no wheel drove the engine, and the
                # driver "met" the hub 39 degrees round (its three lugs in the hub's slots are the drive)
                f = "cv"
            if f == "fixed" and j.lock and j.slide and j.axis is not None and j.ca >= 0 and j.cb >= 0 and \
                    j.engage >= TELESCOPE and square(j):
                # a square bar in a square sleeve - an outrigger's rack in its housing, the sections of a crane's
                # arm, of a ladder: made to slide, and kept from turning. (One piece with its sleeve, such a
                # rack was one piece with its own pinion's bearings too: the pinion could not move it, and the
                # two went round together until the rack's housing met the frame)
                f = "pri"
                self.sleeves.append((j.a, j.b))
            lim_ = None
            if f == "fixed" and j.lock and j.kind == "axle" and j.axis is not None and j.ca >= 0 and j.cb >= 0 and \
                    "sliding axle hole" in an.title_of(instances[j.b], scope).lower():
                # half of a telescopic drive shaft (77590: the ball of the 8 mm CV joint, with a sliding axle
                # hole): the axle slides in it and turns with it - from the hole's closed end out to where too
                # little of it is left in to carry a turn. One piece with its sleeve, the shaft from a
                # bulldozer's frame to the tilt of its blade had one length, and the blade could not be
                # lifted: "its parts would have to stretch" at once (42131-1)
                try:
                    ch_ = an.cdb.of(instances[j.b].part, scope)[j.cb]
                    fa_, fb_ = sorted((float(ch_.s0), float(ch_.s0 + ch_.total)))
                    sc_ = float((instances[j.b].m[:3, 3] - np.asarray(j.point, float)) @ _unit(np.asarray(j.axis, float)))
                    lo_, hi_ = sorted((float(j.lo), float(j.hi)))
                    if abs(fb_ - sc_) <= abs(fa_ - sc_):        # (the hole's closed end lies toward +axis)
                        lim_ = (-max(0.0, hi_ - fa_ - TELESCOPE_IN), max(0.0, fb_ - hi_))
                        room_ = (lim_[1], -lim_[0])
                    else:
                        lim_ = (-max(0.0, lo_ - fa_), max(0.0, fb_ - lo_ - TELESCOPE_IN))
                        room_ = (-lim_[0], lim_[1])
                    f = "pri"
                    self.telescopes.append((j.a, j.b, room_))
                except Exception:
                    lim_ = None
            if f == "fixed" and (j.a in apart or j.b in apart):
                continue
            if f in ("fixed", "rev", "cyl") and j.ca >= 0 and j.cb >= 0 and j.axis is not None and \
                    j.point is not None and frozenset((j.a, j.b)) not in bores and j.a not in self._keep:
                on_shaft[(int(j.a), int(j.ca))].append([j, f, None])
                mine_ = on_shaft[(int(j.a), int(j.ca))][-1]
            else:
                mine_ = None
            if f == "fixed":
                self._fixed_js.append((j.a, j.b, j))
                if d.find(j.a) != d.find(j.b):
                    self._merges.append((j.a, j.b, ("joint", j)))
                d.union(j.a, j.b)
            else:
                u = None if f == "ball" or j.axis is None else _unit(np.asarray(j.axis, float))
                ub = None
                if f == "cv":
                    try:
                        u, ub = cv_shafts(j, instances, scope, an.cdb)
                    except Exception:
                        f, u, ub = "ball", None, None      # (no shaft to be read off either half: a ball)
                # (a hinge brick's peg in its socket - 3830 on 3831 - is a hinge, as a click hinge is: a rail depot's
                # doors were read as parts "held by a single pin" and the designer took them for fixed; round 32)
                hb_ = f == "rev" and j.kind == "pin" and hinge_brick(j.a) and hinge_brick(j.b)
                rels.append(Rel(j.a, j.b, f, np.asarray(j.point, float).copy(), u, j.a, j.b, lim=lim_,
                                fric=figure or j.kind in ("bar", "clip", "hinge") or grips(j.a) or grips(j.b),
                                span=(float(j.lo), float(j.hi)), ub=ub,
                                ends=_ends(j, instances, scope, an.cdb) if (f == "cyl" and self._rails) else None,
                                made=("telescope" if lim_ is not None else "sleeve") if f == "pri" else
                                "hinge" if hb_ else j.kind))
                if mine_ is not None:
                    mine_[2] = rels[-1]
        # a constant-velocity joint drawn with its ball out of the middle of its cup: the wheel spindle's driver
        # 32494 in the hub 92909 slides along its slots as the suspension works, and a file draws it where the
        # axle's length puts it - 42110's front drivers 2 LDU off their hubs, the rear ones 4 LDU deep. No joint
        # by the part data then: all four wheels of an all-wheel-drive car turned freely, and none drove the
        # engine
        try:
            import types as _types
            balls_, cups_ = [], []
            for k in self.parts:
                if not is_cv(an.title_of(instances[k], scope)):
                    continue
                R_, t_ = instances[k].m[:3, :3], instances[k].m[:3, 3]
                for c in an.cdb.of(instances[k].part, scope):
                    if c.kind == "gen":
                        (balls_ if c.male else cups_).append((k, R_ @ np.asarray(c.origin, float) + t_))
            for ka, pa_ in balls_:
                for kb, pb_ in cups_:
                    if ka == kb or frozenset((ka, kb)) in joined or ka in apart or kb in apart or \
                            float(np.linalg.norm(pa_ - pb_)) > CV_POSED:
                        continue
                    try:
                        u_, ub_ = cv_shafts(_types.SimpleNamespace(a=ka, b=kb, point=pa_, axis=None), instances, scope, an.cdb)
                    except Exception:
                        continue
                    joined.add(frozenset((ka, kb)))
                    rels.append(Rel(ka, kb, "cv", np.asarray(pa_, float).copy(), u_, ka, kb, made="cv", ub=ub_))
        except Exception:
            pass
        for grp in fixed_groups:
            for k in grp[1:]:
                self._fixed_js.append((grp[0], k, None))
                if d.find(grp[0]) != d.find(k):
                    self._merges.append((grp[0], k, ("piece", None)))
                d.union(grp[0], k)
        # the shafts whose stack is full (packed_on_shafts): motion._followers takes none of them for a piston
        self.packed = packed_on_shafts(on_shaft, instances, scope, an.cdb, d.find)
        for sl_ in sliders:
            a_, b_, u_, p_, lo_, hi_ = sl_[:6]
            rels.append(Rel(a_, b_, "pri", np.asarray(p_, float), _unit(u_), a_, b_, (),
                            None if lo_ is None else (float(lo_), float(hi_)), made=sl_[6] if len(sl_) > 6 else ""))
        for sc in screws:
            # the input turns in the body, on the piston's line; the piston's joint gets its ends - and where
            # the part data has no joint for the piston in its bore (the newer actuators; any, fully out) it is
            # made here
            rels.append(Rel(sc.pa, sc.pc, "rev", np.asarray(sc.p, float), _unit(sc.u), sc.pa, sc.pc, made="actuator"))
            mine = [r for r in rels if {r.pa, r.pb} == {sc.pb, sc.pc} and r.kind in ("cyl", "pri") and r.u is not None
                    and abs(abs(float(r.u @ _unit(sc.u))) - 1.0) < 1e-3]
            if not mine and d.find(sc.pb) != d.find(sc.pc):
                mine = [Rel(sc.pb, sc.pc, "cyl", np.asarray(sc.p, float), _unit(sc.u), sc.pb, sc.pc, made="actuator")]
                rels.append(mine[0])
            for r in mine:
                if r.lim is None and sc.out is not None:
                    lo_, hi_ = -sc.out[0], sc.out[1] - sc.out[0]
                    same = (r.pa == sc.pb) == (float(r.u @ sc.u) > 0)
                    r.lim = (min(lo_, 0.0), max(hi_, 0.0)) if same else (min(-hi_, 0.0), max(-lo_, 0.0))
        self.meshes, self.near = find_meshes(instances, scope, self.gears)
        # rubber belts noted in the model (add_belt): two pulleys whose rims run at one speed
        self.meshes += list(belts)
        if skip_meshes:
            # one pair of gears taken out of mesh: what the rest can do while those two are apart (seating
            # their teeth turns one of them against the other)
            self.meshes = [m for m in self.meshes if frozenset((m.a, m.b)) not in skip_meshes]
        toothed = {m.a for m in self.meshes} | {m.b for m in self.meshes}
        # a rack in mesh with a gear is meant to run: a carriage it sits on, held by two rails in round holes,
        # slides along them like what a string lifts (it was one piece with its frame - "neither can turn")
        self._sliding |= {m.b for m in self.meshes if m.kind == "rack" or (m.kind == "worm" and m.nb_dir is not None)}
        self.follows: dict[int, int] = {}       # a pin or axle (its body's root part) -> a part of the body it rides in
        self._reduce(d, rels, toothed | {k for sc in screws for k in (sc.pa, sc.pb)})
        # bodies
        root = {k: d.find(k) for k in self.parts}
        gone = set(self.follows)
        members = collections.defaultdict(list)
        for k in self.parts:
            members[root[k]].append(k)
        self.pins = {r: members[r] for r in gone}                    # eliminated: root -> its parts
        ids = sorted(r for r in members if r not in gone)
        self.body_parts = {r: members[r] for r in ids}
        self.root = root
        self.rels = []
        seen = {}
        for r in rels:
            a, b = d.find(r.a), d.find(r.b)
            if a == b or a in gone or b in gone:
                continue
            key = (min(a, b), max(a, b), r.kind) + (tuple(np.round(_line(r.p, r.u)[1], 1)) + tuple(np.round(_line(r.p, r.u)[0], 3))
                                                    if r.kind in _AXIAL else tuple(np.round(r.p, 1)))
            if key in seen:
                # the same line again (an axle through three plates): one joint, reaching over all of them
                e = seen[key]
                if r.kind in _AXIAL:
                    ss = [float((r.p + r.u * s_ - e.p) @ e.u) for s_ in r.span] + list(e.span)
                    e.span = (min(ss), max(ss))
                    e.fric = e.fric or r.fric
                    if r.ends is not None:
                        # (one shaft through two holes on the line: the holes it may slide in reach over both)
                        x_ = [float((r.p + r.u * s_ - e.p) @ e.u) for s_ in r.ends]
                        f_, m_ = sorted(x_[:2]), sorted(x_[2:])
                        if e.ends is not None:
                            f_ = [min(f_[0], e.ends[0]), max(f_[1], e.ends[1])]
                            m_ = [min(m_[0], e.ends[2]), max(m_[1], e.ends[3])]
                        e.ends = (f_[0], f_[1], m_[0], m_[1])
                continue
            seen[key] = Rel(a, b, r.kind, r.p, r.u, r.pa, r.pb, r.via, r.lim, r.fric, r.span, r.made, r.ub, r.ends)
            self.rels.append(seen[key])
        if self._rails:
            # a part asked to slide on two or more parallel shafts at once: it goes along them until a shaft
            # would come out of its hole - half a stud of it left in (a mobile crane's outrigger on its two
            # axles: "a slide on two parallel shafts at once is not simulated", round 33)
            rb_ = {d.find(k) for k in self._rails}
            pairs_ = collections.defaultdict(list)
            for r in self.rels:
                if r.kind == "cyl" and {r.a, r.b} & rb_:
                    pairs_[(min(r.a, r.b), max(r.a, r.b))].append(r)
            for rs_ in pairs_.values():
                if len(rs_) < 2 or not all(abs(abs(float(_unit(r.u) @ _unit(rs_[0].u))) - 1.0) < 1e-3 for r in rs_):
                    continue
                for r in rs_:
                    if r.ends is None or r.lim is not None:
                        continue
                    fa, fb, ma, mb = r.ends
                    e_ = min(RAIL_IN, 0.5 * (fb - fa), 0.5 * (mb - ma))
                    r.lim = (min(fa - mb + e_, 0.0), max(fb - ma - e_, 0.0))
                    r.rails = True
                    r.rail_in = round(float(e_), 1)
        self.mesh_bodies = [(m, d.find(m.a), d.find(m.b)) for m in self.meshes if d.find(m.a) != d.find(m.b)]
        self._centre_gears()
        self.screws, self.screws_stuck = [], []
        for sc in screws:
            a, b = d.find(sc.pa), d.find(sc.pb)
            if a == b or a == d.find(sc.pc) or a in gone or b in gone:
                self.screws_stuck.append(sc)       # the input is fixed to its own body or piston: it cannot turn
                continue
            rel = next((r for r in self.rels if {r.pa, r.pb} == {sc.pb, sc.pc} and r.kind in ("cyl", "pri")), None)
            self.screws.append(Screw(a, b, np.asarray(sc.p, float), _unit(sc.u), sc.lead, sc.pa, sc.pb, sc.pc, rel, sc.out))
        self._snap()
        # every assembly that is joined up in itself has its own ground (a file may hold two models, or a
        # model and its loose accessories): what its other bodies move against
        ix = {b: i for i, b in enumerate(ids)}
        cd = DSU(len(ids))
        for r in self.rels:
            cd.union(ix[r.a], ix[r.b])
        for _, a, b in self.mesh_bodies:
            cd.union(ix[a], ix[b])
        for sc in self.screws:
            cd.union(ix[sc.a], ix[sc.b])
        comps = collections.defaultdict(list)
        for b in ids:
            comps[cd.find(ix[b])].append(b)
        tooth_bodies = {d.find(k) for k in toothed}
        asked = self.body_of(ground) if ground is not None and ground in root else None
        self.ground_of, self.grounds = {}, set()
        self.ground, biggest = -1, -1
        for cs in comps.values():
            g0 = asked if asked in cs else self._pick_ground(cs, members, tooth_bodies)
            for b in cs:
                self.ground_of[b] = g0
            if g0 != -1:
                self.grounds.add(g0)
            n = sum(len(members[b]) for b in cs)
            if n > biggest:
                biggest, self.ground = n, g0
        # a shaft with gears on it that nothing holds: taken to turn in place about its gears' axis
        self.assumed = []
        held = {r.a for r in self.rels} | {r.b for r in self.rels}
        for m, a, b in self.mesh_bodies:
            for body, part, o, u in ((a, m.a, m.oa, m.ua), (b, m.b, m.ob, m.ub)):
                if body in held or body in self.grounds:
                    continue
                held.add(body)
                # ... and a rack nothing guides, to slide along its length
                kind = "pri" if ((m.kind == "rack" or m.nb_dir is not None) and part == m.b) else "rev"
                self.rels.append(Rel(body, self.ground_of.get(body, -1), kind, np.asarray(o, float), _unit(u), part, part))
                self.assumed.append(part)
        self.c0 = {r: np.mean([instances[k].m[:3, 3] for k in members[r]], axis=0) for r in ids}
        self._groups = None
        # ("spin", body, other body, point, point): bodies the faces round them keep from swinging on the one
        # pin they hang on - they turn about that line only as the other body does (motion.build finds them)
        self.face_locks = []
        # each body's parts (with the pins riding in it) as weights: mass in g, centre, and a spread of points
        from .physics import part_mass
        self.weights = collections.defaultdict(list)
        # each body's inertia as a 6 x 6 form on its twist (LC * angular velocity, velocity of its reference
        # point), as built: kinetic energy = half twist' K twist. From every corner point of every part's
        # mesh, taken as carrying its mass evenly (a handful of points would make a wheel lopsided).
        self.K0 = {}
        skew = lambda v: np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        for k in self.parts:
            b = self.body_of(k)
            f = scope.flat(instances[k].part) if scope is not None else an.lib.flat(instances[k].part)
            if b is None or f is None or not len(f.tris):
                continue
            V = f.tris.reshape(-1, 3) @ instances[k].m[:3, :3].T + instances[k].m[:3, 3]
            m_ = part_mass(f)
            self.weights[b].append((m_, V.mean(0)))
            r = V - self.c0[b]
            S2 = r.T @ r / len(r)
            rb = r.mean(0)
            K = np.zeros((6, 6))
            K[:3, :3] = (np.trace(S2) * np.eye(3) - S2) / (LC * LC)
            K[:3, 3:] = skew(rb) / LC
            K[3:, :3] = -skew(rb) / LC
            K[3:, 3:] = np.eye(3)
            self.K0[b] = self.K0.get(b, 0) + max(m_, 1e-3) * K
        self.K0s = {}                           # ... and its root, for telling how much each body moves
        for b, K in self.K0.items():
            wv, U = np.linalg.eigh((K + K.T) / 2)
            self.K0s[b] = (U * np.sqrt(np.maximum(wv, 0.0))) @ U.T

    def _snap(self):
        """Joints of one body that lie on one line within slop are put on exactly one line. A hand-posed file
        has a shaft's two bearings a degree apart, or a shaft made of three axles and two joiners with a kink:
        real bricks give way and it turns; exact arithmetic would call it locked."""
        by = collections.defaultdict(list)
        for r in self.rels:
            if r.kind in _AXIAL:
                by[r.a].append(r); by[r.b].append(r)
        for b in sorted(by, key=lambda x: len(by[x])):
            rs = by[b]
            if len(rs) < 2:
                continue
            dd = DSU(len(rs))
            for i in range(len(rs)):
                for k in range(i + 1, len(rs)):
                    if _coaxial(rs[i], rs[k]):
                        dd.union(i, k)
            cl = collections.defaultdict(list)
            for i in range(len(rs)):
                cl[dd.find(i)].append(rs[i])
            for grp in cl.values():
                if len(grp) < 2:
                    continue
                u0 = _unit(grp[0].u)
                us = [_unit(r.u) * (1.0 if float(_unit(r.u) @ u0) >= 0 else -1.0) for r in grp]
                u = _unit(np.sum(us, axis=0))
                c = np.mean([r.p for r in grp], axis=0)
                if all(abs(abs(float(_unit(r.u) @ u)) - 1) < 1e-12 and
                       float(np.linalg.norm((r.p - c) - u * float((r.p - c) @ u))) < 1e-9 for r in grp):
                    continue
                for r in grp:
                    r.p = c + u * float((r.p - c) @ u)
                    r.u = u * (1.0 if float(_unit(r.u) @ u) >= 0 else -1.0)

    def _pick_ground(self, ids, members, toothed=()):
        """What an assembly's bodies move against: the one with most parts among those carrying joints on
        more than one line (a shaft or a wheel has one line, a frame has many); else the one with a motor; else
        the biggest that is not a gear's own body. Gears with no frame at all (a train laid out before its
        frame is built) get no ground body: -1, and each turns in place."""
        if not ids:
            return -1
        # (what a string lifts on its rails is not what stands still, however many parts it has)
        if getattr(self, "_not_ground", None):
            rest_ = [r for r in ids if not any(k in self._not_ground for k in members[r])]
            if rest_:
                ids = rest_
        mine = set(ids)
        lines = collections.defaultdict(list)
        for r in self.rels:
            if r.a not in mine:
                continue
            for b in (r.a, r.b):
                if r.kind not in _AXIAL:
                    lines[b].append(None)
                elif not any(q is not None and _coaxial(r, q) for q in lines[b]):
                    lines[b].append(r)
        # a body that is nothing but toothed parts - a gear, a differential's housing - is what turns, however
        # many lines its joints lie on: a housing has two (its axles' and its planet's pin), and a one-piece
        # frame with both axles in line has one - the housing was taken to stand still, the frame "turned
        # freely" round it and the wheels ran against each other (a differential in a 5 x 7 frame, 7 parts)
        def gear_only(r):
            try:
                return all(self.gears.of(self.instances[k], self.scope) is not None for k in members[r])
            except Exception:
                return False
        frames = [r for r in ids if len(lines[r]) >= 2 and not gear_only(r)]
        # what stands on the table is the frame when it is at least as big as anything with several joint lines:
        # a fixed sun gear's block under an arm that turns about it (the arm has the two lines). Not a wheel or
        # a shaft that happens to be lowest (round about its one line) - and not a dozer's blade resting on the
        # ground beside a bigger chassis on wheels (on 355 official models a looser rule - a quarter of the
        # size - moved the frame to such a part in a dozen of them)
        try:
            flat_of = (lambda k: self.scope.flat(self.instances[k].part)) if self.scope is not None else \
                (lambda k: self.an.lib.flat(self.instances[k].part))
            corners = {}

            def box(k):
                if k not in corners:
                    f = flat_of(k)
                    if f is None or not len(f.tris):
                        corners[k] = None
                    else:
                        lo, hi = f.bbox()
                        c = np.array([[x, yy, z] for x in (lo[0], hi[0]) for yy in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                        corners[k] = c @ self.instances[k].m[:3, :3].T + self.instances[k].m[:3, 3]
                return corners[k]
            low_ = {r: max((float(box(k)[:, 1].max()) for k in members[r] if box(k) is not None), default=-1e18) for r in ids}
            floor_ = max(low_.values())

            def round_about(r):
                ln = next((q for q in lines[r] if q is not None), None)
                if ln is None:
                    return False
                u = _unit(ln.u)
                e1 = _unit(np.cross(u, [1.0, 0, 0] if abs(u[0]) < 0.9 else [0, 1.0, 0]))
                e2 = np.cross(u, e1)
                for k in members[r]:
                    c = box(k)
                    if c is None:
                        continue
                    d = c - ln.p
                    a, b = d @ e1, d @ e2
                    wa, wb = float(a.max() - a.min()), float(b.max() - b.min())
                    if max(wa, wb) > 1.25 * max(min(wa, wb), 1.0) or abs(float(a.max() + a.min())) > 8.0 or abs(float(b.max() + b.min())) > 8.0:
                        return False
                return True
            def foot(r):
                pts = [box(k)[box(k)[:, 1] >= floor_ - 2.0][:, [0, 2]] for k in members[r] if box(k) is not None]
                return np.vstack([p for p in pts if len(p)]) if any(len(p) for p in pts) else np.zeros((0, 2))

            def footed(r):
                # it rests on a face, not on the tip of an axle: its lowest points spread a stud each way
                pts = foot(r)
                return len(pts) >= 3 and float(np.ptp(pts[:, 0])) >= 19.0 and float(np.ptp(pts[:, 1])) >= 19.0

            def base_like(r):
                # ... and under a fair share of the model: a base, not a bogie that happens to hang lowest
                # (8285's rear suspension, 69 parts under a 916-part chassis whose wheels the file does not join)
                pts = foot(r)
                al = np.vstack([box(k)[:, [0, 2]] for r2 in ids for k in members[r2] if box(k) is not None])
                whole = float(np.ptp(al[:, 0])) * float(np.ptp(al[:, 1]))
                return whole <= 1.0 or float(np.ptp(pts[:, 0])) * float(np.ptp(pts[:, 1])) >= 0.15 * whole
            big = max((len(members[r]) for r in frames), default=0)
            in_sleeve = {a_ for a_, _ in self.sleeves}
            # (a gear alone on its shaft is round about its line and so no frame; a sun gear fixed to a block is)
            def racked(r):
                # a rack in mesh is taken to slide past its gear when nothing else guides it: the body it is on
                # cannot then be what stands still (a trailer's leg on its rack and pinion)
                for k in members[r]:
                    if k in in_sleeve:                   # (guided: it is its sleeve's body that it slides in)
                        continue
                    g_ = self.gears.of(self.instances[k], self.scope)
                    if g_ is not None and g_.kind == "rack":
                        return True
                return False
            ok_ = lambda r: (len(lines[r]) >= 2 or (len(lines[r]) == 1 and not round_about(r))) and footed(r) and \
                not racked(r) and not gear_only(r)
            on_floor = [r for r in ids if low_[r] >= floor_ - 2.0]
            total = sum(len(members[r]) for r in ids)
            if len(on_floor) == 1 and ok_(on_floor[0]) and len(members[on_floor[0]]) >= max(3, 0.03 * total) \
                    and base_like(on_floor[0]):
                # the one thing that stands on the table carries all the rest: a carousel's base under a
                # platform three times its size, a crane's foot under its jib (a car stands on four wheels:
                # several bodies on the floor say nothing, and the rule below decides)
                return on_floor[0]
            # (a body on one joint line counts here only when it is also the bulkier: a crank's shaft with its
            # gear, bushes and handle is six parts to a side frame's three beams, and hangs lowest while the model
            # has no wheels yet - it was taken for what the half-built crane stood on, and the chassis "turned")
            def bulk(r):
                v = 0.0
                for k in members[r]:
                    f = flat_of(k)
                    if f is not None and len(f.tris):
                        lo_b, hi_b = f.bbox()
                        v += float(np.prod(np.maximum(hi_b - lo_b, 1.0)))
                return v
            bulk_frames = max((bulk(r) for r in frames), default=0.0)
            stand = [r for r in on_floor if len(members[r]) >= big and ok_(r)
                     and (len(lines[r]) >= 2 or bulk(r) >= bulk_frames)]
            if stand:
                return max(stand, key=lambda r: (len(members[r]), len(lines[r])))
            # a vehicle stands on its wheels: what most of them turn on is what stands - a dump truck's chassis
            # under a bed that has more parts than it. (Wheels on steering knuckles or on two bogies name no one
            # body, and the rule below decides as before.)
            wheels = [r for r in on_floor if len(lines[r]) == 1 and round_about(r)]
            if len(wheels) >= 2:
                on = collections.Counter()
                wset = set(wheels)
                for q in self.rels:
                    for w_, h_ in ((q.a, q.b), (q.b, q.a)):
                        if w_ in wset and h_ in mine and h_ not in wset:
                            on[(h_, w_)] = 1
                cnt = collections.Counter(h_ for h_, _ in on)
                if cnt:
                    h0 = max(cnt, key=lambda h_: (cnt[h_], len(members[h_])))
                    if cnt[h0] >= 2 and cnt[h0] > len(wheels) / 2 and len(lines[h0]) >= 2 \
                            and len(members[h0]) >= max(3, 0.1 * total):
                        return h0
        except Exception:
            pass
        if frames:
            return max(frames, key=lambda r: (len(members[r]), len(lines[r])))
        withm = [r for r in ids if any(k in self.motors for k in members[r])]
        if withm:
            return max(withm, key=lambda r: len(members[r]))

        def vol(r):
            v = 0.0
            for k in members[r]:
                f = self.scope.flat(self.instances[k].part) if self.scope is not None else self.an.lib.flat(self.instances[k].part)
                if f is not None and len(f.tris):
                    lo, hi = f.bbox()
                    v += float(np.prod(np.maximum(hi - lo, 1.0)))
            return v
        plain = [r for r in ids if r not in toothed and not gear_only(r)]
        if not plain:
            return -1

        def lowest(r):
            y = -1e18
            for k in members[r]:
                f = self.scope.flat(self.instances[k].part) if self.scope is not None else self.an.lib.flat(self.instances[k].part)
                if f is not None and len(f.tris):
                    lo, hi = f.bbox()
                    c = np.array([[x, yy, z] for x in (lo[0], hi[0]) for yy in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                    y = max(y, float((c @ self.instances[k].m[:3, :3].T + self.instances[k].m[:3, 3])[:, 1].max()))
            return y
        # what stands on the table is the frame (a jib on a small base: the base, though the jib is bigger)
        low = {r: lowest(r) for r in plain}
        floor = max(low.values())
        down = [r for r in plain if low[r] >= floor - 2.0]
        return max(down, key=vol)

    # ---------------------------------------------------------------- bodies
    def _reduce(self, d, rels, toothed):
        """Merge what cannot move against each other and take out the pins: a body with nothing on it further
        than a bush from the one line all its joints lie on only spins in its holes; the bodies it joins turn
        about that line against each other."""
        tooth_root = lambda: {d.find(k) for k in toothed}
        thin = self.thin

        thin_memo: dict = {}
        for _ in range(200):
            changed = False
            pair = collections.defaultdict(list)
            for r in rels:
                a, b = d.find(r.a), d.find(r.b)
                if a != b:
                    pair[(min(a, b), max(a, b))].append(r)
            for (a, b), rs in pair.items():
                if d.find(a) == d.find(b):
                    continue
                reps = []
                for r in rs:
                    if r.kind in _AXIAL and not any(_coaxial(r, q) for q in reps):
                        reps.append(r)
                lines = [_line(r.p, r.u) for r in reps]
                balls = [r.p for r in rs if r.kind not in _AXIAL]
                off = lambda p, ln: float(np.linalg.norm((p - ln[1]) - ln[0] * float((p - ln[1]) @ ln[0])))
                rigid = len(lines) >= 2 or (lines and any(off(p, lines[0]) > 1.5 for p in balls))
                if rigid and self._sliding and not balls and all(r.kind == "cyl" for r in rs) and \
                        all(abs(abs(float(ln[0] @ lines[0][0])) - 1.0) < 1e-3 for ln in lines) and \
                        {d.find(k_) for k_ in self._sliding} & {d.find(a), d.find(b)}:
                    rigid = False                        # (it slides on these: one freedom left, along them)
                if not rigid and len(balls) >= 3:
                    B = np.array(balls)
                    rigid = np.linalg.matrix_rank(B[1:] - B[0], tol=1.0) >= 2
                if rigid:
                    if getattr(self, "_merges", None) is not None:
                        self._merges.append((a, b, ("lines", reps + [r for r in rs if r.kind not in _AXIAL])))
                    d.union(a, b)
                    changed = True
            if changed:
                continue
            by = collections.defaultdict(list)
            for r in rels:
                a, b = d.find(r.a), d.find(r.b)
                if a != b:
                    by[a].append((b, r)); by[b].append((a, r))
            members = collections.defaultdict(list)
            for k in self.parts:
                members[d.find(k)].append(k)
            tr = tooth_root()
            taken = set()
            new = []
            for b, lst in by.items():
                if b in self.follows or b in tr or b in taken or any(o in taken for o, _ in lst):
                    continue
                if any(r.kind not in _AXIAL for _, r in lst) or any(o in self.follows for o, _ in lst):
                    continue
                if any(str(r.made).startswith("ring") for _, r in lst):
                    # a shaft that carries a driving ring takes the ring round with it: no bare shaft passing
                    # through (slim, it was made one with the frame, and the ring left turning on it by itself)
                    continue
                if any(r.made == "telescope" for _, r in lst):
                    # the axle of a telescopic shaft slides in its sleeve from one end of its travel to the
                    # other: no bare shaft that rides wherever its holes go
                    continue
                ln = _line(lst[0][1].p, lst[0][1].u)
                if not all(_coaxial(lst[0][1], r) for _, r in lst[1:]):
                    continue
                if self._keep and any(k_ in self._keep for k_ in members[b]):
                    continue
                key = (b, len(members[b]))
                if key not in thin_memo:
                    thin_memo[key] = thin(members[b], ln)
                if not thin_memo[key]:
                    continue
                # it rides in the body it is clicked into (else the one that holds it in most holes)
                cnt = collections.Counter()
                rev = collections.Counter()
                for o, r in lst:
                    cnt[o] += 1
                    rev[o] += r.kind == "rev"
                order = sorted(cnt, key=lambda o: (-rev[o], -cnt[o], o))
                host = order[0]
                self.follows[b] = members[host][0]
                taken.add(b)
                kind_to = {o: ("rev" if rev[o] else "cyl") for o in cnt}
                for o in order[1:]:
                    r0 = next(r for oo, r in lst if oo == o)
                    k = "cyl" if kind_to[host] == "cyl" and kind_to[o] == "cyl" else "rev"
                    other = lambda r_, body: r_.b if d.find(r_.a) == body else r_.a
                    rh = next(r for oo, r in lst if oo == host)
                    new.append(Rel(members[host][0], members[o][0], k, r0.p, r0.u, other(rh, b), other(r0, b),
                                   tuple(members[b]), fric=rh.fric or r0.fric or any(self.grips(x) for x in members[b]),
                                   span=r0.span))
                changed = True
            if taken:
                rels[:] = [r for r in rels if d.find(r.a) not in taken and d.find(r.b) not in taken] + new
            if not changed:
                break

    def thin(self, parts, ln, limit=THIN) -> bool:
        """Does nothing of these parts stand further than a bush from the line? (a pin, an axle, a link)"""
        inst, scope = self.instances, self.scope
        u, q = ln
        for k in parts:
            f = scope.flat(inst[k].part) if scope is not None else self.an.lib.flat(inst[k].part)
            if f is None or not len(f.tris):
                continue
            V = f.tris.reshape(-1, 3) @ inst[k].m[:3, :3].T + inst[k].m[:3, 3] - q
            if float(np.linalg.norm(V - np.outer(V @ u, u), axis=1).max()) > limit:
                return False
        return True

    def _centre_gears(self):
        """A gear drawn a step of the grid off the line its shaft turns about (analysis.DRAWN_OFF: the joint is
        read as meant) is on that line all the same. Left where it is drawn its centre goes round the shaft, and
        the ratio with it - a 24-tooth gear 2 LDU off its axle turned 126 degrees for a turn of the 8-tooth one
        in mesh with it, where it turns 120. The mesh is taken about the shaft's line (a copy of it: the mesh
        as found is other analyses' too)."""
        from dataclasses import replace
        from .analysis import DRAWN_OFF
        lines = collections.defaultdict(list)
        for r in self.rels:
            if r.kind in ("rev", "cyl") and r.u is not None:
                lines[r.a].append(r); lines[r.b].append(r)
        moved, self.centred = {}, []

        def on_its_shaft(body, o, u):
            best = None
            for r in lines.get(body, ()):
                if abs(float(r.u @ u)) < 0.995:
                    continue
                w = np.asarray(o, float) - r.p
                lat = w - r.u * float(w @ r.u)
                e = float(np.linalg.norm(lat))
                if 0.05 < e <= DRAWN_OFF and (best is None or e < best[0]):
                    best = (e, lat)
                elif e <= 0.05:
                    return None                         # (on one of its lines as drawn: nothing to put right)
            return None if best is None else np.asarray(o, float) - best[1]
        out = []
        for m, a, b in self.mesh_bodies:
            if m.how in ("parallel", "crossed", "worm") and m.kind != "rack":
                oa, ob = on_its_shaft(a, m.oa, m.ua), (on_its_shaft(b, m.ob, m.ub) if m.nb_dir is None else None)
                if oa is not None or ob is not None:
                    m2 = replace(m, oa=m.oa if oa is None else oa, ob=m.ob if ob is None else ob)
                    moved[id(m)] = m2
                    self.centred += [k for k, o in ((m.a, oa), (m.b, ob)) if o is not None and k not in self.centred]
                    m = m2
            out.append((m, a, b))
        if moved:
            self.mesh_bodies = out
            self.meshes = [moved.get(id(m), m) for m in self.meshes]

    def body_of(self, part: int) -> int | None:
        """The body a part belongs to (a pin: the body it rides in); None for a part that is not in the model's
        joint graph at all."""
        r = self.root.get(part)
        seen = 0
        while r in self.follows and seen < 50:
            r = self.root.get(self.follows[r])
            seen += 1
        return r if r in self.body_parts else None

    def is_pin(self, part: int) -> bool:
        return self.root.get(part) in self.follows

    def all_parts(self, body: int) -> list[int]:
        """A body's parts with the pins and axles that ride in it."""
        by = self.__dict__.get("_pins_by_body")
        if by is None:
            # (each pin's body found once - the bodies and pins stand as made: a campus of 375,000 parts asked this
            # 23,000 times, and each time went through its 2,600 pins: 60 million lookups, 28 s; round 36)
            by = collections.defaultdict(list)
            for r, ps in self.pins.items():
                by[self.body_of(ps[0])].append(ps)
            self._pins_by_body = by
        out = list(self.body_parts.get(body, []))
        for ps in by.get(body, ()):
            out += ps
        return sorted(out)

    # ---------------------------------------------------------------- groups
    def groups(self) -> list["Group"]:
        """Sets of bodies tied to each other by joints or meshes other than through the ground."""
        if self._groups is not None:
            return self._groups
        ids = [b for b in self.body_parts if b not in self.grounds]
        idx = {b: i for i, b in enumerate(ids)}
        d = DSU(len(ids))
        touched = set()
        for r in self.rels:
            touched.add(r.a); touched.add(r.b)
            if r.a in idx and r.b in idx:
                d.union(idx[r.a], idx[r.b])
        for m, a, b in self.mesh_bodies:
            touched.add(a); touched.add(b)
            if a in idx and b in idx:
                d.union(idx[a], idx[b])
        for sc in self.screws:
            if sc.a in idx and sc.b in idx:
                d.union(idx[sc.a], idx[sc.b])
        for lk in self.face_locks:
            if lk[1] in idx and lk[2] in idx:
                d.union(idx[lk[1]], idx[lk[2]])
        comp = collections.defaultdict(list)
        for b in ids:
            if b in touched:
                comp[d.find(idx[b])].append(b)
        self.loose = [b for b in ids if b not in touched]
        self.still = set()          # bodies found rigid with the ground by the numbers
        self._whole = []            # the groups before the rigid ones were taken out (to say why one is rigid)
        out = []
        for bs in comp.values():
            s = set(bs)
            rels = [r for r in self.rels if r.a in s or r.b in s]
            meshes = [(m, a, b) for m, a, b in self.mesh_bodies if a in s or b in s]
            g = Group(self, bs, rels, meshes)
            g.locks += [lk for lk in self.face_locks if lk[1] in s]
            g.tied = any(r.a not in s or r.b not in s for r in rels) or any(a not in s or b not in s for _, a, b in meshes)
            self._whole.append(g)
            if g.tied and g.n <= 6000:
                g.still_idle()
                out += self._split(g)
            else:
                out.append(g)
        out.sort(key=lambda g: -len(g.bodies))
        self._groups = out
        return out

    def _split(self, g):
        """Bodies of a group that cannot move at all - trusses rigid with the frame that the simple merging
        rules did not see - become frame, and what is left falls into smaller groups that are solved on their
        own (a truck's steering, doors and drive train have nothing to do with each other)."""
        N0, _ = g.null0()
        mob = lambda N: {b for b, k in g.col.items() if float(np.abs(N[k:k + 6]).max()) > 1e-7}
        moving = mob(N0) if N0.shape[1] else set()
        if moving and len(moving) < len(g.bodies):
            # a second look a little way along a mix of all the motions: a piston at its dead point stands
            # still only for an instant
            z = N0 @ np.random.default_rng(1).normal(size=N0.shape[1])
            z *= 0.08 * LC / max(float(np.abs(z).max()), 1e-9)
            T, err = g.project(g.advance({}, z, 1.0), None)
            if err < 1e-4:                  # only from a pose that really is on the joints
                J, _, G, _ = g.build(T)
                moving |= mob(g._null(np.vstack([J, G])))
        still = set(g.bodies) - moving
        self.still |= still
        if not moving:
            return []
        if not still:
            return [g]
        ids = sorted(moving)
        idx = {b: i for i, b in enumerate(ids)}
        d = DSU(len(ids))
        for r in g.rels:
            if r.a in idx and r.b in idx:
                d.union(idx[r.a], idx[r.b])
        for m, a, b in g.meshes:
            if a in idx and b in idx:
                d.union(idx[a], idx[b])
        for sc in g.screws:
            if sc.a in idx and sc.b in idx:
                d.union(idx[sc.a], idx[sc.b])
        for lk in g.locks:
            if lk[0] == "spin" and lk[1] in idx and lk[2] in idx:
                d.union(idx[lk[1]], idx[lk[2]])
        comp = collections.defaultdict(list)
        for b in ids:
            comp[d.find(idx[b])].append(b)
        out = []
        for bs in comp.values():
            s = set(bs)
            sub = Group(self, bs, [r for r in g.rels if r.a in s or r.b in s],
                        [(m, a, b) for m, a, b in g.meshes if a in s or b in s])
            sub.locks = [lk for lk in g.locks if (lk[1] in s if lk[0] == "spin" else (lk[1].a in s or lk[1].b in s))]
            sub.idle = [b for b in g.idle if b in s]
            out.append(sub)
        return out

    def group_of(self, body: int) -> "Group | None":
        return next((g for g in self.groups() if body in g.col), None)

    def whole_of(self, body: int) -> "Group | None":
        self.groups()
        return next((g for g in self._whole if body in g.col), None)

    def why_rigid(self, part: int):
        """How `part` came to be one piece with the frame its assembly moves against, as the pieces were made
        one: ("lines", [rels, ...]) - its piece and the frame were held on two lines at once (an axle in a
        round hole and a pin beside it; a ball joint off that line: each turns about its own line, together
        about none), each list one such join of its piece to another, in the order they were made, the last
        the one that made it the frame's;
        ("fixed", [(a, b, joint), ...]) - the shortest chain of fixed joints from it to the frame's core (an
        axle in a cross hole turns with it); None where it is no piece of a frame, or nothing was kept. The
        frame's core: the largest piece its fixed joints alone make."""
        merges = getattr(self, "_merges", None)
        b = self.body_of(part)
        if merges is None or b is None or b not in self.grounds or self.is_pin(part):
            return None
        rk = self.root.get(part)
        members = [x for x in self.parts if self.root.get(x) == rk]
        D = DSU(len(self.instances))
        i = 0
        while i < len(merges) and merges[i][2][0] != "lines":
            D.union(merges[i][0], merges[i][1])
            i += 1
        sets = collections.defaultdict(list)
        for x in members:
            sets[D.find(x)].append(x)
        # (the frame's core: the piece of most bulk, its gears not counted - a crank's gear, axle and arm are
        # more parts than the one Technic brick they turn in)
        toothed = {q.a for q in self.meshes} | {q.b for q in self.meshes}

        def bulk(xs):
            v = 0.0
            for x in xs:
                if x in toothed:
                    continue
                f = self.scope.flat(self.instances[x].part) if self.scope is not None else self.an.lib.flat(self.instances[x].part)
                if f is not None and len(f.tris):
                    lo, hi = f.bbox()
                    v += float(np.prod(np.maximum(hi - lo, 1.0)))
            return v
        core = max(sets.values(), key=lambda xs: (bulk(xs), len(xs), -min(xs)))
        if D.find(part) != D.find(core[0]):
            chain = []
            for a, b_, why in merges[i:]:
                ra, rb = D.find(a), D.find(b_)
                if ra == rb:
                    continue
                mine = D.find(part) in (ra, rb)
                D.union(a, b_)
                if mine:
                    chain.append(why[1])
                    if D.find(part) == D.find(core[0]):
                        return ("lines", chain)
            return None
        # one piece by fixed joints alone: the shortest chain of them to the part of the core most of them hold
        inside = set(core)
        nb = collections.defaultdict(list)
        for a, b_, j in self._fixed_js:
            if a in inside and b_ in inside and a != b_:
                nb[a].append((b_, j))
                nb[b_].append((a, j))
        anchor = max(core, key=lambda x: (len(nb[x]), -x))
        if anchor == part:
            return None
        prev = {part: None}
        todo = collections.deque([part])
        while todo:
            x = todo.popleft()
            if x == anchor:
                break
            for y, j in nb[x]:
                if y not in prev:
                    prev[y] = (x, j)
                    todo.append(y)
        if anchor not in prev:
            return None
        path, x = [], anchor
        while prev[x] is not None:
            x0, j = prev[x]
            path.append((x0, x, j))
            x = x0
        return ("fixed", path[::-1])


class Group:
    """One set of bodies that move together or not at all, against the ground."""

    def __init__(self, mech: Mechanism, bodies, rels, meshes):
        self.mech = mech
        self.bodies = list(bodies)
        self.col = {b: 6 * i for i, b in enumerate(self.bodies)}
        self.rels, self.meshes = rels, meshes
        self.n = 6 * len(self.bodies)
        self._null0 = None
        self.locks = []         # ("turn" | "slide", Rel) or ("spin", body, other body, point, point): held still
        self.idle = []          # bodies whose own spin was locked: (body, what)
        self._no_rough = False  # a sweep that takes its steps as they come (see sweep, _fine)
        self._rough_left = ROUGH_MOST
        self.tied = True
        # an actuator's screw: its piston goes where the screw's turning puts it
        self.screws = [sc for sc in mech.screws if sc.a in self.col or sc.b in self.col]
        self.screws_off = []    # screws taken out for a question ("could this move if the piston stood still?")
        screwed = {id(sc.rel) for sc in self.screws if sc.rel is not None}
        # sliders a spring holds, or a screw nobody modelled (a shock absorber): they move only when driven
        # (not a telescopic shaft's axle in its sleeve: nothing holds that, it goes where the shaft's ends take it)
        self.held = [r for r in rels if r.lim is not None and id(r) not in screwed and r.made != "telescope"
                     and not r.rails]
        self.let_go = []        # ... and those of them let go for a question (a wishbone moved against its spring)
        # what friction costs against what inertia costs: enough that a part on a friction pin is carried
        self._grip = 30.0 * math.sqrt(sum(float(np.trace(mech.K0[b])) for b in self.bodies if b in mech.K0) + 1e-6)

    # -- rows
    def _vel(self, row, b, x, c, g, sign=1.0):
        """add sign * g . (velocity of body b's point at x) to a row; c: the body's reference point."""
        k = self.col.get(b)
        if k is None:
            return
        row[k:k + 3] += (sign / LC) * _cr(x - c, g)
        row[k + 3:k + 6] += sign * g

    def _spin(self, row, b, g, sign=1.0, scale=1.0):
        """add sign * scale * g . (angular velocity of body b, times LC) to a row."""
        k = self.col.get(b)
        if k is not None:
            row[k:k + 3] += sign * scale * g

    @staticmethod
    def _pose(T, b):
        return T.get(b, (I3, Z3))

    def build(self, T):
        """(joint rows, their residuals, gear rows, joint-rate rows) at pose T."""
        c0 = self.mech.c0
        J, res, G, Q, CV = [], [], [], [], []
        ROAD, on_road = [], set()
        self._fric = []                         # (joint, "turn" | "slide" | "ball") each row of Q stands for
        self._fw = []                           # ... and what it is weighted by
        ref = {}
        for b in self.bodies:
            R, t = self._pose(T, b)
            ref[b] = R @ c0[b] + t
        gref = c0.get(self.mech.ground, Z3)
        cen = lambda b: ref.get(b, gref)
        for r in self.rels:
            Ra, ta = self._pose(T, r.a)
            Rb, tb = self._pose(T, r.b)
            pa, pb = Ra @ r.p + ta, Rb @ r.p + tb
            if r.kind in ("ball", "cv"):
                for g in I3:
                    row = np.zeros(self.n)
                    self._vel(row, r.a, pa, cen(r.a), g); self._vel(row, r.b, pb, cen(r.b), g, -1.0)
                    J.append(row); res.append(float(g @ (pa - pb)))
                    q = np.zeros(self.n)
                    self._spin(q, r.a, g); self._spin(q, r.b, g, -1.0)
                    if r.fric:
                        Q.append(q * self._grip); self._fric.append((r, "ball")); self._fw.append(self._grip)
                if r.kind == "cv":
                    # constant velocity: what the two shafts turn against each other lies in the plane that
                    # mirrors one into the other (its normal: the sum of the two shaft directions)
                    nrm = _unit(Ra @ r.u + Rb @ (r.u if r.ub is None else r.ub))
                    row = np.zeros(self.n)
                    self._spin(row, r.a, nrm); self._spin(row, r.b, nrm, -1.0)
                    CV.append(row)
                continue
            ua, ub = Ra @ r.u, Rb @ r.u
            u = _unit(ua + ub)
            e1 = _perp(u)
            e2 = _cr(u, e1)
            for g in ((e1, e2, u) if r.kind == "rev" else (e1, e2)):
                row = np.zeros(self.n)
                # both bodies' speeds at one point - where b's point of the joint now is. Once a slider has
                # gone some way the two points lie that far apart along the axis, and each body's speed at
                # its own point leaves out what a's turning does over that stretch: the pull back onto the
                # joints then works with a slope that is off by the slide times the turning, and from about
                # 90 LDU of slide it no longer closed in but ran away, five times further off at every step
                # (a scissor lift on a rail "could go no further" at a point that moved with the step size)
                self._vel(row, r.a, pb if g is not u else pa, cen(r.a), g); self._vel(row, r.b, pb, cen(r.b), g, -1.0)
                J.append(row); res.append(float(g @ (pa - pb)))
            tilt = _cr(u, ua - ub)
            for e in (e1, e2):
                row = np.zeros(self.n)
                self._spin(row, r.a, e); self._spin(row, r.b, e, -1.0)
                J.append(row); res.append(LC * float(tilt @ e))
            if r.kind == "pri":
                # no turning about the axis either: a direction across it stays the same in both bodies
                row = np.zeros(self.n)
                self._spin(row, r.a, u); self._spin(row, r.b, u, -1.0)
                x0 = _perp(r.u)
                J.append(row); res.append(LC * float(_cr(Ra @ x0, Rb @ x0) @ u) * -1.0)
            else:
                q = np.zeros(self.n)
                self._spin(q, r.a, u); self._spin(q, r.b, u, -1.0)
                # a friction joint stays as it is put unless the motion needs it; a free one too, though far
                # more easily persuaded (a wheel being steered does not start to spin on its axle)
                wt = self._grip * (1.0 if r.fric else 1e-4)
                Q.append(q * wt); self._fric.append((r, "turn")); self._fw.append(wt)
            if r.kind == "cyl" or (r.kind == "pri" and r.lim is None):
                # a shaft does not wander along its hole unless something pushes it: sliding counts as
                # friction does, and is let go only where the motion needs it (a piston, a rack on its guide)
                q = np.zeros(self.n)
                self._vel(q, r.a, pa, cen(r.a), u); self._vel(q, r.b, pb, cen(r.b), u, -1.0)
                Q.append(q * self._grip * 0.3); self._fric.append((r, "slide")); self._fw.append(self._grip * 0.3)
        for m, a, b in self.meshes:
            Ta, Tb = self._pose(T, a), self._pose(T, b)
            row = np.zeros(self.n)
            if m.how == "road":
                # two wheels on the table, the model pushed along: both rims run on it at one speed
                (ca, ta), (cb, tb) = m.road(Ta, Tb)
                self._vel(row, a, ca, cen(a), ta); self._vel(row, b, cb, cen(b), tb, -1.0)
                G.append(row)
                # ... in a straight line, on the flat: nothing steers and nothing springs meanwhile - each
                # wheel's axle stays where it is and the wheel turns about it. (Left free, a steered and driven
                # wheel rolls a little round its kingpin as it steers: the steering was one more way for the
                # engine to turn with the input standing, and a four-wheel drive's table "neutral" in every row)
                for w, o_, u_, T_ in ((a, m.oa, m.ua, Ta), (b, m.ob, m.ub, Tb)):
                    if w in on_road or self.col.get(w) is None:
                        continue
                    on_road.add(w)
                    o_ = np.asarray(o_, float) if T_ is None else T_[0] @ np.asarray(o_, float) + T_[1]
                    u_ = _unit(np.asarray(u_, float) if T_ is None else T_[0] @ np.asarray(u_, float))
                    p1 = _unit(np.cross(u_, [0.0, 1.0, 0.0] if abs(u_[1]) < 0.9 else [1.0, 0.0, 0.0]))
                    p2 = np.cross(u_, p1)
                    for e_ in np.eye(3):
                        r_ = np.zeros(self.n)
                        self._vel(r_, w, o_, cen(w), e_)
                        ROAD.append(r_)
                    for e_ in (p1, p2):
                        r_ = np.zeros(self.n)
                        self._spin(r_, w, e_)
                        ROAD.append(r_)
                continue
            if m.how == "belt":
                # one chain, one speed: the two rims move alike along its straight run
                c1, c2, t = m.belt(Ta, Tb)
                self._vel(row, a, c1, cen(a), t); self._vel(row, b, c2, cen(b), t, -1.0)
                G.append(row)
                continue
            c, t = m.contact(Ta, Tb)
            if m.how == "worm":
                # the gear's tooth rides the thread: its speed along the worm's axis is the lead per turn
                self._vel(row, b, c, cen(b), t); self._vel(row, a, c, cen(a), t, -1.0)
                k = m.lead / (2 * math.pi) / LC
                self._spin(row, a, t, 1.0, k); self._spin(row, b, t, -1.0, k)
            else:
                self._vel(row, a, c, cen(a), t); self._vel(row, b, c, cen(b), t, -1.0)
            G.append(row)
        G += CV                                 # (after the meshes: a mesh's row keeps the mesh's index)
        G += ROAD
        for sc in self.screws:
            if any(sc is x for x in self.screws_off):
                continue
            # the nut on its screw: what it goes along the axis against the screw is the lead for each turn it
            # makes against it (v_nut - v_screw = lead / 2 pi x (w_nut - w_screw), all along the axis)
            Ra, ta = self._pose(T, sc.a)
            Rb, tb = self._pose(T, sc.b)
            u = _unit(Ra @ sc.u + Rb @ sc.u)
            row = np.zeros(self.n)
            self._vel(row, sc.b, Rb @ sc.p + tb, cen(sc.b), u); self._vel(row, sc.a, Ra @ sc.p + ta, cen(sc.a), u, -1.0)
            k = sc.lead / (2 * math.pi) / LC
            self._spin(row, sc.b, u, -1.0, k); self._spin(row, sc.a, u, 1.0, k)
            G.append(row)
        for lk in self.locks:
            row = np.zeros(self.n)
            if lk[0] == "spin":
                _, b, o, p1, p2 = lk
                R, t = self._pose(T, b)
                u = _unit(R @ (p2 - p1))
                self._spin(row, b, u); self._spin(row, o, u, -1.0)
            else:
                r = lk[1]
                Ra, ta = self._pose(T, r.a)
                Rb, tb = self._pose(T, r.b)
                u = _unit(Ra @ r.u + Rb @ r.u)
                if lk[0] == "turn":
                    self._spin(row, r.a, u); self._spin(row, r.b, u, -1.0)
                else:
                    self._vel(row, r.a, Ra @ r.p + ta, cen(r.a), u); self._vel(row, r.b, Rb @ r.p + tb, cen(r.b), u, -1.0)
            J.append(row); res.append(0.0)
        z = np.zeros((0, self.n))
        return (np.array(J) if J else z, np.array(res), np.array(G) if G else z, np.array(Q) if Q else z)

    def lock(self, what):
        self.locks.append(what)
        self._null0 = None

    def still_idle(self):
        """Hold still the spins that move nothing: a pin with a ball on its end turning in its hole, a link
        between two balls turning about itself, a round piston turning in its cylinder."""
        mech = self.mech
        J, _, G, _ = self.build({})
        A = np.vstack([J, G])
        for b in self.bodies:
            mine = [r for r in self.rels if b in (r.a, r.b)]
            cands = []
            lines = []
            for r in mine:
                if r.kind not in _AXIAL:
                    continue
                if not any(_coaxial(r, q) for q in lines):
                    lines.append(r)
                    cands.append((_line(r.p, r.u), ("turn", r)))
            balls = [r for r in mine if r.kind == "ball"]
            if any(r.kind == "cv" for r in mine):
                continue                        # a shaft between CV joints turns for a reason
            try:
                if any(mech.gears.of(mech.instances[k_], mech.scope) is not None for k_ in mech.body_parts[b]):
                    # ... and so does a gear, though nothing is in mesh with it yet: an 8-tooth gear is as slim
                    # as a bush, and the shaft of one drawn a plate too high over its rack was "held rigid"
                    continue
            except Exception:
                pass
            if not lines and len(balls) >= 2 and float(np.linalg.norm(balls[1].p - balls[0].p)) > 1.0:
                o = balls[0].b if balls[0].a == b else balls[0].a
                cands.append((_line(balls[0].p, balls[1].p - balls[0].p), ("spin", b, o, balls[0].p, balls[1].p)))
            k = self.col[b]
            c = mech.c0[b]
            for (u, q), lk in cands:
                s = np.zeros(self.n)
                s[k:k + 3] = LC * u
                s[k + 3:k + 6] = np.cross(u, c - q)
                if float(np.linalg.norm(A @ s)) > FREE * float(np.linalg.norm(s)):
                    continue
                if mech.thin(mech.body_parts[b], (u, q), IDLE):
                    self.locks.append(lk)
                    self.idle.append(b)
                    break
        self._null0 = None

    def driver_row(self, T, drv):
        """What "one unit of the driver" is: the driven body itself turning one radian about its joint's axis,
        as seen from the ground - it is the body a hand takes hold of, whatever the part it turns against
        does. (A sprung or screwed slider is the exception: there it is the piston against its cylinder.)"""
        c0 = self.mech.c0
        row = np.zeros(self.n)
        a, b = drv["a"], drv["b"]
        Ra, ta = self._pose(T, a)
        Rb, tb = self._pose(T, b)
        u = _unit(Ra @ drv["u"] + Rb @ drv["u"])
        against = drv.get("rel") is not None and drv["rel"].lim is not None
        if drv["mode"] == "turn":
            self._spin(row, a, u, 1.0, 1.0 / LC)
        else:
            gref = c0.get(self.mech.ground, Z3)
            ca = Ra @ c0[a] + ta if a in self.col else gref
            cb = Rb @ c0[b] + tb if b in self.col else gref
            self._vel(row, a, Ra @ drv["p"] + ta, ca, u)
            if against:
                self._vel(row, b, Rb @ drv["p"] + tb, cb, u, -1.0)
        return row

    def rel_rows(self):
        """How many joint rows build() makes for each relation, in its order (to take one away)."""
        return [3 if r.kind in ("ball", "cv") else 5 if r.kind in ("rev", "pri") else 4 for r in self.rels]

    def _hold_rows(self, hold):
        rows = []
        for b in hold:
            k = self.col.get(b)
            if k is None:
                continue
            for i in range(6):
                row = np.zeros(self.n); row[k + i] = 1.0
                rows.append(row)
        return np.array(rows) if rows else np.zeros((0, self.n))

    @staticmethod
    def _null(A):
        if A.shape[0] == 0:
            return np.eye(A.shape[1])
        if not np.isfinite(A).all():
            return np.zeros((A.shape[1], 0))
        # (as many rows as columns, or more: the right-hand vectors are all there without the square left-hand
        # matrix, which nothing here reads - on a group of 400 bodies it was most of the work)
        full = A.shape[0] < A.shape[1]
        try:
            _, S, Vt = np.linalg.svd(A, full_matrices=full)
        except np.linalg.LinAlgError:
            import scipy.linalg
            _, S, Vt = scipy.linalg.svd(A, full_matrices=full, lapack_driver="gesvd")
        return Vt[int((S > FREE).sum()):].T

    def _held_rows(self, T, drv=None):
        """Rows that keep every sprung or screwed slider where it is, but the one being driven."""
        rows = []
        gref = self.mech.c0.get(self.mech.ground, Z3)
        for r in self.held:
            if drv is not None and r is drv.get("rel"):
                continue
            Ra, ta = self._pose(T, r.a)
            Rb, tb = self._pose(T, r.b)
            u = _unit(Ra @ r.u + Rb @ r.u)
            ca = Ra @ self.mech.c0[r.a] + ta if r.a in self.col else gref
            cb = Rb @ self.mech.c0[r.b] + tb if r.b in self.col else gref
            row = np.zeros(self.n)
            self._vel(row, r.a, Ra @ r.p + ta, ca, u); self._vel(row, r.b, Rb @ r.p + tb, cb, u, -1.0)
            rows.append(row)
        return np.array(rows) if rows else np.zeros((0, self.n))

    def null0(self):
        """Null space at the pose as built (with the joint-rate matrix): what can move at all."""
        if self._null0 is None:
            J, _, G, Q = self.build({})
            N = self._null(np.vstack([J, G]))
            self._null0 = (N, Q)
        return self._null0

    def inertia(self, T):
        """The bodies' kinetic energy as a form on the group's velocities at pose T."""
        K = np.zeros((self.n, self.n))
        for b, k in self.col.items():
            K0 = self.mech.K0.get(b)
            if K0 is None:
                K[k:k + 6, k:k + 6] = 1e-3 * np.eye(6)
                continue
            R = self._pose(T, b)[0]
            R6 = np.zeros((6, 6))
            R6[:3, :3] = R6[3:, 3:] = R
            K[k:k + 6, k:k + 6] = R6 @ K0 @ R6.T
        return K

    def velocity(self, T, drv, hold=(), cache=None, sparse=False):
        """Body velocities per unit of the driver (radian or LDU): of all the motions the joints allow, the
        one with least kinetic energy, friction joints (a friction pin, a clip, a click hinge) moving as
        little as they can.
        sparse: instead, the motion in which nothing moves that need not - what the driver does not force
        along stays where it is, the heavier the surer; what sits on a friction joint is carried. This is what
        "turn this and see what follows" means in an assembly with several things free: a sprocket takes its
        chain and wheel along, and leaves the arm it runs through. Ties (a differential's two wheels) are
        shared evenly. (V, "") or (None, why)."""
        self.last_stuck = []
        if cache is not None:
            N, Q = cache
        else:
            J, _, G, Q = self.build(T)
            N = self._null(np.vstack([J, G, self._hold_rows(hold), self._held_rows(T, drv)]))
        if N.shape[1] == 0:
            return None, "rigid"
        g = N.T @ self.driver_row(T, drv)
        if float(np.linalg.norm(g)) < 1e-7:
            return None, "locked"
        QN = Q @ N if len(Q) else np.zeros((0, N.shape[1]))
        if len(QN):
            # the joint being driven is being turned on purpose: its own friction is no reason to leave it
            mine = np.array([r is drv.get("rel") and m_ == drv["mode"] for r, m_ in self._fric[:len(QN)]])
            QN = QN * (~mine)[:, None]
        K = self.inertia(T)
        KN = N.T @ K @ N
        k = N.shape[1]
        ridge = 1e-9 * float(np.trace(KN) / max(k, 1) + 1e-12) * np.eye(k)
        try:
            y = np.linalg.solve(KN + QN.T @ QN + ridge, g)
        except np.linalg.LinAlgError:
            return None, "locked"
        z = y / float(g @ y)
        if sparse and k > 1:
            # sum over bodies of sqrt(kinetic energy) + friction joints' rates, by reweighted least squares.
            # Each term is the length of a few rows applied to z: a body's six (the root of its inertia times
            # its velocity), a joint's one.
            rows, grp = [], []
            for gi, (b, c) in enumerate(self.col.items()):
                Ks = self.mech.K0s.get(b)
                if Ks is None:
                    rows.append(math.sqrt(1e-3) * N[c:c + 6])
                else:
                    Rb = self._pose(T, b)[0]
                    R6 = np.zeros((6, 6))
                    R6[:3, :3] = R6[3:, 3:] = Rb
                    rows.append(R6 @ Ks @ R6.T @ N[c:c + 6])
                grp += [gi] * 6
            nb = len(self.col)
            if len(QN):
                rows.append(QN)
                grp += list(range(nb, nb + len(QN)))
            Rw = np.vstack(rows)
            grp = np.array(grp)
            ng = nb + len(QN)
            norms = lambda z_: np.sqrt(np.bincount(grp, weights=(Rw @ z_) ** 2, minlength=ng))
            sn = norms(z)
            scale = float(sn.max()) or 1.0
            for _ in range(40):
                wrow = 1.0 / (sn[grp] + 1e-5 * scale)
                try:
                    y = np.linalg.solve(1e-5 * KN + ridge + Rw.T @ (Rw * wrow[:, None]), g)
                except np.linalg.LinAlgError:
                    break
                zn = y / float(g @ y)
                done_ = float(np.abs(zn - z).max()) < 1e-9 * max(1.0, float(np.abs(z).max()))
                z = zn
                sn = norms(z)
                if done_:
                    break
            # what came out at next to nothing is nothing: bodies that hardly move are held, friction joints
            # that hardly slip do not slip at all - and the rest is solved once more, exactly
            e = {b: float(sn[i]) for i, b in enumerate(self.col)}
            top = max(e.values()) or 1.0
            rest = [b for b in self.col if e[b] < 1e-3 * top and b not in (drv["a"], drv["b"])]
            slip = np.abs(QN @ z) / np.array(self._fw[:len(QN)]) if len(QN) else np.zeros(0)
            vmax = max(float(np.abs(N @ z).max()), 1e-12)
            stuck = [i for i in range(len(QN)) if slip[i] < 2e-3 * vmax and not
                     (self._fric[i][0] is drv.get("rel") and self._fric[i][1] == drv["mode"])]
            self.last_stuck = [self._fric[i] for i in stuck]
            A = np.vstack([self._hold_rows(rest) @ N] + [QN[i:i + 1] / self._fw[i] for i in stuck]) if (rest or stuck) \
                else np.zeros((0, k))
            if len(A) and np.isfinite(A).all():
                full = A.shape[0] < A.shape[1]          # (six rows a body at rest, a column a freedom: see _null)
                try:
                    _, S, Vt = np.linalg.svd(A, full_matrices=full)
                except np.linalg.LinAlgError:
                    # (numpy's divide-and-conquer gives up on some matrices the plain routine handles: 8258)
                    _, S, Vt = _sl.svd(A, full_matrices=full, lapack_driver="gesvd")
                Z = Vt[int((S > 1e-9 * max(1.0, float(S.max()) if len(S) else 1.0)).sum()):].T
                if Z.shape[1]:
                    g2 = Z.T @ g
                    if float(np.linalg.norm(g2)) > 1e-9:
                        M2 = Z.T @ (KN + QN.T @ QN + ridge) @ Z
                        try:
                            y2 = np.linalg.solve(M2, g2)
                            z = Z @ (y2 / float(g2 @ y2))
                        except np.linalg.LinAlgError:
                            pass
        V = N @ z
        return (V, "") if np.isfinite(V).all() else (None, "locked")

    def gravity(self, T, V, weights) -> float:
        """The push gravity gives a motion: the power of the parts' weights per unit of the driver - a torque
        in N*mm when the driver turns (per radian), a force in N when it slides. Positive: gravity pushes the
        driver the way it is being driven. weights: body -> [(mass in g, centre of mass as built)]."""
        c0 = self.mech.c0
        p = 0.0
        for b, k in self.col.items():
            R, t = self._pose(T, b)
            w, v = V[k:k + 3] / LC, V[k + 3:k + 6]
            c = R @ c0[b] + t
            for m, com in weights.get(b, ()):
                vel = v + _cr(w, R @ com + t - c)
                p += m * 1e-3 * 9.81 * float(vel[1])          # +y is down
        return p * 0.4                                          # LDU -> mm

    def advance(self, T, V, h, at=None):
        """The poses after every body has gone on for h with the velocity it has: each a turn about the line
        its motion is a turn about, and a shift along that line. (It was a turn about the body's own centre
        and the centre gone straight on: for a shaft whose centre is off its axis - a hand, a crank, a gear
        with something on one side - the centre left its circle by a little every step, and the pull back
        onto the joints rolled its gear on the next one to make up for it: a clock's minute shaft stood 33
        degrees short of twelve turns after one turn of the hour tube.)
        at: the pose V was worked out at, where that is not T (the velocity half way through a step, used
        for the whole of it): a velocity is of the body's centre where the body stood, and the same motion
        has another at the centre where it stands now."""
        c0 = self.mech.c0
        out = dict(T)
        for b, k in self.col.items():
            R, t = self._pose(T, b)
            w, v = V[k:k + 3] / LC * h, V[k + 3:k + 6] * h
            ang = float(np.linalg.norm(w))
            c = R @ c0[b] + t
            if at is not None and ang > 1e-12:
                Ra, ta = self._pose(at, b)
                v = v + np.cross(w, c - (Ra @ c0[b] + ta))
            if ang > 1e-9:
                u = w / ang
                Ri = _rot(u, ang)
                along = float(v @ u)
                r = np.cross(w, v - along * u) / (ang * ang)        # from the centre to the line it turns about
                out[b] = (Ri @ R, Ri @ (t - c) + c + r - Ri @ r + along * u)
            else:
                Ri = _rot(w / ang, ang) if ang > 1e-12 else I3
                out[b] = (Ri @ R, Ri @ (t - c) + c + v)
        return out

    def _screw_gaps(self, T):
        """For each screw that is in (as their rows stand at the end of build()'s gear rows): how far along
        it the nut stands from where the screw's turns against it have put it, in LDU - counted within one
        turn of the thread, and nothing in the pose as built."""
        out = []
        for sc in self.screws:
            if any(sc is x for x in self.screws_off):
                continue
            Ra, ta = self._pose(T, sc.a)
            Rb, tb = self._pose(T, sc.b)
            u = _unit(Ra @ sc.u + Rb @ sc.u)
            s = float(((Rb @ sc.p + tb) - (Ra @ sc.p + ta)) @ u)
            R = Ra.T @ Rb                                   # the nut against the screw
            sk = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2.0
            th = math.atan2(float(sk @ sc.u), (float(np.trace(R)) - 1.0) / 2.0)
            lead = abs(float(sc.lead))
            g = s - sc.lead * th / (2 * math.pi)
            out.append((g + lead / 2) % lead - lead / 2 if lead > 1e-9 else 0.0)
        return np.array(out)

    def project(self, T, drv, hold=(), iters=12):
        """Pull a pose back onto the joints without moving the driver or slipping a gear, and with every nut
        where its screw's turns put it. (pose, error left)."""
        err, before = 0.0, None
        for _ in range(iters):
            J, res, G, _ = self.build(T)
            err = float(np.abs(res).max()) if len(res) else 0.0
            gap = self._screw_gaps(T) if self.screws else np.zeros(0)
            slipped = float(np.abs(gap).max()) if 0 < len(gap) <= len(G) else 0.0
            if err < 1e-7 and slipped < 1e-7:
                break
            if before is not None and err < 2e-5 and err > 0.5 * before and slipped < 1e-7:
                # (a fiftieth of a thousandth of an LDU, and each round takes less off than the one before:
                # the joints of a model drawn by hand are off by that much as they stand - a pin a hair out
                # of line - and ten more rounds brought the boom of an excavator from 16 millionths to 9,
                # at nine tenths of the time its raise took)
                break
            before = err
            H = np.vstack([self._hold_rows(hold), self._held_rows(T, drv)]) if drv is not None else self._hold_rows(hold)
            D = self.driver_row(T, drv)[None, :] if drv is not None else np.zeros((0, self.n))
            A = np.vstack([J, H])
            rhs = np.concatenate([-res, np.zeros(len(H))])
            if not np.isfinite(A).all() or not np.isfinite(G).all():
                return T, float("inf")
            # The driver stays where the step put it, exactly: the pose is pulled back only along what does
            # not move it. (As one more row among the others it was a wish like them - and where the joints
            # could not all be met, a hold fighting the motion, the answer gave way a little everywhere: the
            # crank went back by a fiftieth of each step, and "720 degrees" were 707.)
            # And so do the gears and the screws: no tooth is slipped to bring a joint nearer. (Their rows too
            # were wishes: in a clock whose joints are a hair off, the minute shaft was pulled back by a
            # sixtieth of every step - after the hour tube's one turn its pose stood at 4,287 degrees, 33 short
            # of twelve turns. The report added the rates up and said 4,320; the picture, the collisions and
            # an applied drive had the pose.)
            # A screw's row is more than kept: it is brought to where the thread has it. (Kept as it was, the
            # nut of an actuator that swings as it works ran ahead of its screw by a thousandth of a degree
            # of thread in every step of a third of a turn - a body spinning on a line that is itself
            # carried round is not advanced exactly - and the 60 LDU of a stroke were reached 0.13 degrees
            # short of its 20 turns. What a pose says of a nut and of its screw is read off the pose.)
            P, x0 = None, None
            hard = [G] if len(G) else []
            if len(D) and float(D[0] @ D[0]) > 1e-18:
                hard.insert(0, D)
            if hard:
                C = np.vstack(hard)
                try:
                    U_, S_, Vt_ = np.linalg.svd(C, full_matrices=False)
                    ok_ = S_ > 1e-9 * max(float(S_[0]) if len(S_) else 0.0, 1e-12)
                    P = Vt_[ok_]
                    if slipped >= 1e-9 and len(P):
                        c_ = np.zeros(len(C))
                        c_[len(C) - len(gap):] = -gap
                        x0 = P.T @ ((U_[:, ok_].T @ c_) / S_[ok_])
                except np.linalg.LinAlgError:
                    P = D / math.sqrt(float(D[0] @ D[0])) if len(D) and float(D[0] @ D[0]) > 1e-18 else None
                if P is not None and len(P):
                    if x0 is not None:
                        rhs = rhs - A @ x0
                    A = A - (A @ P.T) @ P                    # (orthonormal rows: what is taken out of every step)
                else:
                    P, x0 = None, None
            try:
                # (a complete orthogonal factorisation: the least-norm answer several times faster than by SVD)
                dx = _sl.lstsq(A, rhs, cond=FREE * 0.1, lapack_driver="gelsy", check_finite=False)[0]
            except Exception:
                try:
                    dx = np.linalg.lstsq(A, rhs, rcond=FREE * 0.1)[0]
                except np.linalg.LinAlgError:
                    return T, float("inf")
            if P is not None:
                dx = dx - P.T @ (P @ dx)
            if x0 is not None:
                dx = dx + x0
            big = float(np.abs(dx).max()) if len(dx) else 0.0
            if not np.isfinite(big):
                return T, float("inf")
            if big < 1e-8:
                # (nothing left that a step could mend: what the joints are off by now, they are off by as
                # drawn - a hinge a millionth of an LDU out of line. Eleven more rounds of the same nothing
                # were nine tenths of the time a boom took to be raised.)
                break
            if big > 0.5 * LC:                      # never jump: half a radian or half a stud at most
                dx = dx * (0.5 * LC / big)
            T = self.advance(T, dx, 1.0)
        else:
            _, res, _, _ = self.build(T)
            err = float(np.abs(res).max()) if len(res) else 0.0
            self._dragged = True                # (every round taken and still not there: sweep() asks why)
        return T, err

    def past_limit(self, T):
        """The first sliding joint with a limited travel that pose T takes past its end, or None. A slider the
        file draws a hair past its end is past it only when it stands further out than it is drawn: it may go
        back in. (Its travel is counted from where it is drawn - there the slide is nothing. A twentieth of
        an LDU past the end was let pass: a whole step that overran by less stood, the next one stopped, and
        the same arm on the same shock absorber ended at 16.2 degrees in steps of one and at 16.3 in steps
        of a quarter.)"""
        for r in self.rels:
            if r.lim is None:
                continue
            if any(lk[0] == "slide" and lk[1] is r for lk in self.locks):
                continue                        # (held the length it has: what it is off by is no travel)
            Ra, ta = self._pose(T, r.a)
            Rb, tb = self._pose(T, r.b)
            s = float(((Ra @ r.p + ta) - (Rb @ r.p + tb)) @ (Rb @ r.u))
            if max(r.lim[0] - s, s - r.lim[1]) > LIMIT_TOL + max(0.0, r.lim[0], -r.lim[1]):
                return r
        return None

    def _misfit(self, T) -> float:
        """What the joints are off by at pose T (LDU; a tilt at LC)."""
        res = self.build(T)[1]
        return float(np.abs(res).max()) if len(res) else 0.0

    def off_by(self, T) -> list:
        """What each joint is off by at pose T, the worst first: (LDU, the joint). For a hinge or a shaft in
        its hole: how far the two parts' points on the joint's line stand apart across that line, or what the
        two lines are tilted against each other at LC, whichever is more; for a ball: how far apart."""
        out = []
        for r in self.rels:
            Ra, ta = self._pose(T, r.a)
            Rb, tb = self._pose(T, r.b)
            d = (Ra @ r.p + ta) - (Rb @ r.p + tb)
            tilt = 0.0
            if r.kind in ("rev", "cyl", "pri") and r.u is not None and np.ndim(r.u) == 1:
                ub = Rb @ r.u
                if r.kind != "rev":
                    d = d - ub * float(d @ ub) / max(float(ub @ ub), 1e-12)
                tilt = float(np.linalg.norm(_cr(Ra @ r.u, ub))) * LC
            out.append((max(float(np.linalg.norm(d)), tilt), r))
        out.sort(key=lambda x: -x[0])
        return out

    def sub(self, bodies) -> "Group":
        """The group with only these bodies free to move (the rest stand as they are)."""
        s = set(bodies)
        g = Group(self.mech, sorted(s), [r for r in self.rels if r.a in s or r.b in s],
                  [(m, a, b) for m, a, b in self.meshes if a in s or b in s])
        g.locks = [lk for lk in self.locks if (lk[1] in s if lk[0] == "spin" else (lk[1].a in s or lk[1].b in s))]
        g.idle = [b for b in self.idle if b in s]
        g.let_go = list(self.let_go)
        g.held = [r for r in g.held if not any(r is x for x in g.let_go)]
        return g

    def focus(self, drv, hold=()) -> "Group":
        """The part of the group one driver moves, as a group of its own: in a large assembly with many free
        things a single motion involves few bodies, and following it need not carry the others along. Looked
        at here and a little way on (a piston at its dead point stands still only for an instant)."""
        V, _ = self.velocity({}, drv, hold, sparse=True)
        if V is None:
            return self
        mv = lambda V_: {b for b, k in self.col.items() if float(np.abs(V_[k:k + 6]).max()) > 1e-9}
        movers = mv(V)
        stuck = [(r, m_) for r, m_ in self.last_stuck if r.kind in _AXIAL and m_ in ("turn", "slide")]
        h = math.radians(3.0) if drv["mode"] == "turn" else 0.6
        T, err = self.project(self.advance({}, V, h), drv, hold)
        if err < 0.3:
            # the same motion a little way on: what it then moves too, and which joints it then needs after
            # all (a piston leaving its dead point: its slide is nothing only for that instant)
            V2, _ = self.velocity(T, drv, tuple(hold) + tuple(b for b in self.col if b not in movers))
            V3, _ = self.velocity(T, drv, hold, sparse=True)
            later = list(self.last_stuck) if V3 is not None else []
            for Vx in (V2, V3 if V2 is None else None):
                if Vx is not None:
                    movers |= mv(Vx)
            stuck = [x for x in stuck if any(x[0] is y[0] and x[1] == y[1] for y in later)]
        else:
            stuck = [x for x in stuck if x[1] == "turn"]
        movers |= {drv["a"], drv["b"]} & set(self.col)
        if len(movers) >= len(self.bodies) and not stuck:
            return self
        g = self.sub(movers)
        # friction joints that carry their part along in this motion, and shafts that do not slide in it,
        # are held so for as long as the motion can do without them (sweep() lets them go when it cannot)
        g.eased = [(m_, r) for r, m_ in stuck if r.a in g.col or r.b in g.col]
        g.locks += g.eased
        g._unhold_what_moves(drv, hold, ({}, T if err < 0.3 else None))
        return g

    def _unhold_what_moves(self, drv, hold, poses, worst_first=False) -> int:
        """Let go again of the joints just held that the motion does turn or slide, only slowly. A piston's eye
        on a boom that swings almost as the actuator under it does turned 1.3 degrees in two turns of the crank:
        that passed for standing still, the joint was held - and from then on every step fought the hold: the
        motion found was one that broke it a little (the free directions are judged with a tolerance), and
        pulling each pose back onto the joints pulled the crank itself back by a fiftieth of the step. A hold
        that the motion goes against is no hold: with it gone the same motion is exact. Returns how many.
        worst_first: one at a time, the one the motion goes most against - for a pose further along a sweep,
        where what several joints in a row are held against may be one joint's to turn."""
        let_go = 0
        for T in poses:
            if T is None:
                continue
            for _ in range(4):
                if not self.eased:
                    return let_go
                self._null0 = None
                V, _ = self.velocity(T, drv, hold)
                if V is None:
                    break                                   # (locked with them: sweep() lets them go when it must)
                J, _, _, _ = self.build(T)
                if len(J) < len(self.locks):
                    break
                against = np.abs(J[len(J) - len(self.locks):] @ V)
                tol = 1e-5 * (1.0 + float(np.abs(V).max()))
                bad = [lk for lk, v in zip(self.locks, against) if v > tol and any(lk is e for e in self.eased)]
                if worst_first and bad:
                    most = max(v for lk, v in zip(self.locks, against) if any(lk is b for b in bad))
                    bad = [next(lk for lk, v in zip(self.locks, against) if v == most and any(lk is b for b in bad))]
                if not bad:
                    break
                self.locks = [lk for lk in self.locks if not any(lk is b for b in bad)]
                self.eased = [e for e in self.eased if not any(e is b for b in bad)]
                let_go += len(bad)
        self._null0 = None
        return let_go

    def _ease(self) -> bool:
        """Let go of the joints focus() held because the motion did not need them where it started: further on
        it may - the cross of a universal joint working at an angle swings once a turn and stands still twice,
        a friction pin gives when what it carries meets a stop."""
        eased = getattr(self, "eased", None)
        if not eased:
            return False
        self.locks = [lk for lk in self.locks if not any(lk is e for e in eased)]
        self.eased = []
        self._null0 = None
        return True

    def sweep(self, drv, amount, step, hold=(), deadline=None, rough=True):
        """Drive by `amount` (radians, or LDU for a slide; signed) in steps of `step`. Frames of
        (travelled, pose, velocity per driver unit), and why it stopped ("" if it got there; "time" when the
        clock passed `deadline`: the frames so far stand).
        rough=False: a step across which the velocity changes much is taken as it comes - for a short look
        along a motion, where what moves is asked and not how far. (An end is found as exactly either way.)"""
        import time as _time
        self._no_rough = not rough
        self._deadline = deadline               # (kept inside a step taken in halves as well: _fine)
        T = {}
        V, why = self.velocity(T, drv, hold)
        if V is None:
            return [], why
        frames = [(0.0, T, V)]
        n = max(1, int(math.ceil(abs(amount) / step - 1e-9)))
        h = amount / n
        q = 0.0
        # What the joints are off by as the model is drawn - nothing in one built with exact seats, a few
        # tenths of an LDU in one posed by hand - and from there, how far off they may come before the motion
        # is taken to be stretching its parts (self._off). The 0.3 LDU that a model drawn loosely needs let a
        # linkage of an exact one go 0.3 LDU past the point where its links lie in one line: there the part at
        # the end of them is free to turn, and it was turned - by whatever the last digits said.
        self._e0 = self.project({}, drv, hold)[1]
        off0 = self._off = min(OFF_MOST, STRETCH + 2.0 * self._e0)
        errs = [self._misfit(T)]                # (what the joints are off by, frame by frame)
        asked_in_vain = 0
        for i in range(n):
            if deadline is not None and _time.time() > deadline:
                return frames, "time"
            # Joints that come off a little more with every step, from the first on: two actuators side by
            # side on one load, drawn a hair apart in their last digits - exact as they stand, and no two
            # poses of the one fit the other's. Real pins have a tenth of an LDU of air and take it. (A
            # bulldozer's ripper on its pair of actuators: a beam's hole tilted a hundredth of an LDU against
            # its axle after 7 LDU of 100 - "its parts would have to stretch", both ways.) A linkage out of
            # reach is another thing: its joints fit until it is, and then come off all at once.
            self._off = max(off0, self._creep_line(frames, errs, q + h))
            self._dragged = False
            for attempt in (0, 1):
                Vm, Tn, err, Vn, why = self._midpoint(T, V, h, drv, hold)
                if (Vm is None or Vn is None) and attempt == 0 and self._ease():
                    # it locks up with joints held that were only held for not being needed: once more from
                    # here with them let go
                    V2, _ = self.velocity(T, drv, hold)
                    if V2 is not None:
                        V = V2
                    continue
                break
            out_of = None if err > self._off else self.past_limit(Tn)
            if err > self._off or out_of is not None or Vn is None or self._is_rough(V, Vm, h):
                # The step did not get there, or the velocity changed too much across it for one step to
                # follow: a linkage coming to a dead point, where the driven part goes faster and faster for
                # the same turn of the driver. In halves then, and each half again where it needs it. (A bucket
                # on an actuator that runs out of reach at 20 LDU: with the 6.4 degrees a step that a whole
                # stroke is swept in, its end was 90 degrees, or 110, or two turns and a quarter, by the
                # length of the sweep asked for - one step carried it through the dead point and out on the
                # other side. And an end is found to a thousandth of a step, not to a step.)
                # (within such a step the joints may not come off by more than they were before it: where a
                # linkage runs out of reach its velocity is whatever the last digits make it, every half of
                # every step is rough again, and the way on to self._off was a thousand steps for each one)
                # (... or, where the whole step was within reach - only rough, or past an end - than the whole
                # step came off by: joints that come off in step with the way gone do so in its halves too,
                # and before the first frame of a sweep there is no way gone to read their rate from. The
                # lift of a bulldozer's blade begins with a step that is rough for the universal joints in
                # its drive, and a thousandth of an LDU off at its end: taken in halves it "bound" after 1.4
                # degrees of 26 turns, where the joints were a ten thousandth off - 42131-1)
                keep = self._off
                within = err + ONSET if err <= keep else 0.0
                self._off = min(keep, max(1.25 * errs[-1] + ONSET, self._creep_line(frames, errs, q + h), within))
                self._rough_left = ROUGH_MOST
                try:
                    T2, V2, q2, why2 = self._fine(T, V, q, h, drv, hold, SPLIT_MOST)
                finally:
                    self._off = keep
                if why2 == "":
                    T, V, q = T2, V2, q + h
                    frames.append((q, T, V)); errs.append(self._misfit(T))
                    continue
                if V2 is None:
                    frames.append((q2, T2, np.zeros(self.n))); errs.append(self._misfit(T2))
                elif q2 != q:
                    frames.append((q2, T2, V2)); errs.append(self._misfit(T2))
                if why2 == "bind":
                    frames = self._back_to_onset(frames, errs, h, drv, hold)
                elif isinstance(why2, tuple) and why2[0] == "limit" and V2 is not None:
                    end = self._to_limit(T2, V2, q2, h / 2 ** SPLIT_MOST, drv, hold, why2[1])
                    if end is not None and q2 != q:
                        frames[-1] = end; errs[-1] = self._misfit(end[1])
                    elif end is not None:
                        frames.append(end); errs.append(self._misfit(end[1]))
                return frames, why2
            if self._dragged and getattr(self, "eased", None) and asked_in_vain < 4:
                # A joint held for not being needed where the motion began may be needed further on, a
                # little: the eye of a piston on a boom that swings almost as its actuator does stood still
                # at the start and turned a ten thousandth of the crank's turning from there on. Held, it was
                # fought at every step: each pull back onto the joints took all its rounds, a seventh of what
                # was left in each, and of the 27 turns of that actuator's stroke 25 were followed when the
                # 30 seconds of the call were over. Where a pull back has dragged so, the holds the motion
                # goes against at this pose are let go - as they are where the motion begins.
                if self._unhold_what_moves(drv, hold, (Tn,), worst_first=True):
                    V2, _ = self.velocity(Tn, drv, hold)
                    if V2 is not None:
                        Vn = V2
                else:
                    asked_in_vain += 1
            T, V, q = Tn, Vn, q + h
            frames.append((q, T, V)); errs.append(err)
        return frames, ""

    def _creep_line(self, frames, errs, q) -> float:
        """How far off the joints may be at `q` of a sweep for having come off in step with the way gone:
        CREEP times the least they were off by, per unit of the way, at any frame so far - nothing for a
        linkage whose joints fit until it is out of reach, at most OFF_MOST."""
        e0 = getattr(self, "_e0", 0.0)
        rate = None
        for (qk, _, _), e in zip(frames[1:], errs[1:]):
            if abs(qk) > 1e-12:
                r = max(0.0, e - e0) / abs(qk)
                rate = r if rate is None else min(rate, r)
        if not rate:
            return 0.0
        return min(OFF_MOST, e0 + CREEP * rate * abs(q) + ONSET)

    def _back_to_onset(self, frames, errs, h, drv, hold):
        """The frames of a sweep that ended with its joints coming off, back to where they began to.
        The joints may come off by self._off before a motion counts as stretching its parts - a model's own
        looseness has to pass - and so a linkage that runs out of reach is driven on past that point until
        the stretch has grown to that much: the driver's own number then says more than the linkage can do (a
        dump truck's bed is down on its dead point after 271 degrees of the knob; the sweep stopped at 275.5,
        the screw a twentieth of an LDU shorter than the triangle can be). Where the model met its joints
        up to there, the last frames show it: off, after frames that were not. Back to the last of those -
        and from there once more in fine steps, to where the joints first come off. (A model whose joints
        come off from the first frame on - drawn by hand, its hinges not quite in line - has no such place:
        its sweep stands as it is.)"""
        k = len(frames) - 1
        # (what has crept off in step with the way gone is not the stretching: back to where they left that)
        while k > 0 and errs[k] > max(1.25 * errs[0] + ONSET, self._creep_line(frames[:k], errs[:k], frames[k][0])):
            k -= 1
        if k == len(frames) - 1 or k == 0:
            return frames
        q, T, V = frames[k]
        if not np.abs(V).any():
            return frames
        keep = self._off
        self._off = min(keep, 1.25 * errs[k] + ONSET)
        self._rough_left = ROUGH_MOST
        try:
            T2, V2, q2, _ = self._fine(T, V, q, h, drv, hold, SPLIT_MOST)
        finally:
            self._off = keep
        out = frames[:k + 1]
        if q2 != q:
            out.append((q2, T2, V2 if V2 is not None else np.zeros(self.n)))
        return out

    def _to_limit(self, T, V, q, d, drv, hold, r):
        """From the last pose a sweep reached short of the end of slider r's travel, on to that end:
        (travelled, pose, velocity), or None where that brings it no nearer. d: the piece of a step, from that
        pose, that goes past the end. (Halving finds an end to a thousandth of a step - of the step taken, and
        a drive through a lead screw is taken in steps of a third of a turn of its knob: the 20 turns of an
        actuator's stroke ended at 7,199.8 degrees. Within that last piece the slider goes evenly with the
        driver, and where it crosses its end is read off the two sides of it.)"""
        def over(T_):
            Ra, ta = self._pose(T_, r.a)
            Rb, tb = self._pose(T_, r.b)
            s = float(((Ra @ r.p + ta) - (Rb @ r.p + tb)) @ (Rb @ r.u))
            return max(r.lim[0] - s, s - r.lim[1]) - max(0.0, r.lim[0], -r.lim[1])
        f0 = over(T)
        if f0 > -1e-9 or abs(d) < 1e-15:
            return None
        Vm, T1, err, V1, _ = self._midpoint(T, V, d, drv, hold)
        if Vm is None or err > self._off:
            return None
        f1 = over(T1)
        if f1 <= 1e-7:
            return (q + d, T1, V1) if V1 is not None else None
        best = None
        for _ in range(5):
            dd = d * (-f0) / (f1 - f0)
            Vm, Tx, err, Vx, _ = self._midpoint(T, V, dd, drv, hold)
            if Vm is None or Vx is None or err > self._off:
                break
            fx = over(Tx)
            if fx > 1e-7:
                d, f1 = dd, fx                  # (still past it: the piece is that much shorter)
                continue
            best = (q + dd, Tx, Vx)
            if fx > -1e-7:
                break
            T, V, q, f0, d = Tx, Vx, q + dd, fx, d - dd
        return best

    def _midpoint(self, T, V, h, drv, hold):
        """One step of a sweep by the midpoint rule: (the velocity half way, the pose after it, what the joints
        are off by there, the velocity there or None, why not)."""
        Tm, _ = self.project(self.advance(T, V, h / 2), drv, hold)
        Vm, _ = self.velocity(Tm, drv, hold)
        Tn, err = self.project(self.advance(T, V, h) if Vm is None else self.advance(T, Vm, h, at=Tm), drv, hold)
        Vn, why = (None, "bind") if err > self._off else self.velocity(Tn, drv, hold)
        return Vm, Tn, err, Vn, why

    @staticmethod
    def _rough(V, Vm, h) -> bool:
        """The velocity half way differs from that at the start by more than a step should be trusted with: what
        the two say of where a body is after the step differs by more than SPLIT_TOL (LDU; a turn at LC)."""
        return Vm is not None and float(np.abs(Vm - V).max()) * abs(h) > SPLIT_TOL

    def _is_rough(self, V, Vm, h) -> bool:
        return not self._no_rough and self._rough(V, Vm, h)

    def _fine(self, T, V, q, h, drv, hold, depth):
        """The step h from pose T in two halves, each of them in halves again where it does not get there or is
        rough itself (depth: how many times more). (pose, velocity or None, travelled, why it stopped or "")
        - the furthest it got."""
        hh = h / 2
        for _ in (0, 1):
            # (the sweep's clock is kept here too. It was looked at between whole steps only, and one step may
            # be a thousand: the lift of a bulldozer's blade, followed for the 450 seconds it had, went on
            # for 457 more in the halves of one step - and of a call of 750 seconds nothing was left to look
            # at the way for contacts: it "got" 0.7 LDU where a call of 300 seconds got 7. 42131-1)
            dl = getattr(self, "_deadline", None)
            if dl is not None and _time.time() > dl:
                return T, V, q, "time"
            Vm, Tn, err, Vn, why = self._midpoint(T, V, hh, drv, hold)
            out_of = None if err > self._off else self.past_limit(Tn)
            off = err > self._off or out_of is not None or Vn is None
            jumpy = not off and self._is_rough(V, Vm, hh)
            if jumpy and depth > 1:
                # Halved for its velocity alone - which a linkage near a dead point mends in a few halvings,
                # the part it drives going faster and faster. A velocity that is as far apart in the
                # thousandth of a step as in the whole one is not growing: it jumps. (A pin with a ball on its
                # end, the ball a hair off the pin's own line in a model drawn by hand: where the linkage on
                # that ball stood stretched it could pass only by the pin turning in its hole - 30 turns to
                # one of the driver this way, 23 the other way a twentieth of a degree on. Four steps of a
                # truck's steering were 385, and a minute.) After ROUGH_MOST such halvings in one step the
                # rest of the sweep is taken as it comes.
                self._rough_left -= 1
                if self._rough_left <= 0:
                    self._no_rough = True
            if err > self._off and depth > 1 and self._misfit(T) > NEAR_OFF * self._off:
                # The joints are as good as off where this piece begins: what they are off by is the pose's
                # and not the step's, and a shorter piece ends no nearer to them - a hair to one side of the
                # line or the other, by its length. (Two actuators that the file draws a degree out of the
                # plane they swing in: the joints of a bulldozer's blade came off by a ten thousandth of an
                # LDU more with every degree of the knob, and where that passed the hundredth they may be
                # off by, one step of 14 degrees was 518 pieces and 430 seconds - each piece that passed
                # let the held joints give a little - and the next one as many. It ends here.)
                return T, V, q, "bind"
            if (off or jumpy) and depth > 1:
                T, V, q, why2 = self._fine(T, V, q, hh, drv, hold, depth - 1)
                if why2 != "":
                    return T, V, q, why2
                continue
            if err > self._off:
                return T, V, q, "bind"
            if out_of is not None:
                return T, V, q, ("limit", out_of)
            if Vn is None:
                return Tn, None, q + hh, why
            T, V, q = Tn, Vn, q + hh
        return T, V, q, ""

    # -- what a velocity means, body by body
    def twists(self, T, V):
        """body -> (angular velocity, velocity of its reference point, the reference point) at pose T."""
        c0 = self.mech.c0
        out = {}
        for b, k in self.col.items():
            R, t = self._pose(T, b)
            out[b] = (V[k:k + 3] / LC, V[k + 3:k + 6], R @ c0[b] + t)
        return out

    def drivers(self):
        """Every joint of the group as a way to drive it, nearest the ground first: turns, then slides."""
        # everything outside the group stands still for it: the ground and the trusses rigid with it
        depth = {}
        adj = collections.defaultdict(list)
        for r in self.rels:
            adj[r.a].append(r.b); adj[r.b].append(r.a)
            for x in (r.a, r.b):
                if x not in self.col:
                    depth[x] = 0
        todo = collections.deque(depth)
        while todo:
            x = todo.popleft()
            for y in adj[x]:
                if y not in depth:
                    depth[y] = depth[x] + 1
                    todo.append(y)
        out = []
        for r in self.rels:
            if r.kind == "ball":
                # a ball in its socket turns any way about its centre: three ways to drive it, about the
                # upright first (a head turning), then the two level axes (nodding, tilting). After every
                # joint that has a line of its own: a link between two balls is driven by what it links
                a, b = (r.a, r.b) if depth.get(r.a, 99) >= depth.get(r.b, 99) else (r.b, r.a)
                for u in BALL_AXES:
                    out.append((min(depth.get(a, 99), depth.get(b, 99)), 2,
                                dict(a=a, b=b, p=r.p, u=np.asarray(u, float), mode="turn", rel=r, ball=True)))
                continue
            if r.kind == "cv":
                # a constant-velocity joint bends two ways about its centre - its spin goes over to the other
                # shaft. What bends it in a car is the suspension and the steering it sits in; a shaft with a
                # free end on one hangs by these two (it was no motion at all: one freedom told of three)
                a, b = (r.a, r.b) if depth.get(r.a, 99) >= depth.get(r.b, 99) else (r.b, r.a)
                sh = _unit(r.u + (r.u if r.ub is None else r.ub))
                e1 = min((np.asarray(u, float) for u in BALL_AXES), key=lambda u: abs(float(u @ sh)))
                e1 = _unit(e1 - sh * float(e1 @ sh))
                for u in (e1, _unit(_cr(sh, e1))):
                    out.append((min(depth.get(a, 99), depth.get(b, 99)), 2,
                                dict(a=a, b=b, p=r.p, u=u, mode="turn", rel=r, ball=True, bends=True)))
                continue
            if r.kind not in _AXIAL:
                continue
            a, b = (r.a, r.b) if depth.get(r.a, 99) >= depth.get(r.b, 99) else (r.b, r.a)
            u, _ = _line(r.p, r.u)
            if r.kind != "pri":
                out.append((min(depth.get(a, 99), depth.get(b, 99)), 0, dict(a=a, b=b, p=r.p, u=u, mode="turn", rel=r)))
            if r.kind in ("cyl", "pri"):
                out.append((min(depth.get(a, 99), depth.get(b, 99)), 1, dict(a=a, b=b, p=r.p, u=u, mode="slide", rel=r)))
        # a worm's own shaft is what a hand turns: it comes before anything on the gear's side of it, which a
        # worm holds still (mechanism() named a gripper's jaw as the part to drive; driving it answers "locked")
        worms = {a for m, a, b in self.meshes if m.how == "worm"} | {sc.a for sc in self.screws}
        out.sort(key=lambda x: (x[1], 0 if (x[2]["a"] in worms or x[2]["b"] in worms) else 1, x[0]))
        return [x[2] for x in out]

    def motions(self):
        """The group's independent motions at the pose as built: for each, a joint that drives it and the
        velocities (per unit of that joint) of every body. As many as it has degrees of freedom."""
        k = self.null0()[0].shape[1]
        out, basis = [], []
        if k == 0:
            return out
        J, _, G, Q = self.build({})
        Nh = self._null(np.vstack([J, G, self._held_rows({})])) if self.held else self.null0()[0]
        drivers = self.drivers()
        taken, rows = [], []
        # each motion with the ones already listed held still - what a hand can do with the others let be. (A
        # boom on a linear actuator was listed as a motion of its own beside the actuator's input, the crank
        # going 202 times round with it: the screw holds it, and drive() said so. What is free beside the
        # input is the hook that hangs from the boom.) Where that does not give every freedom a driver of its
        # own (a big assembly with freedoms no single joint's turn tells apart: 40 of 42 in 42054), the motions
        # are listed as they come instead, each driver free of the others.
        held_n = [None, None]                                # the motions left with the drivers taken so far held
        self.motions_strict = True                           # (each listed with the ones before it held)
        for strict in (True, False):
            if not strict:
                if len(out) >= k:
                    break
                out, basis, taken, rows = [], [], [], []
                self.motions_strict = False
            for i_, drv in enumerate(drivers):
                if len(out) >= k:
                    break
                if i_ in taken:
                    continue
                if strict and rows:
                    if drv["rel"].lim is not None:
                        base = self._null(np.vstack([J, G, self._held_rows({}, drv)]))
                        Nc = None
                    else:
                        base = Nh
                        Nc = held_n[1] if held_n[0] == len(rows) else None
                    if Nc is None:
                        # (within the motions the joints allow: a small matrix, not the whole Jacobian again -
                        # a model with 130 freedoms has as many drivers to try)
                        Rr = np.array(rows) @ base
                        if base.shape[1] == 0:
                            break
                        _, S_, Vt_ = np.linalg.svd(Rr, full_matrices=True)
                        rank_ = int((S_ > 1e-9 * max(float(S_[0]) if len(S_) else 0.0, 1.0)).sum())
                        Nc = base @ Vt_[rank_:].T
                        if drv["rel"].lim is None:
                            held_n[0], held_n[1] = len(rows), Nc
                    if Nc.shape[1] == 0:
                        if drv["rel"].lim is None:
                            break
                        continue
                    V, _ = self.velocity({}, drv, cache=(Nc, Q), sparse=True)
                elif drv["rel"].lim is not None:
                    V, _ = self.velocity({}, drv, sparse=True)     # this slider let go, the others held
                else:
                    V, _ = self.velocity({}, drv, cache=(Nh, Q), sparse=True)
                if V is None:
                    continue
                r = V.copy()
                for q in basis:
                    r -= q * float(q @ r)
                if float(np.linalg.norm(r)) < 1e-6 * max(1.0, float(np.linalg.norm(V))):
                    continue
                basis.append(r / float(np.linalg.norm(r)))
                out.append((drv, V))
                taken.append(i_)
                rows.append(self.driver_row({}, drv))
        return out

    def dof(self) -> int:
        return self.null0()[0].shape[1]


FAR_AXIS = 2.0e4        # LDU (8 m): no joint of a model lies that far from the body it turns


def describe_twist(w, v, c, eps=1e-7):
    """A body's instantaneous motion in words an agent can use: ("still",) | ("turns", axis, point, rate) |
    ("slides", direction, rate) | ("screws", axis, point, rate, advance per radian)."""
    wn, vn = float(np.linalg.norm(w)), float(np.linalg.norm(v))
    if wn < eps and vn < eps * LC:
        return ("still",)
    if wn < eps:
        return ("slides", v / vn, vn)
    u = w / wn
    p = c + np.cross(w, v) / (wn * wn)
    if float(np.linalg.norm(p - c)) > FAR_AXIS and vn > eps * LC:
        # an axis further off than any model is long: over the body's own size it goes straight. (A body that
        # shifts with the last digits of a turn in it came out as "turns and shifts about an axis through
        # (-572680, 9.5e10, 1.4e10)" in 42009's report)
        return ("slides", v / vn, vn)
    pitch = float(u @ v) / wn
    if float(upright(u) @ u) < 0:
        u, wn, pitch = -u, -wn, pitch
    if abs(pitch) > 1e-4:
        return ("screws", u, p, wn, pitch)
    return ("turns", u, p, wn)


def _turned_about(frames, group, b, u0, rate, dq):
    """How far body b has turned about the direction u0 at each frame of a sweep, counted through the whole
    turns: the angle between two frames is what their poses say, and the rates (per driver unit, at the two
    frames) say only how many whole turns lie between them - where they agree well enough to say."""
    th = np.zeros(len(frames))
    for i, f in enumerate(frames):
        Rb = group._pose(f[1], b)[0]
        sk = np.array([Rb[2, 1] - Rb[1, 2], Rb[0, 2] - Rb[2, 0], Rb[1, 0] - Rb[0, 1]]) / 2.0
        th[i] = math.atan2(float(sk @ u0), (float(np.trace(Rb)) - 1.0) / 2.0)
    d_ = (np.diff(th) + math.pi) % (2 * math.pi) - math.pi
    pred = (rate[1:] + rate[:-1]) / 2 * dq
    sure = np.abs(rate[1:] - rate[:-1]) * np.abs(dq) < math.pi / 2
    d_ = d_ + 2 * math.pi * np.where(sure, np.round((pred - d_) / (2 * math.pi)), 0.0)
    return np.concatenate([[0.0], np.cumsum(d_)])


def track(frames, group: Group):
    """What each body did over a sweep: body -> dict(kind, ...):
      still
      turns:  about a fixed axis; total angle, rate per driver unit (constant -> ratio) or its range
      slides: along a fixed direction; travel from .. to
      moves:  anything else (a connecting rod): how far its centre went and how far it turned
    """
    out = {}
    if not frames:
        return out
    qs = np.array([f[0] for f in frames])
    for b in group.bodies:
        tw = [group.twists(f[1], f[2])[b] for f in frames]
        W = np.array([t[0] for t in tw]); Vv = np.array([t[1] for t in tw]); C = np.array([t[2] for t in tw])
        wn = np.linalg.norm(W, axis=1); vn = np.linalg.norm(Vv, axis=1)
        R_end, t_end = group._pose(frames[-1][1], b)
        moved = float(np.linalg.norm(C - C[0], axis=1).max())
        turned = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R_end)) - 1) / 2))))
        if wn.max() < 1e-7 and vn.max() < 1e-5:
            out[b] = dict(kind="still")
            continue
        dq = np.diff(qs)
        # (a slider among joints with a little slop turns by nothing worth the name: a millionth of its travel)
        if wn.max() < 1e-7 or (wn.max() * LC < 1e-3 * vn.max() and turned < 0.05):
            dirs = Vv[vn > 1e-6 * max(vn.max(), 1e-9)]
            d0 = _unit(dirs[int(np.argmax(np.linalg.norm(dirs, axis=1)))])
            d0 = upright(d0)                # one way of writing a direction, whichever way it happens to start
            if (np.abs(np.abs(dirs @ d0) - np.linalg.norm(dirs, axis=1)) < 1e-4 * np.linalg.norm(dirs, axis=1).max() + 1e-9).all():
                rate = Vv @ d0
                pos = (C - C[0]) @ d0           # (where the poses have it: not the rates added up - see below)
                out[b] = dict(kind="slides", along=d0, lo=float(pos.min()), hi=float(pos.max()), end=float(pos[-1]),
                              rate0=float(rate[0]), rate_lo=float(rate.min()), rate_hi=float(rate.max()))
                continue
        else:
            i0 = int(np.argmax(wn))
            u0 = W[i0] / wn[i0]
            u0 = upright(u0)
            p0 = C[i0] + np.cross(W[i0], Vv[i0]) / (wn[i0] ** 2)
            ok, shifts = True, False
            for i in range(len(frames)):
                if wn[i] < 1e-6 * wn.max():
                    if vn[i] > 1e-4 * max(1.0, vn.max()):
                        ok = False
                    continue
                if abs(abs(float(W[i] @ u0)) - wn[i]) > 1e-4 * wn.max():
                    ok = False; break
                # the axis must stay where it is, and there must be no slide along it
                vp = Vv[i] + np.cross(W[i], p0 - C[i])
                if float(np.linalg.norm(vp)) > 2e-3 * max(1.0, vn.max()):
                    shifts = True
            if ok and shifts:
                # ... or shift by no more than slop over the whole sweep (a shaft behind a universal joint
                # working at a slight angle goes in and out by a hundredth of an LDU each turn)
                Ri, ti = group._pose(frames[i0][1], b)
                x0 = Ri.T @ (p0 - ti)
                far_ = max(float(np.linalg.norm(group._pose(f[1], b)[0] @ x0 + group._pose(f[1], b)[1] - p0)) for f in frames)
                ok = far_ < 0.05
            if ok:
                rate = W @ u0
                # How far it has turned is read off the poses; the rates only count the whole turns between
                # two frames. (Added up along the frames - half the sum of two rates times the step - the
                # angle of a part coming to a dead point, where its rate grows without bound, was whatever
                # the last two frames made of it: a bucket whose poses end at 64.5 degrees was reported at
                # 55, 81, 90, 163 and 848 by the length of the sweep.)
                ang = _turned_about(frames, group, b, u0, rate, dq)
                out[b] = dict(kind="turns", axis=u0, point=p0, lo=float(ang.min()), hi=float(ang.max()),
                              end=float(ang[-1]), rate0=float(rate[0]), rate_lo=float(rate.min()),
                              rate_hi=float(rate.max()))
                continue
        d = dict(kind="moves", moved=moved, turned=turned)
        if wn.max() >= 1e-7:
            # a body that turns about a direction that stays the same while it is carried about - a planet gear
            # on its arm, a wheel rolling along: how far it has spun, counted through (four turns, not "0")
            i0 = int(np.argmax(wn))
            u0 = upright(W[i0] / wn[i0])
            if (np.abs(np.abs(W @ u0) - wn) <= 1e-4 * wn.max() + 1e-9).all():
                rate = W @ u0
                ang = _turned_about(frames, group, b, u0, rate, dq)
                d.update(spin_axis=u0, spun=float(ang[-1]), spin_lo=float(ang.min()), spin_hi=float(ang.max()),
                         spin_rate_lo=float(rate.min()), spin_rate_hi=float(rate.max()))
        out[b] = d
    return out
