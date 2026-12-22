"""What can slide, roll or come out though no seam opens - under the model's own weight, carried tilted, or pushed
(round 38: "is anything the runs made able to slide - do we check?").

sturdiness() weighs the seams that studs hold, and takes pins, axles, clips and hinges as holding. This looks at what
moves along those joints, and at what is joined to nothing:

- shafts: a part or an assembly held to the rest along one line only - an axle in round holes, a long smooth pin in a
  bore (what kinematics.joint_freedom lets slide; a bar in a clip or an axle hole, a friction pin, an axle in an axle
  hole grip and do not) - that nothing stops within a stud's length one way or the other. It is followed that way
  until it is off what holds it (SHAFT_FAR at most; down, the table stops it too): stopped on the way, it slides that
  far and stays on. Coming out, it is held along its line by friction alone (FRICTION, plastic on plastic), so its
  weight takes it out once its way out points down more than atan(FRICTION) = 21.8 degrees: as it stands, carried
  tilted the rest of that, or only with the model turned over.
- resting: a piece joined to nothing that rests on another piece, shifted each way to see how far it goes before it
  meets something. Flat on what it rests on, it slides at a tilt of 21.8 degrees or a push at its foot of FRICTION
  times its weight; on wheels that turn it rolls, held only by the friction in its axles (FRICTION x the shaft's
  radius / the wheel's): a tilt of a few degrees. Stopped within PLAY LDU every way, the faces round it hold it. A piece
  on the table is a piece of the scene of its own, and is not looked at here.

What the designer marked as meant to lie loose (loose_on_purpose) is said, and kept out of the grade.
"""
from __future__ import annotations

import collections
import math
import time

import numpy as np

FRICTION = 0.4                                  # plastic on plastic (motion.FRICTION)
SLIDE_DEG = math.degrees(math.atan(FRICTION))   # 21.8: the tilt at which a part slides on a flat face
SHAFT_PROBE = (2.0, 3.5, 5.0, 9.0, 14.0, 20.0)  # LDU, as motion._settle: stopped within a stud, it only rattles
SHAFT_STEP = 10.0                               # LDU: past a stud, looked at every half stud ...
SHAFT_FAR = 200.0                               # ... until it is off what holds it along its line, ten studs at most
REST_PROBE = (2.0, 5.0, 10.0, 20.0, 40.0)       # LDU: free past 40 - two studs - it goes off what it rests on
PLAY = 5.0                                      # LDU: stopped within this every way, it only rattles
SHAFT_MOST = 150                                # parts: more, sliding on its shafts, is a mechanism (mechanism())
REST_MOST = 400                                 # parts of a resting piece that is shifted
PIECES_MOST = 40                                # resting pieces shifted, the heaviest first
LIGHT_G = 0.05                                  # g: lighter (a sticker, a shape with no inside) is not looked at
BUDGET = 8.0                                    # seconds of shifting, all told
SHAFT_R = 4.0                                   # LDU: a wheel's shaft where its joint gives no radius (a 3.2 mm pin)
TURN_GROUP = 12                                 # parts: a wheel and what is fixed to it, looked through for its axle
BIKE_R = 22.0                                   # LDU: a minifig bicycle's wheel (4719c01.dat: hubs 22 above its foot)
CARRY_DEG, BUMP_DEG = 15.0, 5.0                 # as sturdy.CARRY_DEG, BUMP_DEG
TOUCH_N, POKE_N = 0.5, 2.0                      # as sturdy.TOUCH_N, POKE_N
WORTH_G, STRUCT_G = 20.0, 100.0                 # as sturdy.WORTH_G, STRUCT_G
DOWN = np.array([0.0, 1.0, 0.0])                # LDraw: +y is down
WAYS = {"+x": (1.0, 0.0, 0.0), "-x": (-1.0, 0.0, 0.0), "+z": (0.0, 0.0, 1.0), "-z": (0.0, 0.0, -1.0)}
_NOT_WHEEL = ("holder", "arch", "bearing", "cover", "steering wheel", "wheel hub", "axle", "mudguard", "fork",
              "suspension", "bracket", "spoked wheel centre")

SHAFT_WHAT = "slides out along its shaft"
SLIDE_WHAT = "slides away on what it rests on"
ROLL_WHAT = "rolls away on its wheels"
WHATS = (SHAFT_WHAT, SLIDE_WHAT, ROLL_WHAT)


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _r(v, n=3):
    return [round(float(x), n) + 0.0 for x in v]


def toward(v) -> str:
    """A direction in a word where it is near one of the six (LDraw: +y is down), else its vector."""
    v = _unit(v)
    i = int(np.argmax(np.abs(v)))
    if abs(float(v[i])) > 0.9:
        return ("down" if v[1] > 0 else "up") if i == 1 else ("+" if v[i] > 0 else "-") + "xyz"[i]
    return str(_r(v, 2))


def tilt_out(way, friction=FRICTION) -> float:
    """Degrees the model is tilted (the worst way) before the weight of a smooth shaft takes it out along `way` (a
    unit vector) against friction alone: 0 - it goes as it stands; over 90 - only with the model turned over."""
    c = float(np.clip(np.asarray(way, float) @ DOWN, -1.0, 1.0))
    return max(0.0, math.degrees(math.atan(friction)) - math.degrees(math.asin(c)))


def shaft_says(t) -> str:
    """What the weight of a smooth shaft does, free to come out the way that takes tilt_out() = t degrees."""
    if t <= 0.0:
        return "its weight slides it out as it stands"
    if t <= CARRY_DEG:
        return f"carried tilted {t:.0f} degrees, its weight slides it out"
    if t < 90.0:
        return (f"it stays as it stands and carried tilted {CARRY_DEG:g} degrees; tilted {t:.0f} degrees, its weight "
                f"slides it out")
    return f"its weight keeps it in: only turned over ({t:.0f} degrees), or pulled, does it come out"


def grade(tilt, push, mass_g) -> int:
    """0 nothing to say, 1 holds (listed), 2 fragile, 3 falls apart - as sturdy._grade, for what slides: by the tilt
    whatever its weight (friction grows with the weight it holds), by the push for what is worth a push."""
    if tilt <= 0.0:
        return 3
    big = mass_g >= STRUCT_G
    if tilt < BUMP_DEG or (push is not None and push < TOUCH_N and big):
        return 2 if big else 1
    if tilt < CARRY_DEG or (push is not None and push < POKE_N and mass_g >= WORTH_G):
        return 1
    return 0


def wheelish(title) -> str | None:
    """'tyre', 'wheel' (as Session._wheels_on_floor tells them), 'set' - wheels on an axle that turns in the part
    itself (a train's wheel bogie: one part in the file) - or None."""
    t = " ".join((title or "").lstrip("~=_ ").lower().split())
    if t.startswith(("tyre", "tire")) or " tyre " in f" {t} ":
        return "tyre"
    if "train wheel" in t or ("wheel" in t and "bogie" in t and "plate" not in t) or "wheelset" in t \
            or "wheel set" in t:
        return "set"
    if "bicycle" in t:
        return "bike"                           # (a minifig's bicycle: one part, its wheels turning in it)
    if (t.startswith("wheel ") or " wheel " in f" {t} ") and not any(w in t for w in _NOT_WHEEL):
        return "wheel"
    return None


def _members(lab, solid):
    """label -> its solid parts (an index array), all at once."""
    ks = np.nonzero(solid)[0]
    o = ks[np.argsort(lab[ks], kind="stable")]
    cuts = np.nonzero(np.diff(lab[o]))[0] + 1
    return {int(lab[g[0]]): g for g in np.split(o, cuts) if len(g)}


def _movers(s, insts, rep, solid, ja, jb, cand, gearpos):
    """Parts held to the rest along one line only, free to slide along it as far as joints go: [(parts, u, the
    joints of that line that hold them)]. Each line's joints (kinematics.joint_freedom: "cyl") are taken out of the
    model's joints and what falls apart from the rest along them is what slides; the largest of what they link is
    what it slides in. A gear's mesh holds nothing along a shaft."""
    from .kinematics import joint_freedom
    scope = s.doc().scope
    js = []
    for i, pos in cand:
        j = rep.joints[i]
        try:
            if joint_freedom(j, insts, scope, s.an.cdb) == "cyl":
                js.append((pos, j))
        except Exception:
            continue
    if not js:
        return []
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    lines = []
    for pos, j in js:
        u = _unit(j.axis)
        for ln in lines:
            if abs(float(ln[0] @ u)) > 0.999:
                ln[1].append((pos, j))
                break
        else:
            lines.append((u, [(pos, j)]))
    n = len(insts)
    keep0 = np.ones(len(ja), bool)
    if gearpos:
        keep0[np.asarray(gearpos, np.int64)] = False
    out = []
    for u, rows in lines:
        keep = keep0.copy()
        keep[np.asarray([p for p, _ in rows], np.int64)] = False
        lab = connected_components(coo_matrix((np.ones(int(keep.sum())), (ja[keep], jb[keep])), shape=(n, n)),
                                   directed=False)[1]
        links = collections.defaultdict(set)
        for _, j in rows:
            a_, b_ = int(lab[j.a]), int(lab[j.b])
            if a_ != b_:
                links[a_].add(b_)
                links[b_].add(a_)
        if not links:
            continue
        size = np.bincount(lab[solid], minlength=int(lab.max()) + 1)
        mem = None
        seen = set()
        for c0 in list(links):
            if c0 in seen:
                continue
            cl, todo = [], [c0]
            seen.add(c0)
            while todo:
                c = todo.pop()
                cl.append(c)
                for d in links[c]:
                    if d not in seen:
                        seen.add(d)
                        todo.append(d)
            base = max(cl, key=lambda c: (int(size[c]), -c))
            for c in cl:
                if c == base or not 0 < int(size[c]) <= SHAFT_MOST:
                    continue
                if mem is None:
                    mem = _members(lab, solid)
                parts = mem.get(c)
                if parts is None:
                    continue
                inside = set(parts.tolist())
                out.append((parts, u, [j for _, j in rows if (j.a in inside) != (j.b in inside)]))
    return out


def _resting(lab, cp, cq, solid, floor, floor_of, tol):
    """Pieces joined to nothing that rest on another piece, not on the table: [(parts, what they rest on, the
    parts of theirs that rest on it)]."""
    if not len(cp):
        return []
    out_c = lab[cp] != lab[cq]
    if not out_c.any():
        return []
    by = collections.defaultdict(lambda: (set(), set()))
    for p_, q_ in zip(cp[out_c].tolist(), cq[out_c].tolist()):
        feet, under = by[int(lab[p_])]
        feet.add(p_)
        under.add(q_)
    mem = _members(lab, solid)
    out = []
    for L, (feet, under) in by.items():
        parts = mem.get(L)
        if parts is None or not len(parts) or float(floor_of[parts[0]]) >= floor - tol:
            continue                                    # (on the table: a piece of the scene of its own)
        out.append((parts, sorted(under), sorted(feet)))
    return out


def _turns(k, inside, joints_of, freedom, rimlike):
    """The joint a wheel turns on: from the wheel through what is fixed to it (its rim, an axle in its cross hole),
    the first joint that leaves it turning about a level line - or None: it is fixed to the rest, or nothing says.
    (A tyre "on" the pin inside its wheel only says they belong together, as kinematics takes it: followed, it led
    from a car's tyre into its chassis, and no wheel of it turned.)"""
    group, todo = {k}, collections.deque([k])
    while todo:
        x = todo.popleft()
        js = joints_of.get(x, ())
        for j in js:
            y = j.b if j.a == x else j.a
            if y == x or y not in inside or y in group or j.kind == "tyre":
                continue
            if freedom(j) in ("rev", "cyl") and j.axis is not None and abs(float(_unit(j.axis)[1])) < 0.3:
                return j
        if len(group) >= TURN_GROUP:
            return None
        for j in js:
            y = j.b if j.a == x else j.a
            if y == x or y not in inside or y in group:
                continue
            if j.kind == "tyre" and not (rimlike(x) or rimlike(y)):
                continue
            if freedom(j) == "fixed":
                group.add(y)
                todo.append(y)
    return None


def _rolling(s, insts, feet, inside, lo, hi, joints_of, freedom):
    """Does a piece stand on wheels that turn: (the level way it rolls, the friction of its axles as a share of
    its weight) - or None. Every part it stands on a wheel, a tyre or a train's wheel set, each turning on a level
    shaft, all of them one way."""
    scope = s.doc().scope
    kinds = [wheelish(s.an.title_of(insts[k], scope)) for k in feet]
    if not feet or not all(kinds):
        return None
    rimlike = lambda k: (wheelish(s.an.title_of(insts[k], scope)) == "wheel" or
                         " rim" in f" {s.an.title_of(insts[k], scope).lower()}")
    axes, shares = [], []
    for k, kd in zip(feet, kinds):
        ext = hi[k] - lo[k]
        if kd == "bike":
            # (it runs along its length: its axles across it, the shorter of its level sides)
            ax = np.array([1.0, 0.0, 0.0]) if ext[0] <= ext[2] else np.array([0.0, 0.0, 1.0])
            r_w, r_s = BIKE_R, SHAFT_R
        elif kd == "set":
            # (its axle runs across it: the longer of its level sides; its wheels are what it stands on)
            ax = np.array([1.0, 0.0, 0.0]) if ext[0] >= ext[2] else np.array([0.0, 0.0, 1.0])
            r_w = max(min(float(ext[1]), float(min(ext[0], ext[2]))) / 2.0, 1.0)
            r_s = SHAFT_R
        else:
            j = _turns(k, inside, joints_of, freedom, rimlike)
            if j is None:
                return None
            ax = _unit(np.asarray(j.axis, float) * np.array([1.0, 0.0, 1.0]))
            r_w = max(float(ext[1]) / 2.0, 1.0)              # (standing on its tread: its height is its size)
            r_s = float(j.r) if 0.5 < float(j.r) < r_w else SHAFT_R
        axes.append(ax)
        shares.append(FRICTION * r_s / r_w)
    a0 = axes[0]
    if any(abs(float(a @ a0)) < 0.98 for a in axes[1:]):
        return None                                     # (wheels set different ways: it does not roll one way)
    roll = _unit(np.cross(a0, DOWN))
    return roll, float(np.mean(shares))


def off_after(ks, holds, lo, hi, w) -> float:
    """How far parts `ks` go along w before they are off the parts `holds` that hold them along their line: the
    trailing end of the one past the far end of the other (an axle out of the last of its holes, a wheel off the
    end of its axle) - by the parts' boxes."""
    w = np.asarray(w, float)

    def iv(k_):
        k_ = np.asarray(k_, np.int64)
        c, e = (lo[k_] + hi[k_]) / 2.0 @ w, (hi[k_] - lo[k_]) / 2.0 @ np.abs(w)
        return float((c - e).min()), float((c + e).max())
    return iv(holds)[1] - iv(ks)[0]


def table_gap(floor, low, way) -> float | None:
    """How far a thing whose lowest point is `low` goes along `way` before it meets the table (the model's lowest
    point, `floor`; LDraw's +y is down) - None: the way does not go down."""
    dn = float(np.asarray(way, float) @ DOWN)
    return max(0.0, (float(floor) - float(low)) / dn) if dn > 1e-6 else None


def shaft_steps(d_off) -> list:
    """The distances a shaft is looked at along its line: as far as it goes before it is off what holds it."""
    d_off = min(max(float(d_off), SHAFT_PROBE[0]), SHAFT_FAR)
    far = [SHAFT_PROBE[-1] + SHAFT_STEP * (i + 1) for i in range(int((SHAFT_FAR - SHAFT_PROBE[-1]) / SHAFT_STEP))]
    return [d for d in list(SHAFT_PROBE) + far if d < d_off - 0.5] + [round(d_off, 1)]


def newtons(x) -> str:
    """A force as said: 'under 0.01' for what a figure's tool weighs."""
    return "under 0.01" if x < 0.005 else f"{x:.2f}"


def _probe(stopped, moved, dirn, probe):
    """The first distance of `probe` at which `moved`, shifted along dirn, meets something, and the part it meets:
    (None, None) - nothing within the last."""
    for d in probe:
        hit = []
        if stopped(moved, None, np.asarray(dirn, float), d, hit):
            return d, (hit[0][1] if hit else None)
    return None, None


def look(s, insts, owners, rep, solid, mass, lo, hi, ja, jb, cand, gearpos, lab, cp, cq, floor, floor_of, meant,
         floor_tol=1.0, budget=BUDGET) -> dict:
    """Shafts that can slide out and pieces that rest loose on another - see the module. Rows carry `_parts`
    (instance indices), `_grade`, `_tilt`, `_push`, `_what`, `_how`, `_on` and `_why` for sturdiness() to place."""
    from .kinematics import joint_freedom
    from .motion import _stopper, _what
    t0 = time.time()
    scope = s.doc().scope
    movers = _movers(s, insts, rep, solid, ja, jb, cand, gearpos)
    pieces = _resting(lab, cp, cq, solid, floor, floor_of, floor_tol)
    out = dict(shafts=[], resting=[])
    if not movers and not pieces:
        out["seconds"] = round(time.time() - t0, 2)
        return out
    pieces = [p for p in pieces if float(mass[p[0]].sum()) >= LIGHT_G]
    pieces.sort(key=lambda p: -float(mass[p[0]].sum()))
    big = [p for p in pieces if len(p[0]) > REST_MOST]
    pieces = [p for p in pieces if len(p[0]) <= REST_MOST]
    later = pieces[PIECES_MOST:]
    pieces = pieces[:PIECES_MOST]
    # the joints of what is shifted (one pass over the model's), and what lies near it: two studs round it and more
    want = np.zeros(len(insts), bool)
    near = np.zeros(len(insts), bool)
    offs = []
    for parts, u, line in movers:
        moved_ = set(parts.tolist())
        ends = sorted({j.a if j.a in moved_ else j.b for j in line})
        holds = sorted({j.b if j.a in moved_ else j.a for j in line})
        offs.append({sg: off_after(ends, holds, lo, hi, sg * u) for sg in (1.0, -1.0)})
    for ks, reach in [(m[0], min(max(o_.values()), SHAFT_FAR) + 4.0) for m, o_ in zip(movers, offs)] + \
                     [(p[0], REST_PROBE[-1] + 4.0) for p in pieces]:
        want[ks] = True
        a_, b_ = lo[ks].min(0) - reach, hi[ks].max(0) + reach
        near |= (lo <= b_).all(1) & (hi >= a_).all(1)
    wl = want.tolist()
    mine = [j for j in rep.joints if wl[j.a] or wl[j.b]]
    joints_of = collections.defaultdict(list)
    for j in mine:
        joints_of[j.a].append(j)
        joints_of[j.b].append(j)
    stopped = _stopper(s, scope, insts, rep, world_boxes=(lo, hi), pool=np.nonzero(near & solid)[0], joints=mine)
    free_of = {}

    def freedom(j):
        if id(j) not in free_of:
            try:
                free_of[id(j)] = joint_freedom(j, insts, scope, s.an.cdb)
            except Exception:
                free_of[id(j)] = None
        return free_of[id(j)]

    def ids(ks, n=8):
        return sorted({owners[k] for k in ks}, key=lambda x: (len(x), x))[:n]

    skipped = 0
    for (parts, u, line), off in zip(movers, offs):
        if time.time() - t0 > budget:
            skipped += 1
            continue
        moved = set(parts.tolist())
        # each way: stopped within a stud (it rattles), stopped further on (it slides that far), or nothing stops it
        # till it is off what holds it along its line (it comes out). Down, the table stops it too (an axle upright
        # in a plate on the table stands on its end)
        low_m = float(hi[parts, 1].max())
        far = {}
        for sg in (1.0, -1.0):
            dt = table_gap(floor, low_m, sg * u)
            if dt is not None and dt < SHAFT_PROBE[0]:
                far[sg] = (round(dt, 1), "table")
                continue
            d_, hit_ = _probe(stopped, moved, sg * u, shaft_steps(off[sg] if dt is None else min(off[sg], dt)))
            if d_ is None and dt is not None and dt <= off[sg]:
                d_, hit_ = round(dt, 1), "table"
            far[sg] = (d_, hit_)
        outs = [sg for sg in (1.0, -1.0) if far[sg][0] is None]
        runs = [sg for sg in (1.0, -1.0) if far[sg][0] is not None and far[sg][0] > SHAFT_PROBE[-1]]
        if not outs and not runs:
            continue                    # (stopped both ways within a stud: end play at most - mechanism() says it)
        t, sg = min((tilt_out(sg_ * u), sg_) for sg_ in (outs or runs))
        way = sg * u
        m_ = float(mass[parts].sum())
        holes = sorted({(j.b if j.a in moved else j.a) for j in line})
        lean = math.degrees(math.asin(float(np.clip(way @ DOWN, -1.0, 1.0))))
        mk = bool(meant(parts.tolist()))
        row = dict(parts=ids(parts), n=int(len(parts)), what=_what(s, scope, insts, parts.tolist()),
                   mass_g=round(m_, 1), along=_r(u), way_out=toward(way), slides_on=ids(holes, 4),
                   stopped_within_ldu={toward(sg_ * u): far[sg_][0] for sg_ in (1.0, -1.0)},
                   weight_along_n=round(m_ * 1e-3 * 9.81 * float(way @ DOWN), 3) + 0.0,
                   way_out_below_level_deg=round(lean, 1) + 0.0, tilt_deg=round(t, 1))
        if outs:
            row.update(held_by=f"friction alone: smooth along its line, nothing stops it {toward(way)} till it is "
                               f"off what holds it ({min(off[sg], SHAFT_FAR):.0f} LDU on)",
                       verdict=shaft_says(t))
            g_ = 0 if mk else grade(t, None, m_)
            why_ = ("it slides out along its shaft under its own weight" if t <= 0.0 else
                    f"carried tilted {t:.1f} degrees it slides out along its shaft")
        else:
            d_, hit_ = far[sg]
            by_ = "the table" if hit_ == "table" else owners[hit_] if hit_ is not None else "what is in its way"
            row.update(travel_ldu=d_, verdict=(
                f"it slides {d_:g} LDU along its shaft {toward(way)} and stops against {by_}: " +
                ("its weight slides it there as it stands" if t <= 0.0 else
                 f"carried tilted {t:.0f} degrees, its weight slides it there" if t <= CARRY_DEG else
                 f"tilted {t:.0f} degrees, its weight slides it there") + " - it stays on"))
            g_, why_ = 0, ""
        if mk:
            row["loose_on_purpose"] = True
        row.update(_parts=parts, _grade=g_, _tilt=t, _push=None, _what=SHAFT_WHAT, _how=SHAFT_WHAT, _on=holes,
                   _why=why_)
        out["shafts"].append(row)
    for parts, under, feet in pieces:
        if time.time() - t0 > budget:
            skipped += 1
            continue
        moved = set(parts.tolist())
        m_ = float(mass[parts].sum())
        W = m_ * 1e-3 * 9.81
        roll = _rolling(s, insts, feet, moved, lo, hi, joints_of, freedom)
        if roll is not None:
            r_ = roll[0]
            p_ = _unit(np.cross(r_, DOWN))
            dirs = {f"{toward(r_)} (along its wheels)": (r_, True), f"{toward(-r_)} (along its wheels)": (-r_, True),
                    f"{toward(p_)} (across them)": (p_, False), f"{toward(-p_)} (across them)": (-p_, False)}
        else:
            dirs = {k_: (np.array(v_), False) for k_, v_ in WAYS.items()}
        found = {}
        for name, (v_, rolls_) in dirs.items():
            d_, hit_ = _probe(stopped, moved, v_, REST_PROBE)
            found[name] = (d_, hit_, rolls_)
        mk = bool(meant(parts.tolist()))
        row = dict(parts=ids(parts), n=int(len(parts)), what=_what(s, scope, insts, parts.tolist()),
                   mass_g=round(m_, 1), rests_on=ids(under, 3),
                   **({"on_wheels": f"they turn: the friction in their axles holds it, {roll[1]:.3f} of its weight"}
                      if roll is not None else {}),
                   stopped_within_ldu={k_: d_ for k_, (d_, _, _) in found.items()})
        open_ = {k_: v_ for k_, v_ in found.items() if v_[0] is None or v_[0] > PLAY}
        g_, t, pu, rolls = 0, 90.0, None, False

        def cost(v_):
            share_ = roll[1] if v_[2] else FRICTION
            return math.degrees(math.atan(share_)), share_ * W
        if not open_:
            row["verdict"] = (f"held in place by the faces round it (it moves {PLAY:g} LDU at the most any way), "
                              f"joined to nothing: lifted, it comes off")
        else:
            # the way it goes off first (where one does), else the way it moves most easily
            name, (d_, hit_, rolls) = min(open_.items(), key=lambda kv: (kv[1][0] is not None,) + cost(kv[1]))
            t, pu = cost((d_, hit_, rolls))
            verb = "rolls" if rolls else "slides"
            if d_ is not None:
                by_ = owners[hit_] if hit_ is not None else "what is in its way"
                row["verdict"] = (f"it {verb} {d_:g} LDU at the most {name} and stops against {by_}: a push of "
                                  f"{newtons(pu)} N at its foot, or a tilt of {t:.1f} degrees, moves it that far - it "
                                  f"stays on what it rests on")
                row["travel_ldu"] = d_
            else:
                row["verdict"] = (f"nothing stops it within two studs {name}: a push of {newtons(pu)} N at its foot, "
                                  f"or a tilt of {t:.1f} degrees, {verb} it away" +
                                  ("" if rolls else
                                   f" (sideways on its wheels: friction {FRICTION:g} taken - rubber tyres grip more)"
                                   if roll is not None else f" (flat on it: friction {FRICTION:g})"))
                g_ = 0 if mk else grade(t, pu, m_)
            row.update(push_n=round(pu, 3), tilt_deg=round(t, 1))
        if mk:
            row["loose_on_purpose"] = True
        elif g_ < 1:
            # (a piece joined to nothing that rests on another is never "sturdy": lifted it comes off. Reported
            # at least as "holds", unless it is marked loose_on_purpose)
            g_ = 1
        what_ = ROLL_WHAT if rolls else SLIDE_WHAT
        row.update(_parts=parts, _grade=g_, _tilt=t, _push=pu, _what=what_, _how=what_, _on=list(under),
                   _why=(f"a push of {newtons(pu)} N at its foot, or a tilt of {t:.1f} degrees, "
                         f"{'rolls' if rolls else 'slides'} it away" if pu is not None else ""))
        out["resting"].append(row)
    skipped += len(later)
    if skipped or big:
        out["not_looked_at"] = dict(
            n=skipped + len(big),
            what=(f"{skipped} not shifted (out of the {budget:g} seconds this has, or past the {PIECES_MOST} heaviest "
                  f"pieces)" if skipped else "") +
                 ("; " if skipped and big else "") +
                 (f"{len(big)} piece(s) of more than {REST_MOST} parts resting on another, not shifted" if big else ""))
    out["seconds"] = round(time.time() - t0, 2)
    return out


def summary(sl) -> str:
    """The rows in a line."""
    if sl.get("error"):
        return f"not looked at: {sl['error']}"
    sh, rs = sl.get("shafts", []), sl.get("resting", [])
    bits = []
    if sh:
        run = sum(1 for r in sh if "travel_ldu" in r)
        out_ = [r for r in sh if "travel_ldu" not in r]
        now = sum(1 for r in out_ if r["tilt_deg"] <= 0.0)
        carry = sum(1 for r in out_ if 0.0 < r["tilt_deg"] <= CARRY_DEG)
        stay = len(out_) - now - carry
        bits.append(f"{len(sh)} shaft(s) nothing stops within a stud along their line: " + ", ".join(
            x for x in ((f"{now} slide out under their own weight" if now else ""),
                        (f"{carry} slide out carried tilted {CARRY_DEG:g} degrees or less" if carry else ""),
                        (f"{stay} stay in (tilted further, or turned over, they come out)" if stay else ""),
                        (f"{run} slide further and stop, and stay on" if run else "")) if x))
    if rs:
        held = sum(1 for r in rs if r["verdict"].startswith("held in place"))
        short = sum(1 for r in rs if "travel_ldu" in r)
        rolls = sum(1 for r in rs if r["verdict"].startswith("nothing stops") and " rolls " in r["verdict"])
        slides = len(rs) - held - short - rolls
        mk = sum(1 for r in rs if r.get("loose_on_purpose"))
        bits.append(f"{len(rs)} piece(s) rest joined to nothing on another" +
                    (f" ({mk} marked loose on purpose)" if mk else "") + ": " + ", ".join(
            x for x in ((f"{rolls} roll away at a tilt of a few degrees" if rolls else ""),
                        (f"{slides} slide away at a tilt of {SLIDE_DEG:.0f} degrees, or a push of {FRICTION:g} times "
                         f"their weight" if slides else ""),
                        (f"{short} move a little and stop" if short else ""),
                        (f"{held} are held by the faces round them" if held else "")) if x))
    if not bits:
        return ("nothing slides: no shaft is free in its holes, and no piece rests loose on another (sturdiness() "
                f"looks at what slides with friction {FRICTION:g}, plastic on plastic)")
    nl = sl.get("not_looked_at")
    return "; ".join(bits) + (f"; {nl['what']}" if nl else "")
