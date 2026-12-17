"""The session's side of kinematics: part ids in and out, what collides or comes apart along a motion, and
poses written back into the model."""
from __future__ import annotations

import collections
import copy
import math
from fractions import Fraction

import numpy as np

from .analysis import joint_holds, joint_moves
from .gears import Gears
from .kinematics import FREE, LC, TELESCOPE_IN, Mechanism, describe_twist, track, _line
from .ldraw import base_name

TURN = 2 * math.pi


def _index(owners, rid):
    """Instance index of a part id; a placed submodel's id gives its first part."""
    if rid is None:
        return None
    for k, o in enumerate(owners):
        if o == rid:
            return k
    for k, o in enumerate(owners):
        if o.split(".")[0] == rid:
            return k
    return None


def build(s, model=None, ground=None, skip_meshes=None, shifts=None, rolling=False, parts_only=False, slide_parts=()):
    """The model's mechanism, settled (idle spins held, axial play looked at); kept until the model changes.
    skip_meshes: pairs of instances (frozensets) whose gear mesh is left out - built afresh, not kept.
    shifts: where the driving rings stand, {ring id: gear id | "middle"}, in place of what shift() noted in the
    model - built afresh, not kept.
    rolling: the wheels that stand on the table are tied to it (_road_meshes) - kept as well, beside the
    mechanism as it stands; ValueError where no two wheels can be.
    parts_only: (None, insts, owners, rep, model) - the parts as the mechanism takes them (assemblies opened,
    driving rings where they stand, a kept pose) and their check, without the mechanism: what plan() reads. Nothing
    after the check moves a part or changes the report, so these are the full build's own; kept as long as it.
    parts_only="unchecked": the same parts, rep None (or the check, where it is kept already) - plan() of a few
    cells checks the parts over them alone; kept likewise.
    slide_parts: ids of parts that slide - on two parallel shafts at once, an outrigger on its two axles: held so
    they are not taken as one piece with what they slide in (kept apart from the plain one)."""
    mname = s._model_name(model) if model else s.main
    doc = s.doc()
    slide_parts = tuple(sorted(str(x) for x in (slide_parts or ())))
    if slide_parts:
        rolling = False
        hs_ = getattr(s, "_mech_cache_slide", None)
        if not skip_meshes and shifts is None and hs_ is not None and hs_[0] is doc and \
                hs_[1] == (mname, ground, slide_parts):
            return hs_[2]
    hit = getattr(s, "_mech_cache_road" if rolling else "_mech_cache", None)
    # (the rolling one is kept only as long as the plain one it was made beside: a ring shifted, a string or
    # a belt noted - whatever lets go of the plain one lets go of this one too. A shift left the car rolling
    # in the gear it had been in)
    if not slide_parts and not skip_meshes and shifts is None and hit is not None and hit[0] is doc and \
            hit[1] == (mname, ground) and (not rolling or hit[3] is getattr(s, "_mech_cache", None)):
        return hit[2]
    if parts_only and not skip_meshes and shifts is None and not rolling:
        ph = getattr(s, "_parts_cache", None)
        if ph is not None and ph[0] is doc and ph[1] == (mname, ground):
            return ph[2]
        pu = getattr(s, "_parts_unchecked", None) if parts_only == "unchecked" else None
        if pu is not None and pu[0] is doc and pu[1] == (mname, ground):
            return pu[2]
    road = None
    if rolling:
        m0_, i0_, o0_, _, _ = build(s, model, ground)           # (the wheels are found on the model as it stands)
        road = _road_meshes(s, m0_, i0_, o0_)
    insts, owners = s._instances_of(mname)
    line_insts = insts                                  # (as the model's lines have them)
    scope = doc.scope
    # a pose kept beside the model (Session._stand: the studio's motions, each from where the last left the
    # model): the parts are taken where they stand in it, not where the model's lines have them
    st_ = getattr(s, "_stand", None)
    across = []
    insts, owners, fixed_groups, sliders, screws = _expand(s, scope, insts, owners,
                                                           stand=st_[1] if st_ and st_[0] == mname else None,
                                                           across=across)
    # (a step that fails is left out, and said: mech.steps_failed, mechanism()["not_looked_at"]. Left out and
    # not said, one comparison that raised took every body held by faces out of a model, and nothing showed it)
    fails = []
    # the pairs a slider with its stroke joins, whatever the part data makes of their fit: the two parts of a
    # strut placed as such, and the pieces on either side of the slide inside a one-part assembly (a shock
    # absorber pushed in: its spring, which goes with the piston, reaches the seat in the cylinder - "joined",
    # and the shock absorber was one rigid piece from there on)
    strut_pairs = list(across)
    try:
        sl_, fx_ = _loose_struts(s.lib, insts, skip={k for sl in sliders for k in sl[:2]})
        sliders, fixed_groups = sliders + sl_, fixed_groups + fx_
        strut_pairs = list(across) + [(int(x_[0]), int(x_[1])) for x_ in sl_]
    except Exception as e_:
        fails.append(("struts placed as two parts", repr(e_)[:160]))
    # driving rings: the gear a ring stands in turns with the ring's shaft, the others free on it (shifting.py)
    sel = []
    try:
        from . import shifting as _shifting
        sel = _shifting.sites(insts)
        if sel:
            notes_ = shifts
            if notes_ is None:
                mdl_ = s.model(model)
                s._poses(mdl_)
                notes_ = dict(getattr(mdl_, "shifts", {}))
                # ... and a ring noted in its own submodel (shift(ring, gear, model=<the submodel>)) stands so
                # in every model that places it, unless that model says otherwise
                for st_ in sel:
                    o_ = owners[st_["ring"]]
                    if "." not in o_ or o_ in notes_:
                        continue
                    try:
                        sub_ = s.model(insts[st_["ring"]].path[-1][0])
                        s._poses(sub_)
                        to_ = getattr(sub_, "shifts", {}).get(o_.rsplit(".", 1)[1])
                        if to_:
                            notes_[o_] = to_ if to_ == "middle" else o_.rsplit(".", 1)[0] + "." + to_
                    except Exception:
                        pass
            for st_ in sel:
                _shifting.settle(st_, owners, notes_)
    except Exception as e_:
        sel = []
        fails.append(("driving rings", repr(e_)[:160]))
    if parts_only == "unchecked" and not rolling:
        out_ = (None, insts, owners, None, mname)
        if not skip_meshes and shifts is None:
            s._parts_unchecked = (doc, (mname, ground), out_)
        return out_
    # (the parts as the model's lines have them - nothing opened, posed or moved: the check the session keeps for
    # this state, where it has one, is theirs. physics() had just checked a campus of 375,000 parts, and the
    # mechanism checked it again: a minute; round 36)
    rep = None
    if not sel and len(insts) == len(line_insts) and all(a is b for a, b in zip(insts, line_insts)):
        rep = _kept_check(s, mname, insts)
    if rep is None:
        rep = s.an.check(insts, scope, depth=False)
    if parts_only and not rolling:
        # (the mechanism below - two kinematic trees, what sits on what, what faces hold - took 6 of plan()'s 8
        # seconds on a 7,800-part street)
        out_ = (None, insts, owners, rep, mname)
        if not skip_meshes and shifts is None:
            s._parts_cache = (doc, (mname, ground), out_)
        return out_
    # a ring slides on its joiner - a lever's catch pushes it into a gear and out again - and turns with it
    ring_sl, apart = [], set()
    if sel:
        try:
            _shifting.carriers(sel, insts, rep.joints)
            ring_sl = _shifting.sliders(sel)
            apart = {st_["ring"] for st_ in sel if st_.get("carrier") is not None}
            fixed_groups = list(fixed_groups) + _shifting.fixed(sel)
        except Exception as e_:
            sel, ring_sl, apart = [], [], set()
            fails.append(("driving rings", repr(e_)[:160]))
    screws += _actuators(s, scope, insts, rep, {k for sc in screws for k in (sc.pa, sc.pb, sc.pc)})
    gears = getattr(s.an, "_gears", None)
    if gears is None:
        gears = s.an._gears = Gears(s.an)
    gk = _index(owners, ground) if ground else None
    if ground and gk is None:
        raise KeyError(f"no part {ground!r} to take as the ground")
    # what a string lifts may slide on rails: those parts are named to the mechanism (see Mechanism._sliding)
    sliding = set()
    try:
        mdl_ = s.model(model)
        s._poses(mdl_)
        for st_ in getattr(mdl_, "strings", {}).values():
            k_ = _index(owners, st_["path"][-1].split(":")[0])
            if k_ is not None:
                sliding.add(k_)
    except Exception:
        sliding = set()
    rails_ = {k_ for k_ in (_index(owners, p_) for p_ in slide_parts) if k_ is not None}
    try:
        belt_meshes, belt_errs = _belt_meshes(s, scope, insts, owners, model)
    except Exception as e_:
        belt_meshes, belt_errs = [], {}
        fails.append(("belts", repr(e_)[:160]))
    if road is not None:
        belt_meshes = list(belt_meshes) + list(road[0])
    mech = Mechanism(insts, scope, rep.joints, s.an, gears, ground=gk, fixed_groups=fixed_groups,
                     sliders=list(sliders) + ring_sl, skip_meshes=skip_meshes or (), screws=screws, sliding=sliding,
                     belts=belt_meshes, apart=apart, struts=strut_pairs, rails=rails_)
    # shafts made to slide between their stops (a piston on a cam) are bodies, not axles that ride in a hole
    followers = []
    try:
        followers = _followers(s, mech, insts, rep)
    except Exception as e_:
        fails.append(("shafts that slide between their stops", repr(e_)[:160]))
    keep = {k_ for f_ in followers for k_ in f_["parts"]}
    if keep:
        mech = Mechanism(insts, scope, rep.joints, s.an, gears, ground=gk, fixed_groups=fixed_groups,
                         sliders=list(sliders) + ring_sl, skip_meshes=skip_meshes or (), screws=screws,
                         sliding=sliding, belts=belt_meshes, apart=apart, struts=strut_pairs, keep=keep, rails=rails_)
    # a single part joined to nothing that sits on one body, the faces of that body round it - a trim piece on
    # a pin's end, a part whose fit the part data does not describe: it goes with that body. (Left standing
    # where it was drawn it was in the way of the body it sits on at once: a wheel loader's sliding rear body
    # "rested against" the twelve trim blades on its own wheels and went nowhere)
    sits = []
    if len(mech.grounds) > 1:
        try:
            sits = _sits_on(s, mech, insts, owners, rep)
        except Exception as e_:
            sits = []
            fails.append(("loose parts that sit on a body", repr(e_)[:160]))
        if sits:
            mech = Mechanism(insts, scope, rep.joints, s.an, gears, ground=gk,
                             fixed_groups=list(fixed_groups) + [[to_, k_] for k_, _, to_ in sits],
                             sliders=list(sliders) + ring_sl, skip_meshes=skip_meshes or (), screws=screws,
                             sliding=sliding, belts=belt_meshes, apart=apart, struts=strut_pairs, keep=keep,
                             rails=rails_)
    mech.sits_on = [(k_, on_) for k_, on_, _ in sits]
    mech.followers = followers
    mech.selectors = sel
    # what hangs on one pin and cannot swing on it, the faces round it being in the way both ways, turns about
    # that pin only as what holds it does (a steering arm on one pin of its knuckle, lying between the axle
    # above and the track rod below: taken to flap on that pin, an official set's steering stood still at 0
    # degrees - the flap was the lighter motion, and it ran into those faces at once)
    held, racks = [], []
    if FACES_HOLD:
        try:
            hits = _prober(s, mech, insts, rep)
        except Exception as e_:
            hits = None
            fails.append(("what the faces hold", repr(e_)[:160]))
        if hits is not None:
            try:
                racks = _racks_on_faces(mech, insts, owners, hits)
            except Exception as e_:
                racks = []
                fails.append(("racks guided by faces", repr(e_)[:160]))
            if racks:
                mech.rels += [r_["joint"] for r_ in racks]
                mech._groups = None
                # a guide that leaves the rack unable to move at all is not its guide: a rack that rocks as it
                # runs, pinned to a lever at its end - the walls on either side keep it in its plane, not on
                # a line (8848, 8859: their pinions could not turn any more)
                dead = [r_ for r_ in racks if not _can_move(mech, r_["body"])]
                if dead:
                    mech.rels = [r for r in mech.rels if not any(r is d_["joint"] for d_ in dead)]
                    racks = [r_ for r_ in racks if not any(r_ is d_ for d_ in dead)]
                    mech._groups = None
            try:
                held = _held_by_faces(mech, insts, owners, hits)
            except Exception as e_:
                held = []
                fails.append(("bodies held by faces", repr(e_)[:160]))
    mech.steps_failed = fails
    mech.selectors = sel
    mech.racks_on_faces = racks
    mech.face_locks = [h["lock"] for h in held]
    mech._groups = None
    mech.held_by_faces = held
    mech.belt_errs = belt_errs
    mech.inside = {k for grp in fixed_groups for k in grp} | {x for sl in sliders for x in sl[:2]}
    mech.loose_slides = _settle(s, mech, insts, rep)

    mech.road = None if road is None else road[1]

    out = (mech, insts, owners, rep, mname)
    if slide_parts:
        if not skip_meshes and shifts is None:
            s._mech_cache_slide = (doc, (mname, ground, slide_parts), out)
        return out
    if not skip_meshes and shifts is None:
        if rolling:
            s._mech_cache_road = (doc, (mname, ground), out, getattr(s, "_mech_cache", None))
        else:
            s._mech_cache = (doc, (mname, ground), out)
    return out


def _on_parallel_shafts(s, model, ground, part):
    """A part one piece with its frame by two or more parallel shafts alone, taken to slide along them (build()
    with slide_parts): {shafts, travel, unit, what} - its travel in drive()'s `by` (positive: up, +x or +z,
    as every slide), from where a shaft would come out of its hole at the one end to the other; or None
    where, so taken, it is still one piece with the frame."""
    mech, insts, owners, rep, mname = build(s, model, ground, slide_parts=(part,))
    k = _index(owners, part)
    a = mech.body_of(k) if k is not None else None
    if a is None or a in mech.grounds:
        return None
    rr = [r for r in mech.rels if getattr(r, "rails", False) and a in (r.a, r.b)]
    if len(rr) < 2:
        return None
    from .kinematics import upright
    u0 = upright(rr[0].u)
    lo, hi = -1e9, 1e9
    for r in rr:
        c = float(u0 @ r.u) * (1.0 if r.a == a else -1.0)
        t0, t1 = sorted((r.lim[0] / c, r.lim[1] / c))
        lo, hi = max(lo, t0), min(hi, t1)
    return dict(shafts=[dict(shaft=owners[r.pa], hole=owners[r.pb]) for r in rr][:6],
                travel=[round(lo, 1), round(hi, 1)], unit=f"LDU along {[round(float(v), 3) for v in u0]}",
                what=f"{part} slides on {len(rr)} parallel shafts at once: it goes along them, from where a shaft "
                     f"would come out of its hole at the one end (half a stud of it left in) to the other - "
                     f"`travel`, in by= as drive() takes it; where it meets something first it stops there")


ROAD_TOL = 8.0          # LDU: a wheel whose lowest point is this far above the lowest wheel's is not on the table


def _road_meshes(s, mech0, insts, owners) -> tuple:
    """`rolling`: the wheels that stand on the table, tied to it. Pushed along, a model's wheels all run on the
    table at one speed - the one way to ask what a car does as it rolls: a differential between two wheels
    leaves each free to turn by itself, so driven from one wheel the other stands (the engine at half the
    rolling car's speed, and a gearbox's table "neutral" in every row - three audits of official cars asked
    for exactly this, "the four wheels tied to the road"). -> (a mesh from the first such wheel to each other
    one, what to say of them). A wheel: a tyre (a rim where there is none) round about a level axis, on a body
    that can turn; on the table: its lowest point within ROAD_TOL of the lowest of them. One for each body
    (twin tyres are one wheel)."""
    from .gears import Mesh
    scope = mech0.scope
    found, fixed = {}, []
    for want in ("tyre", "rim"):
        for k, ins in enumerate(insts):
            if ins.role != "part":
                continue
            try:
                if s.an.kind_of(ins, scope).kind != want:
                    continue
            except Exception:
                continue
            b = mech0.body_of(k)
            if b is None or b in found:
                continue
            rnd = _round_about(scope, ins.part, s.an._key(scope, ins.part))
            f = scope.flat(ins.part)
            if rnd is None or f is None or not len(f.tris):
                continue
            ax, c, _ = rnd
            V = np.asarray(f.tris, float).reshape(-1, 3) - np.asarray(c, float)
            r = float(np.hypot(*[V[:, i] for i in range(3) if i != ax]).max())
            R = ins.m[:3, :3]
            u = R[:, ax] / max(float(np.linalg.norm(R[:, ax])), 1e-9)
            if abs(float(u[1])) > 0.25:
                continue                                    # (not upright on its tread: a spare lying on a roof)
            o = R @ np.asarray(c, float) + ins.m[:3, 3]
            sc = float(np.linalg.norm(R[:, (ax + 1) % 3]))
            if abs(sc - 1.0) > 1e-3:
                r *= sc                                     # (a part placed scaled. Not the last digits of a
                #                                             turned model's matrix: two tyres of one kind are
                #                                             of one size, or 7/3 comes out as 2.33334)
            low = float(o[1]) + r * math.sqrt(max(0.0, 1.0 - float(u[1]) ** 2))
            # the line it turns about is its joint's, not its drawing's: a tyre drawn a fraction off its rim,
            # or turned a fraction of a degree, would have the wheel held about a line it cannot turn about
            # (a twentieth of a percent off in every ratio, and worse the further off)
            best = None
            for r_ in mech0.rels:
                if r_.kind not in ("rev", "cyl") or b not in (r_.a, r_.b) or r_.u is None:
                    continue
                uj = np.asarray(r_.u, float) / max(float(np.linalg.norm(r_.u)), 1e-9)
                if abs(float(uj @ u)) < 0.985:
                    continue
                w_ = o - np.asarray(r_.p, float)
                off_ = float(np.linalg.norm(w_ - uj * float(w_ @ uj)))
                if off_ <= 6.0 and (best is None or off_ < best[0]):
                    best = (off_, np.asarray(r_.p, float) + uj * float(w_ @ uj), uj if float(uj @ u) > 0 else -uj)
            if best is not None:
                o, u = best[1], best[2]
            found[b] = (k, o, u, r, low)
        if found:
            break
    if found:
        table = max(w[4] for w in found.values())
        found = {b: w for b, w in found.items() if w[4] >= table - ROAD_TOL}
        fixed = sorted(owners[w[0]] for b, w in found.items() if b in mech0.grounds)
        found = {b: w for b, w in found.items() if b not in mech0.grounds}
    wheels = sorted(found.values(), key=lambda w: owners[w[0]])
    if len(wheels) < 2:
        raise ValueError("rolling: no two wheels that can turn stand on the table (a wheel: a tyre, or a rim "
                         "without one, upright, its lowest point level with the lowest wheel's)" +
                         (f" - {fixed} cannot turn: part of the frame" if fixed else ""))
    k0, o0, u0, r0, _ = wheels[0]
    t0 = np.cross(u0, [0.0, 1.0, 0.0])
    meshes = []
    for k, o, u, r, _ in wheels[1:]:
        sb = 1.0 if float(np.cross(u, [0.0, 1.0, 0.0]) @ t0) >= 0 else -1.0
        meshes.append(Mesh(k0, k, "road", "road", 0, 0, o0, u0, o, u, ra=r0, rb=r, sa=1.0, sb=sb, label="the table"))
    say = dict(wheels=[dict(part=owners[w[0]], radius_ldu=round(w[3], 1)) for w in wheels],
               what=f"the {len(wheels)} wheels that stand on the table are tied to it: all run on it at one speed, "
                    "as when the model is pushed along in a straight line on the flat - nothing steers and nothing "
                    "springs meanwhile (each wheel's axle stays where it is). A differential between two of them "
                    "turns as a whole; what the wheels drive (an engine, a fan) turns as it does in the rolling "
                    "model")
    if fixed:
        say["cannot_turn"] = fixed
    return meshes, say


FACES_HOLD = True       # (off: the joints alone say what can swing - to compare with)
SITS_REACH = 2.5        # LDU a loose part is shifted each way to see what holds it


def _sits_on(s, mech, insts, owners, rep, most: int = 80) -> list:
    """Single parts joined to nothing that sit on one rigid body: [(the part, the part of that body it sits on,
    the part of that body it is made one piece with)].
    Sits on: it is into parts of that body as drawn, or shifted SITS_REACH each of the six ways it runs into
    parts of that body on four of them at least - and into nothing of any other body.
    One piece with: the part it sits on, or - when that is a pin that only rides in the body - a part of the
    body itself. (Made one with the pin, pin and part became a body of their own turning in the hole, and what
    the pin sat in was "held to two bodies": an assembly the faces round it had held was let swing again.)"""
    tied = {k for m_ in getattr(mech, "meshes", []) for k in (m_.a, m_.b)}
    in_rel = {b for r in mech.rels for b in (r.a, r.b)}
    loose = [g for g in mech.grounds if g != mech.ground and g not in in_rel and len(mech.all_parts(g)) == 1
             and not (set(mech.all_parts(g)) & tied)]
    if not loose:
        return []
    body_k = {k: mech.body_of(k) for k in mech.parts}
    clash, of_body = _clasher(s, mech, insts, owners, rep, body_k)
    loose_set = set(loose)
    built = collections.defaultdict(set)
    for c in rep.collisions:
        if c.kind == "collision":
            built[c.a].add(c.b)
            built[c.b].add(c.a)
    out = []
    for g in loose[:most]:
        ks = of_body.get(g, [])
        if len(ks) != 1:
            continue
        k = ks[0]
        others, ways = set(built.get(k, ())), 0
        for v in ((1.0, 0, 0), (-1.0, 0, 0), (0, 1.0, 0), (0, -1.0, 0), (0, 0, 1.0), (0, 0, -1.0)):
            h = clash({g: (np.eye(3), np.asarray(v, float) * SITS_REACH)}, [k])
            hit = {y if x == k else x for x, y in h}
            if hit:
                ways += 1
                others |= hit
        bodies = {body_k.get(o) for o in others}
        if len(bodies) != 1 or None in bodies or (bodies & loose_set):
            continue
        if ways >= 4 or built.get(k):
            on_ = min(others)
            core = mech.body_parts.get(next(iter(bodies)), [])
            out.append((k, on_, on_ if (on_ in core or not len(core)) else min(core)))
    return out


def _prober(s, mech, insts, rep):
    """What a set of parts runs into when it is moved as one piece with everything else as it stands: a function
    (parts, 4 x 4 move, bodies that go with it, most) -> [(part, the part in its way, that part's body)].
    In the way: deeper than 0.9 LDU, a part it is not joined to, and not in it as drawn already.
    hits.solid: which instances are parts at all."""
    from .collide import Collider
    scope = mech.scope
    col = Collider(lambda ins: scope.flat(ins.part), s.an.cache)
    keys = [s.an._key(scope, i.part) for i in insts]
    solid = np.array([i.role in ("part", "chain") for i in insts], bool)
    lo, hi = col.aabbs(insts, keys)
    lo[~solid], hi[~solid] = np.inf, -np.inf
    pk = lambda x, y: (min(x, y), max(x, y))
    joined = {pk(j.a, j.b) for j in rep.joints if j.kind != "align"}

    def hits(parts, Mx, with_=(), most=6):
        mine = set(parts)
        P = []
        for k in parts:
            c = copy.copy(insts[k])
            c.m = Mx @ insts[k].m
            P.append(c)
        plo, phi = col.aabbs(P, [keys[k] for k in parts])
        hit = []
        for i, k in enumerate(parts):
            if not np.isfinite(plo[i]).all():
                continue
            for y in np.where(((hi > plo[i]) & (lo < phi[i])).all(1))[0]:
                y = int(y)
                if y in mine or pk(k, y) in joined:
                    continue
                by = mech.body_of(y)
                if by is None or by in with_:
                    continue
                if col.test(P[i], insts[y], keys[k], keys[y], delta=0.45) is None:
                    continue
                if col.test(insts[k], insts[y], keys[k], keys[y], delta=0.45) is not None:
                    continue                             # (in each other as drawn already: no news)
                hit.append((k, y, by))
                if len(hit) >= most:
                    return hit
        return hit
    hits.solid = solid
    return hits


def _slides_as_held(mech, g, drv, hold_b) -> bool:
    """With this joint's slide let go in g: does what stands between faces (mech.held_slides, see _settle)
    slide again - the joint one of those held for it, or half the bodies of such a lot going with the driver?"""
    rows = getattr(mech, "held_slides", None)
    if not rows:
        return False
    if id(drv["rel"]) in mech.held_slide_rels:
        return True
    V = g.velocity({}, drv, hold_b)[0]
    if V is None:
        return False
    tw = g.twists({}, V)
    goes = {b for b in g.bodies
            if float(np.linalg.norm(tw[b][0])) > 1e-7 or float(np.linalg.norm(tw[b][1])) > 1e-6}
    return any(len(goes & h["bodies"]) >= max(2, (len(h["bodies"]) + 1) // 2) for h in rows)


def _can_move(mech, body) -> bool:
    """Has the body any motion left in the mechanism as it now stands?"""
    g = mech.group_of(body)
    if g is None or body not in g.col:
        return False
    N = g.null0()[0]
    k = g.col[body]
    return bool(N.shape[1]) and float(np.abs(N[k:k + 6]).max()) > 1e-6


def _freedoms_against(mech, g, X, Z) -> int:
    """How many independent motions the joints leave body X against body Z, as built (Z not of the group:
    against the frame). A group's six numbers a body: its angular velocity times LC, the velocity of its
    reference point - Z's are taken to X's reference point before they are taken off."""
    from .kinematics import LC
    N = g.null0()[0]
    k = g.col[X]
    A = np.array(N[k:k + 6], float)
    kz = g.col.get(Z)
    if kz is not None:
        B = N[kz:kz + 6]
        r = (np.asarray(mech.c0[X], float) - np.asarray(mech.c0[Z], float)) / LC
        A[:3] -= B[:3]
        A[3:] -= B[3:] + np.cross(B[:3].T, r).T
    return int(np.linalg.matrix_rank(A, tol=1e-6)) if A.shape[1] else 0


def _racks_on_faces(mech, insts, owners, hits, d=2.0, most=150) -> list:
    """Racks in mesh that no joint keeps on their line: a steering rack lying in a channel of beams under its
    pinion with a link on a ball at either end, the leg of an outrigger, the inner section of a boom. By its
    joints such a rack may lift, roll and yaw as well as slide (the motion that costs least rolled one 81
    degrees for 6 of its suspension's, straight into its housing); in the hand the faces round it keep it on
    its line. Shifted `d` LDU away from its pinion and to either side, with everything else as it stands:
    in the way at least two of those three ways -> it is taken to slide along its length against the body
    that is in the way (the one in most ways; the frame before another). Each row: the rack, its body, its
    parts, what it slides against, what is in the way each way, and the joint that says so to the mechanism.
    Not a rack that is the frame, one nothing holds at all (taken to slide already: Mechanism.assumed), one
    whose joints leave it a single freedom - in all, or against the body that is in its way (two rails, the
    two arms of a steering parallelogram: a rack carried on two levers swings a little toward them as it
    runs, and kept on a straight line it stood at a dead point after 5 degrees of its pinion) -, nor a body
    of more than `most` parts."""
    from .kinematics import Rel, _unit
    racks = collections.defaultdict(list)
    for m in mech.meshes:
        if m.kind == "rack":
            X = mech.body_of(m.b)
            if X is not None and X in mech.body_parts and X not in mech.grounds:
                racks[X].append(m)
    out = []
    size = {}
    big = lambda b: size.setdefault(b, len(mech.all_parts(b)))
    for X, ms in racks.items():
        m = ms[0]
        rels = [r for r in mech.rels if X in (r.a, r.b)]
        if any(q.b in mech.assumed for q in ms) or any(r.kind == "pri" for r in rels):
            continue
        g = mech.group_of(X)
        if g is None or X not in g.col:
            continue                                     # (it cannot move at all)
        N = g.null0()[0]
        k = g.col[X]
        if N.shape[1] == 0 or int(np.linalg.matrix_rank(N[k:k + 6], tol=1e-6)) <= 1:
            continue                                     # (its joints leave it one freedom: they guide it)
        parts = [k_ for k_ in mech.all_parts(X) if hits.solid[k_]]
        if not parts or len(parts) > most:
            continue
        u = _unit(np.asarray(m.ub, float))
        d0 = np.asarray(m.oa, float) - np.asarray(m.ob, float)
        n = d0 - float(d0 @ u) * u
        if float(np.linalg.norm(n)) < 1e-6:
            continue
        n = _unit(n)
        w = np.cross(u, n)
        # (what is joined to it goes with it or is its guide already; its pinions are no wall to it)
        with_ = {(r.b if r.a == X else r.a) for r in rels} | {mech.body_of(q.a) for q in ms} | {X}
        ways = {}
        for name, v in (("behind", -n), ("side", w), ("other_side", -w)):
            Mx = np.eye(4)
            Mx[:3, 3] = d * v
            h = hits(parts, Mx, with_)
            if h:
                ways[name] = h
        if len(ways) < 2:
            continue
        n_in = collections.Counter(by for h in ways.values() for by in {b_ for _, _, b_ in h})
        Z = max(sorted(n_in), key=lambda b: (n_in[b], b in mech.grounds, big(b)))
        if _freedoms_against(mech, g, X, Z) <= 1:
            continue                                     # (against that body its joints guide it already)
        zpart = next(y for h in ways.values() for _, y, by in h if by == Z)
        out.append(dict(rack=m.b, pinion=m.a, body=X, parts=parts, against_body=Z,
                        against="the frame" if Z in mech.grounds else owners[zpart],
                        along=[round(float(x), 3) for x in u],
                        in_the_way={name: sorted({owners[y] for _, y, _ in h}) for name, h in ways.items()},
                        joint=Rel(X, Z, "pri", np.asarray(m.ob, float), u, m.b, zpart, made="faces")))
    return out


def _small_pieces(mech, owners=None) -> dict:
    """The model's small loose pieces - assemblies that no joint ties to anything else, LOOSE_SMALL parts at
    most, other than the one the model is looked at against (the largest, or the one `ground` names: two beams
    drawn side by side with nothing between them are a frame all the same):
    {body: (the frame of its assembly, how many parts the assembly has)}. Each assembly has a frame of its
    own (mech.ground_of: body -> that frame)."""
    got = getattr(mech, "_small_pieces", None)
    if got is None:
        of, ks = {}, {}
        for k in mech.parts:
            b = mech.body_of(k)
            if b is not None and mech.ground_of.get(b, -1) not in (-1, mech.ground):
                of.setdefault(mech.ground_of[b], {}).setdefault(b, 0)
                of[mech.ground_of[b]][b] += 1
                ks.setdefault(mech.ground_of[b], []).append(k)
        # (a piece on the end of a flexible axle is held there, and is a stop like any other: the joiner between
        # the two flexible axles under 42056's front lid is what the lid comes to rest on)
        mech.on_flex = {g0: on for g0, bs in of.items() if sum(bs.values()) <= LOOSE_SMALL
                        for on in [_on_a_flexible_axle(mech, ks[g0], owners)] if on}
        got = {b: (g0, sum(bs.values())) for g0, bs in of.items()
               if sum(bs.values()) <= LOOSE_SMALL and g0 not in mech.on_flex for b in bs}
        mech._small_pieces = got
    return got


_STIFF_FLEX = None
STIFF_END = 22.0        # LDU: the stiff end of a flexible axle (a stud long), with a little to spare


def _on_a_flexible_axle(mech, ks, owners=None) -> list:
    """Which of these parts sit on a flexible axle (or a ribbed or a rigid hose - what is stiff enough to hold
    a part): its run comes out of one of the part's holes, on the hole's line - a segment in the hole, or within
    the length of the axle's stiff end before its mouth (LDCad draws that end, a stud long, as one deformed
    shape: the first segment of the run stands where the end stops). No connector says so: a flexible element
    is drawn as a run of segments, and joins nothing."""
    global _STIFF_FLEX
    if _STIFF_FLEX is None:
        import re
        _STIFF_FLEX = re.compile(r"flex[ _-]*axle|faxle|axle[ _-]*flex|rib[ _-]*hose|hose[ _-]*rib|rigid[ _-]*hose|"
                                 r"hose[ _-]*rigid", re.I)
    insts = mech.instances
    P = getattr(mech, "_stiff_flex_pts", None)
    if P is None:
        pts = [i.m[:3, 3] for i in insts if i.role == "flex" and
               _STIFF_FLEX.search(" ".join([str(i.part)] + [str(n) for n, _ in (i.path or ())]))]
        P = mech._stiff_flex_pts = np.array(pts, float).reshape(-1, 3)
        # ... and where flex() laid it, the two parts it was laid between are written with it (the drawn run
        # ends near the hole, not always on its line): their ids, as the model that holds the axle has them
        named = mech._flex_named = set()
        try:
            import re
            done_ = set()
            for j, i in enumerate(insts):
                if i.role != "flex" or not i.path or owners is None:
                    continue
                own = str(owners[j]).split(".")             # (... the axle's id, its segment's id)
                if len(own) < 2 or tuple(own[:-1]) in done_:
                    continue
                done_.add(tuple(own[:-1]))
                f = mech.scope.file(i.path[-1][0])
                for _, body in getattr(f, "snaps", None) or ():
                    m_ = re.search(r"GENERATED \[generator=brickcad flex\].*\[ends=([^\]]+)\]", body)
                    if m_:
                        named |= {".".join(own[:-2] + [spec.split(":")[0]]) for spec in m_.group(1).split()}
        except Exception:
            pass
    out = []
    if owners is not None and getattr(mech, "_flex_named", None):
        out = [k for k in ks if str(owners[k]) in mech._flex_named]
    if not len(P):
        return out
    for k in ks:
        if k in out:
            continue
        R, t = insts[k].m[:3, :3], insts[k].m[:3, 3]
        if float(np.linalg.norm(P - t, axis=1).min()) > 400.0:
            continue
        try:
            conns = mech.an.cdb.of(insts[k].part, mech.scope) or []
        except Exception:
            conns = []
        for c in conns:
            if c.kind != "cyl" or c.male:
                continue
            o, a = R @ np.asarray(c.origin, float) + t, R @ np.asarray(c.axis, float)
            a = a / max(float(np.linalg.norm(a)), 1e-9)
            w = P - o
            sx = w @ a
            lat = np.linalg.norm(w - np.outer(sx, a), axis=1)
            # (in the bore itself: within its radius; before its mouth: on its line)
            if bool((((sx >= c.s0 - 1.0) & (sx <= c.s0 + c.total + 1.0) & (lat <= 6.0)) |
                     ((sx >= c.s0 - STIFF_END) & (sx <= c.s0 + c.total + STIFF_END) & (lat <= 4.0))).any()):
                out.append(k)
                break
    return out


def _held_by_faces(mech, insts, owners, hits, deg=5.0, most=60) -> list:
    """Bodies that hang on one line of another body - a pin, an axle through round holes - and cannot swing on
    it: turned `deg` degrees either way about that line, with everything else as it stands, they run into parts
    they are not joined to. Faces hold them where the joint alone would let them flap. Each row: the body, its
    parts, what it hangs on, what is in the way each way, the body it is held against and the lock that says
    so to the mechanism: ("spin", body, the other, two points of the line) - it turns about its line only as
    the other does. Held against: what is in the way both ways (what it hangs on first, then the frame), else
    the frame, else what it hangs on.
    Not what carries a gear or a screw (made to turn), nor a body larger than `most` parts. What a ball joint
    ties to the body goes with it and is not in its way."""
    from .kinematics import _AXIAL, _rot
    solid = hits.solid
    by_body = collections.defaultdict(list)
    for r in mech.rels:
        by_body[r.a].append(r)
        by_body[r.b].append(r)
    turning = {b for _, a_, b_ in mech.mesh_bodies for b in (a_, b_)} | {x for sc in mech.screws for x in (sc.a, sc.b)}
    # a driving ring on its joiner gives way to the catch in its groove: it holds nothing by its faces (8063's
    # changeover catch, its blade in the groove with a few tenths of play, "could not swing" on its axle)
    rings_ = {mech.body_of(st_["ring"]) for st_ in getattr(mech, "selectors", None) or []
              if st_.get("carrier") is not None}
    size = {}
    big = lambda b: size.setdefault(b, len(mech.all_parts(b)))
    # a small piece joined to nothing is in nobody's way: built it goes with what it sits on, or it is pushed
    # aside (42110's bonnet "could not swing" for its own top - 21 parts the file joins to nothing)
    small = _small_pieces(mech, owners)
    out = []
    for X, rs in by_body.items():
        if X in mech.grounds or X in turning or X not in mech.body_parts:
            continue
        ax = [r for r in rs if r.kind in _AXIAL or r.kind == "cv"]
        if not ax or any(r.kind not in ("rev", "cyl") for r in ax):
            continue
        home = mech.ground_of.get(X, -1)
        r0 = ax[0]
        O = r0.b if r0.a == X else r0.a
        if any({r.a, r.b} != {X, O} or abs(abs(float(r.u @ r0.u)) - 1.0) > 1e-3
               or float(np.linalg.norm(np.cross(r.p - r0.p, r0.u))) > 0.5 for r in ax):
            continue                                     # (held on two lines, or to two bodies: no swing of its own)
        parts = [k for k in mech.all_parts(X) if solid[k]]
        if not parts or len(parts) > most or any(insts[k].role == "chain" for k in parts):
            continue
        goes_along = {(r.b if r.a == X else r.a) for r in rs if not any(r is x_ for x_ in ax)} | {X}   # (on a ball: it follows)
        ways = []
        for sg in (1.0, -1.0):
            R = _rot(np.asarray(r0.u, float), math.radians(sg * deg))
            Mx = np.eye(4)
            Mx[:3, :3], Mx[:3, 3] = R, r0.p - R @ r0.p
            hit = [h_ for h_ in hits(parts, Mx, goes_along) if h_[2] not in rings_
                   and not (h_[2] in small and small[h_[2]][0] != home)]
            if not hit:
                break
            ways.append(hit)
        if len(ways) < 2:
            continue
        B = [{by for _, _, by in w} for w in ways]
        both = B[0] & B[1]
        pool = both or (B[0] | B[1])
        if O in pool:
            Z = O
        else:
            Z = next((b for b in sorted(pool) if b in mech.grounds), None)
            if Z is None:
                Z = max(sorted(pool), key=big)
        mine_side = r0.pa if mech.body_of(r0.pa) == X else r0.pb
        against = next((owners[y] for w in ways for _, y, by in w if by == Z), None)
        out.append(dict(body=X, on=O, parts=parts, against_body=Z,
                        hangs_on=owners[r0.pb if mine_side == r0.pa else r0.pa],
                        against="what it hangs on" if Z == O else "the frame" if Z in mech.grounds else against,
                        both_ways=bool(both),
                        in_the_way=[sorted({owners[y] for _, y, _ in w}) for w in ways],
                        lock=("spin", X, Z, np.asarray(r0.p, float), np.asarray(r0.p, float) + 20.0 * np.asarray(r0.u, float))))
    return out


def _belt_meshes(s, scope, insts, owners, model) -> tuple:
    """The rubber belts noted in the model (add_belt) as couplings: two pulleys on parallel axles whose rims
    run at one speed - where the belt lies on each is read off its shape (the bottom of its groove), or given.
    Returns (meshes, {belt: why it cannot run})."""
    from .gears import Mesh
    from . import strings as _strings
    mdl = s.model(model)
    s._poses(mdl)
    out, errs = [], {}
    for name, bt in getattr(mdl, "belts", {}).items():
        wheels = []
        for pid, r_given in ((bt["a"], bt.get("ra")), (bt["b"], bt.get("rb"))):
            k = _index(owners, pid)
            f = scope.flat(insts[k].part) if k is not None else None
            if k is None or f is None or not len(f.tris):
                errs[name] = f"{pid} is not in the model"
                break
            lo, hi = f.bbox()
            mid = insts[k].m[:3, :3] @ ((np.asarray(lo, float) + np.asarray(hi, float)) / 2) + insts[k].m[:3, 3]
            cs = [c for c in s.connectors(pid, model) if not isinstance(c["i"], str)
                  and c["what"] in ("axle hole", "pin hole", "axle", "pin + axle")]
            if not cs:
                errs[name] = f"{pid} has no hole or shaft to turn on"
                break

            def off(c_):
                u_ = np.asarray(c_["axis"], float)
                u_ = u_ / float(np.linalg.norm(u_))
                d_ = mid - np.asarray(c_["at"], float)
                return float(np.linalg.norm(d_ - u_ * float(d_ @ u_)))
            c = min(cs, key=off)
            u = np.asarray(c["axis"], float)
            u = u / float(np.linalg.norm(u))
            at = np.asarray(c["at"], float)
            wheels.append((k, at + u * float((mid - at) @ u), u,
                           float(r_given) if r_given else _strings.hub_radius(s, insts[k].part, scope)))
        if len(wheels) < 2:
            continue
        (ka, oa, ua, ra), (kb, ob, ub, rb) = wheels
        if abs(float(ua @ ub)) < 0.985:
            errs[name] = "the two axles are not parallel: a belt cannot run between them"
            continue
        d = ob - oa
        if float(np.linalg.norm(d - ua * float(d @ ua))) < ra + rb + 1.0 and not bt.get("crossed"):
            errs[name] = "the two pulleys touch or overlap: no room for a belt between them"
            continue
        out.append(Mesh(ka, kb, "belt", "belt", 0, 0, oa, ua, ob, ub, ra=ra, rb=rb, across=bool(bt.get("crossed")), label=name))
    return out, errs


def belts(s, model=None) -> list:
    """The model's rubber belts as they stand: for add_belt() and mechanism()."""
    mdl = s.model(model)
    s._poses(mdl)
    if not getattr(mdl, "belts", {}):
        return []
    mech, insts, owners, rep, mname = build(s, model)
    rows = []
    for name in mdl.belts:
        if name in getattr(mech, "belt_errs", {}):
            rows.append(dict(name=name, error=mech.belt_errs[name]))
            continue
        m = next((x for x in mech.meshes if x.label == name), None)
        if m is None:
            rows.append(dict(name=name, error="it could not be put on"))
            continue
        d = np.asarray(m.ob, float) - np.asarray(m.oa, float)
        ua = np.asarray(m.ua, float)
        out_of_line = abs(float(d @ ua))
        D = float(np.linalg.norm(d - ua * float(d @ ua)))
        length = (2 * math.sqrt(max(D * D - (m.ra + m.rb) ** 2, 0.0)) + (m.ra + m.rb) * (math.pi + 2 * math.asin(min(1.0, (m.ra + m.rb) / max(D, 1e-9))))
                  if m.across else
                  2 * math.sqrt(max(D * D - (m.ra - m.rb) ** 2, 0.0)) + math.pi * (m.ra + m.rb) + 2 * abs(m.ra - m.rb) * math.asin(min(1.0, abs(m.ra - m.rb) / max(D, 1e-9))))
        row = dict(name=name, round=[owners[m.a], owners[m.b]], lies_at_radius_ldu=[round(m.ra, 1), round(m.rb, 1)],
                   turns=f"{owners[m.b]} makes {m.ra / m.rb:.3g} turns for one of {owners[m.a]}, " +
                         ("the other way round (the belt is crossed)" if m.across else "the same way round"),
                   axles_apart_ldu=round(D, 1), belt_length_ldu=round(length, 1), belt_length_cm=round(length * 0.04, 1),
                   # (a rubber band grips stretched by a tenth or so: what it measures round when it lies slack)
                   band_relaxed_cm=[round(length * 0.04 * 0.82, 1), round(length * 0.04 * 0.95, 1)],
                   band="a band that measures between these round when slack (laid flat: half that long) is on "
                        "with a light stretch; a tighter one drags on the axles, a longer one slips",
                   note="a rubber belt slips when the load is more than its grip: it gives the ratio, not the force "
                        "(a gear pair for anything that has to hold)")
        if out_of_line > 4.0:
            row["out_of_line_ldu"] = round(out_of_line, 1)
            row["out_of_line"] = "the two grooves are not in one plane: the belt runs at a slant and may come off"
        rows.append(row)
    return rows


def belt_rods(s, mech, insts, T=None, colour: int = 0, radius: float = 1.5) -> list:
    """The belts' two straight runs as things to draw at pose T."""
    from .strings import rod
    T = T or {}
    out = []
    for m in mech.meshes:
        if not m.label:
            continue
        Ta, Tb = T.get(mech.body_of(m.a)), T.get(mech.body_of(m.b))
        for other in (False, True):
            ca, cb, _ = m.belt(Ta, Tb, other=other)
            r_ = rod(ca, cb, colour, radius)
            if r_ is not None:
                out.append(r_)
    return out


def travel(s, part, about=None, slide=False, hold=None, ground=None, model=None, picture=None, lat=30.0, lon=45.0,
           turns=None, watch=None, axis=None, on_frames=None, budget=90.0) -> dict:
    """Both ends of a mechanism's travel from where it stands: how far the body `part` is on can be turned (or
    slid) each way, what ends it there, and how far every body it takes along has gone at each end.
    on_frames(way, **frames): handed each of the two drives' frames as drive()'s probe is (way: -1 or +1) -
    the whole motion from one end to the other, for whoever draws it (the studio). budget: the seconds each
    way may take; an end not reached in them is `not_found`, not an end."""
    kw = dict(about=about, slide=slide, hold=hold, ground=ground, model=model, axis=axis, budget=budget)
    probe = drive(s, part, 0.5 if slide else 1.0, collisions=False, **kw)
    if probe.get("locked") or "driver" not in probe or probe.get("error"):
        return probe
    turn = probe["driver"]["mode"] == "turn"
    if turn:
        slow = min((abs(r["turns_per_turn"]) for r in probe.get("moves", [])
                    if r.get("does") == "turns" and r.get("turns_per_turn")), default=1.0)
        # far enough for the slowest gear to have been once round: past that, nothing new comes into its way
        n = float(turns) if turns else float(min(60, max(1, math.ceil(1.0 / max(slow, 1e-3)))))
        if not turns and probe.get("strings"):
            # a drum with a string on it: far enough to wind in all that hangs free (and as much out again)
            try:
                from . import strings as _strings
                for st_ in _strings.describe(s, model):
                    per = st_.get("per_turn_of_the_drum_ldu")
                    if not per:
                        continue
                    ratio = next((abs(r["turns_per_turn"]) for r in probe.get("moves", [])
                                  if st_["wound_on"] in r.get("parts", []) and r.get("turns_per_turn")), 1.0)
                    need = 1.2 * st_["hangs_free_ldu"] * st_.get("falls", 1) / per / max(ratio, 1e-3) + 1
                    n = float(min(600, max(n, math.ceil(need))))
            except Exception:
                pass
        n_far = n
        if not turns:
            # ... and, when nothing stops it in those turns, far enough for what it slides to run its length: a
            # rack on its pinion goes 94 LDU for a turn, a boom run out by a worm 8 (one turn each way said
            # nothing of where either ends). The longer way is gone only then: a long sweep is looked at more
            # coarsely where parts are pushed aside on the way, and a steering that ends 8 degrees from where
            # it stands came out as ending at once when all six turns were swept from the start.
            per_ = max((abs(r["ldu_per_turn"]) for r in probe.get("moves", [])
                        if r.get("does") == "slides" and r.get("ldu_per_turn")), default=0.0)
            if per_ > 1e-6:
                n_far = float(min(60, max(n, math.ceil(320.0 / per_))))
        cap, cap_far = 360.0 * n, 360.0 * n_far
        free = f"no stop in {n:g} turn{'s' if n != 1 else ''}: it goes on round"
        free_far = f"no stop in {n_far:g} turn{'s' if n_far != 1 else ''}: it goes on round"
    else:
        cap = cap_far = 400.0
        free = free_far = "no stop within 400 LDU"
    ends, runs = [], []
    for sg in (-1.0, 1.0):
        got = {}
        d = drive(s, part, sg * cap, watch=watch, probe=(lambda **k_: got.update(k_)) if on_frames else None, **kw)
        far, short_of = False, None
        if cap_far > cap + 1e-9 and d.get("reached") and not d.get("stopped"):
            got2 = {}
            d2 = drive(s, part, sg * cap_far, watch=watch, probe=(lambda **k_: got2.update(k_)) if on_frames else None,
                       **kw)
            st2 = d2.get("stopped") or {}
            if st2.get("time_ran_out"):
                # (the long way was not followed to its end in the time: what the short one found stands)
                pass
            elif st2.get("at") is not None and abs(st2["at"]) < cap - 1e-6:
                # (the long way, looked at more coarsely, ends short of where the short one went clear: it
                # ends where the short one got to, by what the long one met)
                short_of = dict(st2, at=round(sg * cap, 1))
            elif not d2.get("error") and "driver" in d2:
                d, got, far = d2, got2, True
        if on_frames and got:
            on_frames(sg, **got)
        runs.append(d)
        e = dict(way="+" if sg > 0 else "-")
        if short_of is not None:
            e.update(at=short_of["at"], **{k: v for k, v in short_of.items() if k != "at"})
        elif (d.get("stopped") or {}).get("time_ran_out"):
            # where the time ran out is no end of the travel: the end this way was not found
            e.update(at=None, followed_to=d["stopped"].get("at"),
                     not_found=f"the time for one call ran out at {d['stopped'].get('at')}: nothing had stopped it "
                               f"up to there, and where it ends this way is not known. drive(by=...) with a larger "
                               f"budget= follows it further")
        elif d.get("stopped"):
            e.update(at=d["stopped"].get("at"), **{k: v for k, v in d["stopped"].items() if k != "at"})
        elif d.get("reached"):
            e.update(at=None, free=free_far if far else free)
            # a load let down on its string until it stands: the drum turns on, but that is where the work ends
            down_ = [r_ for r_ in d.get("strings", []) if r_.get("slack_from") is not None]
            if down_:
                e["load_down_at"] = down_[0]["slack_from"]
                e["free"] = (f"the load on the string {down_[0]['name']} stands on what is under it from "
                             f"{down_[0]['slack_from']} on: turning further only pays out slack string (no stop: "
                             f"{free})")
        else:
            e.update(at=d.get("done"), **{k: d[k] for k in ("came_apart", "limit", "locked", "warning") if k in d})
        if d.get("through_loose_parts"):
            # (small loose pieces this way went through: each may be a stop in the real model)
            e["through_loose_parts"] = [dict(part=r_["part"], what=r_["what"], met_by=r_["met_by"], from_about=r_["from_about"])
                                        for r_ in d["through_loose_parts"]["parts"][:4]]
        ends.append(e)
    lo, hi = ends[0]["at"], ends[1]["at"]
    unit = probe.get("unit")
    out = dict(driver=probe["driver"], unit=unit, range=[lo, hi],
               sweep=None if lo is None or hi is None else round(hi - lo, 2), ends=ends)
    if any(e_.get("load_down_at") is not None for e_ in ends):
        wl_ = [e_["at"] if e_["at"] is not None else e_.get("load_down_at") for e_ in ends]
        out["works_between"] = dict(range=wl_, sweep=None if None in wl_ else round(wl_[1] - wl_[0], 2),
                                    what="from the load standing on what is under it to the other end of the travel")
    lost_ = [e_["way"] for e_ in ends if e_.get("not_found")]
    if lost_:
        out["range_means"] = ("null on the " + " and the ".join(lost_) + " side: the end was not found in the time "
                              "(ends[].not_found), not that there is none")
    elif lo is None and hi is None:
        out["range_means"] = "it turns freely all the way round, both ways" if turn else "nothing stops it either way"
    bodies = {}
    for i, d in enumerate(runs):
        for r in d.get("moves", []):
            b = bodies.setdefault(tuple(r["parts"][:3]), dict(parts=r["parts"][:12], n=r["n"], what=r["what"][:70],
                                                              does=r["does"], at_the_ends=[None, None]))
            v = r.get("turned", r.get("slid", r.get("moved")))
            if r.get("does") == "moves" and r.get("centre_moved") is not None and not r.get("turned"):
                v = r["centre_moved"]                       # (a rack between two arms: carried sideways, not turned)
                b["at_the_ends_means"] = "how far its middle has gone (LDU)"
            b["at_the_ends"][i] = v
            for k in ("ratio", "about", "along", "through"):
                if k in r:
                    b[k] = r[k]
            if r.get("between"):
                # a body that comes back (a wing, a piston): how far it went on the way, not where it ended
                o = b.get("goes_between")
                b["goes_between"] = [min(r["between"][0], o[0]), max(r["between"][1], o[1])] if o else list(r["between"])
            if r.get("centre_moved") is not None:
                b["centre_moves_up_to"] = max(b.get("centre_moves_up_to", 0.0), r["centre_moved"])
            if r.get("slides_in"):
                # its travel in its guide, over both ways of the driver
                o = b.get("slides_in")
                si = dict(r["slides_in"])
                si.pop("ends_at", None)
                if o:
                    si["between"] = [min(o["between"][0], si["between"][0]), max(o["between"][1], si["between"][1])]
                    si["travel"] = round(si["between"][1] - si["between"][0], 1)
                b["slides_in"] = si
    out["bodies"] = list(bodies.values())[:16]
    hangs = {}
    for i, d in enumerate(runs):
        for r in d.get("hangs", []):
            b = hangs.setdefault(tuple(r["parts"][:3]), dict(parts=r["parts"], n=r["n"], what=r["what"], hangs_on=r["hangs_on"],
                                                             axis=r["axis"], swings=list(r["swings"]), at_the_ends=[None, None],
                                                             off_plumb_at_the_ends=[None, None]))
            b["swings"] = [min(b["swings"][0], r["swings"][0]), max(b["swings"][1], r["swings"][1])]
            b["at_the_ends"][i] = r["ends_at"]
            b["off_plumb_at_the_ends"][i] = r["off_plumb_deg"]
            if r.get("rests_against"):
                b.setdefault("rests_against_at_the_ends", [None, None])[i] = r["rests_against"]
            if r.get("at_the_start"):
                b["at_the_start"] = r["at_the_start"]
    if hangs:
        out["hangs"] = list(hangs.values())[:8]
    # does it stand over the whole travel? the least tip margin of the two ways, or where it falls
    tips = [d["tips_over"] for d in runs if d.get("tips_over")]
    st_ = [d["stands"] for d in runs if d.get("stands")]
    if tips:
        out["tips_over"] = tips[0]
    elif st_:
        low = min(st_, key=lambda x: x["least_tip_margin_ldu"])
        out["stands"] = dict(all_the_way=True, least_tip_margin_ldu=low["least_tip_margin_ldu"], least_at=low["least_at"],
                             tip_margin_at_the_ends_ldu=[x["tip_margin_at_the_end_ldu"] for x in st_])
    for k in ("gravity", "transmission"):
        got = [d[k] for d in runs if d.get(k)]
        if got:
            out[k] = got[-1] if k == "gravity" else got
    re_ = {}
    for d in runs:
        for x in d.get("rack_ends", []):
            k_ = (x["rack"], x["pinion"])
            if k_ not in re_ or x["teeth_left_ldu"] < re_[k_]["teeth_left_ldu"]:
                re_[k_] = x
    if re_:
        out["rack_ends"] = sorted(re_.values(), key=lambda x: x["teeth_left_ldu"])[:4]     # (a rack run to its last tooth)
    st2_ = next((d["steering"] for d in runs[::-1] if d.get("steering")), None)
    if st2_:
        out["steering"] = st2_
    strs_ = {}
    for i, d in enumerate(runs):
        for r in d.get("strings", []):
            b = strs_.setdefault(r.get("name"), dict(name=r.get("name"), wound_on=r.get("wound_on"), at_the_ends=[None, None]))
            b["at_the_ends"][i] = {k: v for k, v in r.items() if k not in ("name", "wound_on", "per_turn_of_the_drum_ldu")}
    if strs_:
        out["strings"] = list(strs_.values())
    tb_ = [d["table"] for d in runs if d.get("table")]
    if tb_:
        # the worse of the two ways: furthest below the table, else nearest above it
        out["table"] = max(tb_, key=lambda t: (t.get("goes_below_by_ldu", 0.0), -t.get("clears_by_ldu", 1e9)))
    if watch:
        rows = []
        for wa, wb in zip(runs[0].get("watched", []), runs[1].get("watched", [])):
            if "error" in wa or "error" in wb:
                rows.append(wa if "error" in wa else wb)
                continue
            if "part" in wa or "point" in wa:
                # one part (or connector) followed by itself: where it is at either end and how high it comes -
                # (read as a pair's gap, travel(watch=[a nozzle]) answered "'least'" and no range at all)
                key_ = "part" if "part" in wa else "point"
                sa, sb = wa["studs_above_the_ground"], wb["studs_above_the_ground"]
                row = {key_: wa[key_], "measured": wa["measured"], "at_low_end": wa["at_end"], "now": wa["at_start"],
                       "at_high_end": wb["at_end"],
                       "studs_above_the_ground": dict(low_end=sa["end"], now=sa["start"], high_end=sb["end"],
                                                      most=max((sa["most"], sb["most"]), key=lambda v: v["studs"]),
                                                      least=min((sa["least"], sb["least"]), key=lambda v: v["studs"]))}
                if "box_at_start" in wa:
                    row.update(box_at_low_end=wa["box_at_end"], box_now=wa["box_at_start"], box_at_high_end=wb["box_at_end"])
                rows.append(row)
                continue
            least = min((wa["least"], wb["least"]), key=lambda v: v["ldu"])
            most_ = max((wa["most"], wb["most"]), key=lambda v: v["ldu"])
            if "distance_at_start" in wa:
                rows.append(dict(a=wa["a"], b=wa["b"], measured=wa["measured"], distance_at_low_end=wa["distance_at_end"],
                                 distance_now=wa["distance_at_start"], distance_at_high_end=wb["distance_at_end"],
                                 least=least, most=most_))
                continue
            rows.append(dict(a=wa["a"], b=wa["b"], gap_at_low_end=wa["gap_at_end"], gap_now=wa["gap_at_start"],
                             gap_at_high_end=wb["gap_at_end"], least=least, most=most_))
        out["watched"] = rows
    if picture:
        # one sheet from one end to the other (or one turn, when nothing stops it)
        try:
            # from one end to the other; with one end only (a winch that goes on round the other way), from
            # that end to how the model stands - or to where its load comes to stand. (From the stop "one turn
            # on" drew four pictures of the last turn of twenty-eight, the deck up in every one.)
            lo2 = lo if lo is not None else ends[0].get("load_down_at")
            hi2 = hi if hi is not None else ends[1].get("load_down_at")
            if lo2 is None and hi2 is None:
                a0, span = 0.0, (360.0 if turn else 100.0)
            elif lo2 is None:
                a0, span = 0.0, float(hi2)
            elif hi2 is None:
                a0, span = float(lo2), -float(lo2)
            else:
                a0, span = float(lo2), float(hi2) - float(lo2)
            if abs(span) < 1e-6:
                a0, span = 0.0, (360.0 if turn else 100.0)
            posed = False
            if abs(a0) > 1e-6:
                r0 = drive(s, part, a0, apply=True, stop_at_contact=False, collisions=False, **kw)
                posed = bool(r0.get("applied") or r0.get("rev"))
            try:
                if abs(span) > 1e-6:
                    r1 = drive(s, part, span, picture=picture, lat=lat, lon=lon, stop_at_contact=False, collisions=False,
                               label0=a0, **kw)
                    if r1.get("picture"):
                        out["picture"] = r1["picture"]
                        out["picture_shows"] = (f"four poses from {round(a0, 1)} to {round(a0 + span, 1)}: " + (
                            "one end of the travel to the other" if lo2 is not None and hi2 is not None else
                            "from the end it has to how the model stands" if (lo2 is None) != (hi2 is None) else
                            "one turn (nothing stops it)"))
            finally:
                if posed:
                    s.undo()
        except Exception as e:                    # the numbers stand without the picture
            out["picture_error"] = str(e)[:200]
    return out


PHASE_OK = 0.2          # of a tooth pitch: closer to the middle of the gap than this counts as meshed


def _phase(m, insts, mech, poses=None):
    """Tooth phase of one spur mesh (gears.mesh_phase), at other poses of its two parts if given."""
    from .gears import mesh_phase
    if m.how not in ("parallel", "worm", "crossed", "rack"):
        return None
    try:
        if poses is None:
            return mesh_phase(m, insts, mech.scope, mech.gears)
        two = {}
        for k in (m.a, m.b):
            c = copy.copy(insts[k])
            c.m = poses.get(k, insts[k].m)
            two[k] = c
        return mesh_phase(m, two, mech.scope, mech.gears)
    except Exception:
        return None


def mesh_teeth(s, model=None, dry_run=False, keep=()) -> dict:
    """Turn shafts by part of a tooth so that every pair of spur gears has its teeth between each other, as a
    built model must. One gear of each pair that is tooth on tooth is turned about its own axle, with the
    whole rigid body it is on (its axle and whatever else is fixed to that); a body is turned only when
    nothing but bearings on that axle and gear meshes hold it. Starts from the bodies that cannot be turned
    this way (a crank with its rod on, the frame) and works outward, so each shaft is turned once."""
    mech, insts, owners, rep, mname = build(s, model)
    edges = []
    for m in mech.meshes:
        a, b = mech.body_of(m.a), mech.body_of(m.b)
        if a is None or b is None or a == b or _phase(m, insts, mech) is None:
            continue
        edges.append((m, a, b))
    if not edges:
        return dict(pairs=0, note="no gears in mesh here whose teeth can be told (spur gears, bevels, worms and "
                                  "racks are looked at)")
    body_set = {b: set(mech.all_parts(b)) for _, a_, b_ in edges for b in (a_, b_)}

    def turnable(b, c, u):
        if b in mech.grounds:
            return "it is the frame"
        for r in mech.rels:
            if b not in (r.a, r.b):
                continue
            if r.kind not in ("rev", "cyl") or r.u is None or abs(abs(float(r.u @ u)) - 1.0) > 1e-3 or \
                    float(np.linalg.norm((r.p - c) - u * ((r.p - c) @ u))) > 0.6:
                other = r.b if r.a == b else r.a
                ko = sorted(mech.all_parts(other))[:1] if other in mech.body_parts else []
                return "a joint off its axle holds it" + (f" (to {owners[ko[0]]})" if ko else "")
        return None

    adj = collections.defaultdict(list)
    for m, a, b in edges:
        adj[a].append((m, b))
        adj[b].append((m, a))
    poses, turn_of = {}, {}                   # instance -> pose now; body -> accumulated transform
    rows, stuck, done_pairs = [], [], set()

    def centre(k):
        g = mech.gears.of(insts[k], mech.scope)
        mm = poses.get(k, insts[k].m)
        return mm[:3, :3] @ g.center + mm[:3, 3]

    def spin(b, gear_k, deg, u, why):
        c = centre(gear_k)
        th = math.radians(deg)
        K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
        R = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = c - R @ c
        for k in body_set[b]:
            poses[k] = T @ poses.get(k, insts[k].m)
        turn_of[b] = T @ turn_of.get(b, np.eye(4))
        ids = sorted({owners[k] for k in body_set[b]}, key=lambda x: (len(x), x))
        row = dict(turned=ids[:10], n=len(ids), by_deg=round(deg, 2), about=_r(u, 3), through=_r(c, 1), so_that=why)
        # (the input of an actuator that is one part in the file goes by the actuator's id: "turned p39 by
        # 14.8 degrees" read as the whole actuator swung off its hinge)
        inputs_ = sorted({owners[sc.pa] for sc in getattr(mech, "screws", []) or [] if sc.pa in body_set[b]
                          and sc.pc not in body_set[b]})
        if inputs_:
            row["of_an_actuator"] = (f"of {', '.join(inputs_)} only the input inside turns (its screw, with the "
                                     f"axle in it): the actuator stays as it hangs")
        if any(mech.gears.of(insts[k], mech.scope) is None and not mech.is_pin(k) and not _shaft(s, insts[k], mech.scope)
               for k in body_set[b]):
            row["carries"] = (f"what is fixed on this shaft besides gears now stands {abs(round(deg, 1))} degrees from where "
                              f"it was drawn: if it mirrors something on another shaft (two jaws, two wings), the two are "
                              f"that far out of step when built")
        rows.append(row)

    free_of = {}
    for x_ in keep or ():
        kx_ = _index(owners, x_)
        if kx_ is None:
            raise KeyError(f"no part {x_!r} to keep as it is")
        free_of[mech.body_of(kx_)] = "you asked for it to stay as it is"
    for m, a, b in edges:
        for bd, k in ((a, m.a), (b, m.b)):
            if mech.gears.of(insts[k], mech.scope).kind == "rack":
                free_of[bd] = "it is a rack: it is seated by turning its gear"
                continue
            if bd not in free_of:
                mm = insts[k].m
                g = mech.gears.of(insts[k], mech.scope)
                u = mm[:3, :3] @ g.axis
                free_of[bd] = turnable(bd, centre(k), u / max(np.linalg.norm(u), 1e-9))
    order = sorted(adj, key=lambda b: (free_of[b] is None, -len(body_set[b])))
    seen, relied = set(), set()
    for root in order:
        if root in seen:
            continue
        seen.add(root)
        queue = [root]
        while queue:
            x = queue.pop(0)
            for m, y in adj[x]:
                if id(m) in done_pairs:
                    continue
                done_pairs.add(id(m))
                ph = _phase(m, insts, mech, poses)
                if ph is None:
                    continue
                pair = f"{owners[m.a]} and {owners[m.b]} mesh"
                fresh = y not in seen
                if fresh:
                    seen.add(y)
                    queue.append(y)
                if abs(ph["off"]) > PHASE_OK:
                    ky, kx = (m.a, m.b) if mech.body_of(m.a) == y else (m.b, m.a)
                    ty = (ph["turn_a"], ph["axis_a"]) if ky == m.a else (ph["turn_b"], ph["axis_b"])
                    tx = (ph["turn_a"], ph["axis_a"]) if kx == m.a else (ph["turn_b"], ph["axis_b"])
                    if y not in relied and free_of[y] is None:
                        spin(y, ky, ty[0], ty[1], pair)
                    elif x not in relied and free_of[x] is None:
                        spin(x, kx, tx[0], tx[1], pair)
                    else:
                        why = []
                        for bd, kk in ((x, kx), (y, ky)):
                            why.append(f"{owners[kk]}: " + (free_of[bd] or "its teeth are already set against another gear"))
                        stuck.append(dict(a=owners[m.a], b=owners[m.b], off_in_teeth=ph["off"], why="; ".join(why)))
                relied.add(x)
                relied.add(y)
    n_meshed = len(edges) - len(rows) - len(stuck)
    out = dict(pairs=len(edges), turned=rows, were_meshed=n_meshed)
    if not rows and not stuck:
        if dry_run:
            out["dry_run"] = "nothing was turned"
        return out
    pk = lambda c_: tuple(sorted((c_["a"], c_["b"])))
    before = {pk(c_) for c_ in s.check(mname, depth=False).get("collisions", [])}
    undo_n = 0
    if rows:
        res = pose(s, mech, insts, owners, mname, {b: (T[:3, :3], T[:3, 3]) for b, T in turn_of.items()})
        if not res.get("applied"):
            out["not_applied"] = res.get("why", "the pose could not be written into the model")
            return out
        undo_n += 1
        s._mech_cache = s._mech_cache_road = s._mech_cache_slide = s._parts_cache = None
        if res.get("drawn_as_made"):
            out["drawn_as_made"] = res["drawn_as_made"]
    # what one shaft alone cannot do: a gear whose shaft also carries a crank with its rod on is turned with the
    # linkage following - the pair taken out of mesh for the moment, the other gear and the bearing held still
    left = []
    for st_ in stuck:
        got = _seat_through(s, model, st_["a"], st_["b"], keep or ())
        if got.get("row"):
            rows.append(got["row"])
            undo_n += 1
        elif got.get("seated"):
            pass
        else:
            st_["why"] += "; and with its linkage following: " + got.get("why", "no way found")
            left.append(st_)
    if left:
        out["still_tooth_on_tooth"] = left
        out["what_it_means"] = ("these pairs cannot be seated by turning a shaft, alone or with what hangs on it: built "
                                "for real, something has to give - mount one gear (or the arm on its axle) a quarter "
                                "turn round, use a gear with another tooth count, or accept that one side stands part "
                                "of a tooth off")
    if undo_n:
        # what hangs on a shaft that was turned (a gondola on a wheel) is drawn tilted now: it comes to rest
        try:
            hung = let_hang(s, model)
        except Exception:
            hung = {}
        if hung.get("applied"):
            undo_n += 1
            out["came_to_rest"] = [dict(parts=r_["parts"][:4], n=r_["n"], swung_deg=r_["swung_deg"]) for r_ in hung["hangs"][:8]]
        new = [c_ for c_ in s.check(mname, depth=False).get("collisions", []) if pk(c_) not in before]
        if new:
            out["new_collisions"] = dict(pairs=[[c_["a"], c_["b"]] for c_ in new[:8]],
                                         what="with the shafts where real gears put them, these parts meet: what is "
                                              "fixed on a turned shaft now stands part of a tooth round - undo() "
                                              "takes it back")
    if dry_run:
        for _ in range(undo_n):
            s.undo()
        s._mech_cache = s._mech_cache_road = s._mech_cache_slide = s._parts_cache = None
        out["dry_run"] = "nothing was turned"
    elif undo_n:
        out["rev"] = s.rev
        if undo_n > 1:
            out["undo_steps"] = undo_n
    return out


def _shaft(s, ins, scope) -> bool:
    """An axle, a pin or a bush: something that only carries what turns."""
    t = s.an.title_of(ins, scope).lower()
    return any(w in t for w in ("technic axle", "technic pin", "technic bush", " bush", "axle pin"))


def _seat_through(s, model, owner_a, owner_b, keep=()) -> dict:
    """Seat one pair of gears by turning one of them on its bearing with everything joined to its shaft
    following through the mechanism - the pair itself out of mesh meanwhile, the other gear and the bearing's
    other side held. Applied to the model when it leaves no other pair worse off. {row} | {seated} | {why}."""
    mech, insts, owners, rep, mname = build(s, model)
    ia, ib = _index(owners, owner_a), _index(owners, owner_b)
    m = next((m_ for m_ in mech.meshes if {m_.a, m_.b} == {ia, ib}), None)
    ph = _phase(m, insts, mech) if m is not None else None
    if ph is None:
        return dict(why="the pair is no longer in mesh")
    if abs(ph["off"]) <= PHASE_OK:
        return dict(seated=True)

    def bad(mech_, insts_, owners_):
        out_ = set()
        for m_ in mech_.meshes:
            p_ = _phase(m_, insts_, mech_)
            if p_ is not None and abs(p_["off"]) > PHASE_OK:
                out_.add(frozenset((owners_[m_.a], owners_[m_.b])))
        return out_
    bad0 = bad(mech, insts, owners)
    pair = frozenset((owner_a, owner_b))
    why = []
    for k, ko, deg, axis in ((m.b, m.a, ph["turn_b"], ph["axis_b"]), (m.a, m.b, ph["turn_a"], ph["axis_a"])):
        if deg is None:
            continue                              # a rack: only its gear is turned
        mech2, insts2, owners2, _, _ = build(s, model, skip_meshes={frozenset((m.a, m.b))})
        b, bo = mech2.body_of(k), mech2.body_of(ko)
        if b is None or b in mech2.grounds:
            why.append(f"{owners[k]} is on the frame")
            continue
        g = mech2.group_of(b)
        if g is None:
            why.append(f"{owners[k]}: nothing lets its shaft turn")
            continue
        gg = mech2.gears.of(insts2[k], mech2.scope)
        c = insts2[k].m[:3, :3] @ gg.center + insts2[k].m[:3, 3]
        axis = np.asarray(axis, float)
        kept = [mech2.body_of(_index(owners2, x)) for x in keep if _index(owners2, x) is not None]
        if b in kept:
            why.append(f"{owners[k]}: you asked for it to stay as it is")
            continue
        cands = [d for d in g.drivers() if b in (d["a"], d["b"]) and d["mode"] == "turn"
                 and abs(abs(float(d["u"] @ axis)) - 1.0) < 1e-3
                 and float(np.linalg.norm((d["p"] - c) - d["u"] * float((d["p"] - c) @ d["u"]))) < 0.6]
        how = f"{owners[k]} turned on its bearing, what is joined to its shaft following"
        T = None
        if cands:
            d0 = cands[0]
            other = d0["b"] if d0["a"] == b else d0["a"]
            drv = dict(d0, a=b, b=other)
            hold = [x for x in [bo, other] + kept if x is not None and x != b]
            amount = math.radians(deg) * (1.0 if float(d0["u"] @ axis) > 0 else -1.0)
            try:
                gf = g.focus(drv, hold)
                frames, stop = gf.sweep(drv, amount, math.radians(0.5), hold)
            except Exception as e:                # a linkage the solver cannot follow is no reason to fail the rest
                frames, stop = [], str(e)[:80]
            if not frames or abs(frames[-1][0] - amount) > math.radians(0.05):
                why.append(f"{owners[k]}: what is joined to its shaft cannot follow ({stop or 'held'})")
                continue
            T = frames[-1][1]
        else:
            # a gear that has no bearing of its own - fixed in an arm, a platform, a carrier that turns about
            # another axle: that body is turned on the joint it does have, a little at a time, until the teeth
            # stand between each other
            best = None
            far = math.radians(400.0 / max(6, min(int(getattr(m, "na", 8) or 8), int(getattr(m, "nb", 8) or 8))))
            for d0 in [d for d in g.drivers() if b in (d["a"], d["b"]) and d["mode"] == "turn"][:2]:
                other = d0["b"] if d0["a"] == b else d0["a"]
                drv = dict(d0, a=b, b=other)
                hold = [x for x in [bo] + kept if x is not None and x != b and x != other]
                for sg in (1.0, -1.0):
                    try:
                        gf = g.focus(drv, hold)
                        frames, _ = gf.sweep(drv, sg * far, math.radians(0.25), hold)
                    except Exception:
                        frames = []
                    for q_, T_, _ in frames[1:]:
                        poses_ = {kk: _mat(T_[mech2.body_of(kk)]) @ insts2[kk].m for kk in (m.a, m.b)
                                  if mech2.body_of(kk) in T_}
                        p2 = _phase(m, insts2, mech2, poses_)
                        if p2 is not None and abs(p2["off"]) <= 0.04:
                            if best is None or abs(q_) < abs(best[0]):
                                best = (q_, T_, d0)
                            break
                if best is not None:
                    break
            if best is None:
                why.append(f"{owners[k]} has no bearing on its own axle, and turning the body it is fixed in does "
                           f"not bring the teeth together")
                continue
            T, deg, axis = best[1], math.degrees(best[0]), best[2]["u"]
            c = best[2]["p"]
            how = (f"{owners[k]} has no bearing of its own: the body it is fixed in turned on its joint until the "
                   f"teeth stood between each other")
        res = pose(s, mech2, insts2, owners2, mname, T)
        if not res.get("applied"):
            why.append(f"{owners[k]}: " + res.get("why", "the pose could not be written into the model"))
            continue
        s._mech_cache = s._mech_cache_road = s._mech_cache_slide = s._parts_cache = None
        mech3, insts3, owners3, _, _ = build(s, model)
        bad1 = bad(mech3, insts3, owners3)
        if pair not in bad1 and bad1 <= bad0:
            moved = sorted({owners2[kk] for bb, tr in T.items() if not (np.allclose(tr[0], np.eye(3), atol=1e-9) and
                                                                         np.allclose(tr[1], 0.0, atol=1e-7))
                            for kk in mech2.all_parts(bb)}, key=lambda x: (len(x), x))
            return dict(row=dict(turned=moved[:12], n=len(moved), by_deg=round(float(deg), 2), about=_r(axis, 3),
                                 through=_r(c, 1), so_that=f"{owner_a} and {owner_b} mesh", how=how))
        s.undo()
        s._mech_cache = s._mech_cache_road = s._mech_cache_slide = s._parts_cache = None
        worse = sorted("-".join(sorted(p_)) for p_ in bad1 - bad0)
        why.append(f"{owners[k]}: turning it puts {', '.join(worse[:3]) or 'the pair itself'} out of mesh")
    return dict(why="; ".join(why) or "no way found")


_ASSEMBLY: dict = {}
# the halves of a turntable in one file that turn on each other here, as they do placed one by one (sorted)
_TURNTABLE_HALVES = (["3679.dat", "3680.dat"], ["3403.dat", "3404.dat"], ["60474.dat", "61485.dat"])
# the piece of a linear actuator that takes the axle: the lead screw's own end
ACTUATOR_INPUTS = ("47157.dat", "62273.dat", "92695.dat")
# the lead of the screw, LDU per turn - from builders' counts of the turns a full stroke takes (about 26.7 turns
# for the large actuator's 5 studs, about 20 for the small one's 3): 1.5 mm and 1.2 mm a turn. The thread is
# taken as right-handed (the part files do not draw it).
ACTUATOR_LEAD = {"92693c01": 3.0}
ACTUATOR_LEAD_DEFAULT = 3.75
# the files that draw an actuator both ways: what its pieces are and how far the piston goes
ACTUATOR_FILES = ("61927", "92693c01", "40918", "43097")


def _lead_of(name: str) -> float:
    stem = name.lower().removesuffix(".dat")
    for sfx in ("-f1", "-f2"):
        stem = stem.removesuffix(sfx)
    return ACTUATOR_LEAD.get(stem, ACTUATOR_LEAD_DEFAULT)


_ACT_KINDS: dict = {}


def _actuator_kinds(lib) -> dict:
    """From the files that draw a linear actuator contracted and extended: {(body file, piston file): (the way
    out in the body's frame, the piston's place in the body's frame when in, the stroke, the lead, the input's
    file, the input's place in the body's frame)}."""
    if _ACT_KINDS.get("lib") is lib:
        return _ACT_KINDS["kinds"]
    kinds = {}
    for stem in ACTUATOR_FILES:
        fa, fb = lib.file(f"{stem}-f1.dat"), lib.file(f"{stem}-f2.dat")
        if fa is None or fb is None:
            continue
        A = [(r.name.lower(), r.m) for r in fa.refs]
        B = [(r.name.lower(), r.m) for r in fb.refs]
        if [a[0] for a in A] != [b[0] for b in B]:
            continue
        mov = [i for i in range(len(A)) if float(np.linalg.norm(B[i][1][:3, 3] - A[i][1][:3, 3])) > 0.5]
        inp = [i for i in range(len(A)) if A[i][0] in ACTUATOR_INPUTS]
        body = [i for i in range(len(A)) if i not in mov and i not in inp]
        if len(mov) != 1 or len(inp) != 1 or len(body) != 1:
            continue
        Mb = np.linalg.inv(A[body[0]][1])
        p0 = (Mb @ A[mov[0]][1])[:3, 3]
        p1 = (np.linalg.inv(B[body[0]][1]) @ B[mov[0]][1])[:3, 3]
        stroke = float(np.linalg.norm(p1 - p0))
        kinds[(A[body[0]][0], A[mov[0]][0])] = ((p1 - p0) / stroke, p0, stroke, _lead_of(stem), A[inp[0]][0],
                                                (Mb @ A[inp[0]][1])[:3, 3])
    _ACT_KINDS.update(lib=lib, kinds=kinds)
    return kinds


_ACT_ROLES: dict = {}


def actuator_roles(s, name) -> dict | None:
    """A linear actuator that is one part in the file: which of the part's connectors belong to its input, its
    body and its piston - told by where each piece's own connectors lie in the part - with the screw's lead
    and the stroke. An axle in the input's hole drives it; the body's holes carry it and let it swing; the
    piston's end goes to what it pushes. None for any other part."""
    from .ldraw import base_name, norm_name
    key = (id(s.lib), norm_name(name))
    if key in _ACT_ROLES:
        return _ACT_ROLES[key]
    out = None
    try:
        f = s.lib.file(name)
        seen = 0
        while f is not None and getattr(f, "alias_of", None) and seen < 4:
            name, f, seen = f.alias_of, s.lib.file(f.alias_of), seen + 1
        stem = base_name(name).lower().removesuffix(".dat")
        root = stem.removesuffix("-f1").removesuffix("-f2")
        kinds = _actuator_kinds(s.lib)
        if f is not None and root in ACTUATOR_FILES and stem != root and kinds:
            refs = [(r.name.lower(), np.asarray(r.m, float)) for r in f.refs]
            names = [n for n, _ in refs]
            kind = next(((b, p, v) for (b, p), v in kinds.items() if b in names and p in names), None)
            if kind is not None:
                body, piston, (way, p0, stroke, lead, inp_name, inp_at) = kind
                role_of = {inp_name: "input", body: "body", piston: "piston"}
                scope = s.doc().scope
                pts = []                 # (role, where the piece's connector has its middle, male?, one of a named group?)
                for n, M in refs:
                    if n not in role_of:
                        continue
                    for c in s.an.cdb.of(n, scope):
                        mid = np.asarray(c.origin, float) + np.asarray(c.axis, float) * (float(getattr(c, "s0", 0.0)) + float(getattr(c, "total", 0.0)) / 2)
                        pts.append((role_of[n], M[:3, :3] @ mid + M[:3, 3], bool(getattr(c, "male", False)),
                                    bool(getattr(c, "group", ""))))
                roles = {"input": [], "body": [], "piston": [], "inside": []}
                for c in s.connectors(norm_name(name)):
                    if isinstance(c["i"], str):
                        continue
                    at = np.asarray(c["at"], float)
                    male = not any(w in c["what"] for w in ("hole", "socket", "seat"))
                    near = sorted(((float(np.linalg.norm(p_ - at)), r_, m_, g_) for r_, p_, m_, g_ in pts
                                   if float(np.linalg.norm(p_ - at)) <= 1.5), key=lambda x: (x[2] != male, x[0]))
                    if not near:
                        continue
                    mine = near[0][1]                     # the piece it is a connector of: the nearest of its own kind
                    # the actuator's own inside: the pegs and sockets its pieces are made for each other with, and
                    # where a pin of one piece sits in a hole of another
                    mated = any(r_ != mine and m_ != male and not g_ for _, r_, m_, g_ in near)
                    roles["inside" if "(" in c["what"] or mated else mine].append(f"c{c['i']}")
                piston_at = next((M for n, M in refs if n == piston), np.eye(4))[:3, 3]
                body_M = next((M for n, M in refs if n == body), np.eye(4))
                now = float((np.linalg.inv(body_M) @ np.append(piston_at, 1.0))[:3] @ way - p0 @ way)
                # (and the way its piston goes, in the part's own frame: a 40918-f1 has no slide connector between
                # body and piston to tell it - a mobile crane's actuator_plan(actuator="40918-f1") was refused)
                w_ = body_M[:3, :3] @ np.asarray(way, float)
                out = dict(roles, ldu_per_turn=lead, stroke_ldu=round(stroke, 1), out_now_ldu=round(max(0.0, now), 1),
                           way=[round(float(x), 6) + 0.0 for x in w_ / max(float(np.linalg.norm(w_)), 1e-9)])
    except Exception:
        out = None
    _ACT_ROLES[key] = out
    return out


def _actuators(s, scope, insts, rep, taken=()) -> list:
    """Linear actuators put in as their pieces - a body, a piston in it, the input in the body's end (as the
    official models have them, standing wherever the model needs them): the screw of each."""
    from .kinematics import Screw
    from .ldraw import base_name
    kinds = _actuator_kinds(s.lib)
    if not kinds:
        return []
    name = lambda k: base_name(insts[k].part).lower()
    bodies = {b for b, _ in kinds}
    inputs = [k for k, i in enumerate(insts) if i.role == "part" and name(k) in ACTUATOR_INPUTS and k not in taken]
    out, used = [], set()
    for kb, ib in enumerate(insts):
        if ib.role != "part" or kb in taken or name(kb) not in bodies:
            continue
        Mb = ib.m
        Mi = np.linalg.inv(Mb)
        for kp, ip in enumerate(insts):
            kind = kinds.get((name(kb), name(kp))) if ip.role == "part" and kp not in taken and kp not in used else None
            if kind is None:
                continue
            way, p0, stroke, lead, inp_name, inp_at = kind
            q = (Mi @ ip.m)[:3, 3] - p0                      # the piston against where it sits when in
            along = float(q @ way)
            # (A piston's own place is its head, a long way out from the body's. Drawn turned one degree about
            # the body's end - to meet the hole it is pinned in - it stands 4 LDU off the bore's line there:
            # the two actuators that tilt 42131's blade stand 1.7 off and were no actuators, their pistons
            # loose parts, the blade free to nod and its lift locked. Now 1.5 LDU, and what a turn of 0.02
            # about the body's end makes of it out there.)
            off = 1.5 + 0.02 * (float(np.linalg.norm(p0)) + max(along, 0.0))
            if float(np.linalg.norm(q - way * along)) > off or not -6.0 <= along <= stroke + 6.0:
                continue                                    # not in this body's bore
            # (the direction, to three degrees - numbers written to three places and a piston set by eye: 42114's
            # two stand 1.2 degrees off their bodies' lines, a hair over the one degree that was let pass, and
            # neither was an actuator)
            w2 = (Mi @ ip.m)[:3, :3] @ way
            n2 = float(np.linalg.norm(w2))
            if n2 < 1e-9 or float(w2 @ way) <= 0.0 or float(np.linalg.norm(np.cross(w2 / n2, way))) > 0.05:
                continue                                    # nor along it
            # its input: the piece that sits in the body's end, on the bore's line
            best = None
            for ki in inputs:
                if ki in used or name(ki) != inp_name:
                    continue
                e = (Mi @ insts[ki].m)[:3, 3] - inp_at
                if float(np.linalg.norm(e)) <= 1.5 and (best is None or float(np.linalg.norm(e)) < best[0]):
                    best = (float(np.linalg.norm(e)), ki)
            if best is None:
                continue
            ki = best[1]
            used.update((ki, kp))
            R = Mb[:3, :3]
            u = R @ way
            u = u / float(np.linalg.norm(u))
            out.append(Screw(ki, kp, R @ inp_at + Mb[:3, 3], u, lead, ki, kp, kb, None,
                             (min(max(along, 0.0), stroke), stroke)))
            break
    return out


def _assembly(lib, name):
    """What a part that LDraw gives as one assembly is made of, when its pieces move against each other:
    dict(children=[(sub-part, 4x4 in the part's frame)], fixed=[index groups that are one piece],
    sliders=[(moving, static, direction, point, lo, hi)]), or None for an ordinary part.
      a universal joint "(Complete)": its two ends and centre - their own clips make the two axes;
      a part with a contracted and an extended file (X-f1 / X-f2: linear actuators, damped shock absorbers):
        the sub-parts that sit elsewhere in the other file slide, as far as from one file to the other;
      a shock absorber "(Complete)": its piston (with the spring) slides in its cylinder."""
    if name in _ASSEMBLY:
        return _ASSEMBLY[name]
    import re
    out = None
    f = lib.file(name)
    title = (f.title if f else "").lower()

    def children(n, m=np.eye(4), depth=0):
        ff = lib.file(n)
        rows = []
        for r in (ff.refs if ff else []):
            cf = lib.file(r.name)
            if cf is None:
                continue
            M = m @ r.m
            org = (cf.org or "").lower()
            if org.startswith("shortcut") and depth < 2:
                rows += children(r.name, M, depth + 1)
            elif org.startswith(("part", "shortcut", "unofficial_part", "unofficial_shortcut")):
                rows.append((r.name, M))
            else:
                return []                    # built from primitives: not an assembly of parts
        return rows
    def colours(n, col=16, depth=0):
        # the colour each of children()'s rows is given in the file (16: the assembly's own), row for row
        ff = lib.file(n)
        rows = []
        for r in (ff.refs if ff else []):
            cf = lib.file(r.name)
            if cf is None:
                continue
            c = int(getattr(r, "color", 16))
            c = col if c == 16 else c
            org = (cf.org or "").lower()
            if org.startswith("shortcut") and depth < 2:
                rows += colours(r.name, c, depth + 1)
            elif org.startswith(("part", "shortcut", "unofficial_part", "unofficial_shortcut")):
                rows.append(c)
            else:
                return []
        return rows
    if f is not None and (f.org or "").lower().startswith(("shortcut", "part")):
        fm = re.match(r"(.+)-f([12])\.dat$", name)
        if "universal joint" in title and "complete" in title:
            kids = children(name)
            if len(kids) >= 3:
                out = dict(children=kids, fixed=[], sliders=[])
        elif title.startswith("turntable") and (f.org or "").lower().startswith("shortcut"):
            # a turntable in one file - 3680c01, its base and its top: the brushes of a bus depot's wash stood on
            # one and "p802 is part of the frame", nothing turned (round 35). Its pieces, joined as they are when
            # placed apart - only the halves known to turn on each other so (3679 on 3680, 3404 on 3403, 60474
            # on 61485): the halves of 4508c01 or 3404cc01 join nothing here, and taken apart they came apart
            kids = children(name)
            if sorted(n_.lower() for n_, _ in kids) in _TURNTABLE_HALVES:
                out = dict(children=kids, fixed=[], sliders=[])
        elif fm and lib.file(f"{fm.group(1)}-f{3 - int(fm.group(2))}.dat") is not None:
            A, B = children(name), children(f"{fm.group(1)}-f{3 - int(fm.group(2))}.dat")
            # (a spring inside is a file of its own in each: 41355-f1 in the shock drawn out, 41355-f2 in the one
            # pushed in - the same part. Told apart by name, the 9L and the 10L shock absorber were no assemblies)
            same_ = lambda n_: re.sub(r"-f\d\.dat$", ".dat", n_.lower())
            if len(A) >= 2 and [same_(a[0]) for a in A] == [same_(b[0]) for b in B]:
                dv = [B[i][1][:3, 3] - A[i][1][:3, 3] for i in range(len(A))]
                same_turn = all(np.allclose(A[i][1][:3, :3], B[i][1][:3, :3], atol=1e-4) for i in range(len(A)))
                mov = [i for i, v in enumerate(dv) if float(np.linalg.norm(v)) > 0.5]
                sta = [i for i in range(len(A)) if i not in mov]
                if mov and sta and same_turn and all(np.allclose(dv[i], dv[mov[0]], atol=0.5) for i in mov):
                    stroke = float(np.linalg.norm(dv[mov[0]]))
                    # a linear actuator: the bush its axle goes in is the screw, a piece of its own that turns
                    # in the body and sends the piston out
                    inp = [i for i in sta if "linear actuator" in title and A[i][0].lower() in ACTUATOR_INPUTS]
                    body = [i for i in sta if i not in inp]
                    if len(inp) == 1 and body:
                        # the file's own pieces (a body assembly counts as one), each with the first of the
                        # sub-parts it was taken apart into here: what pose() puts into a model in its place
                        tops, k0 = [], 0
                        for rr in f.refs:
                            cf = lib.file(rr.name)
                            n_sub = len(children(rr.name)) if cf is not None and (cf.org or "").lower().startswith("shortcut") else 1
                            tops.append((rr.name, int(getattr(rr, "color", 16)), np.asarray(rr.m, float), k0))
                            k0 += max(n_sub, 1)
                        is_in = fm.group(2) == "1"           # (drawn extended, the other file is the way back in)
                        out = dict(children=A, fixed=[body, mov],
                                   sliders=[(mov[0], body[0], dv[mov[0]] / stroke, A[mov[0]][1][:3, 3], 0.0, stroke)],
                                   screws=[(inp[0], mov[0], body[0], dv[mov[0]] / stroke * (1.0 if is_in else -1.0),
                                            A[inp[0]][1][:3, 3], _lead_of(name), (0.0 if is_in else stroke, stroke))],
                                   tops=tops if k0 == len(A) else None)
                    else:
                        out = dict(children=A, fixed=[sta, mov],
                                   sliders=[(mov[0], sta[0], dv[mov[0]] / stroke, A[mov[0]][1][:3, 3], 0.0, stroke)])
        elif "shock absorber" in title and "complete" in title:
            kids = children(name)
            tl = [(lib.file(n).title or "").lower() for n, _ in kids]
            pis = [i for i, t in enumerate(tl) if "piston" in t or "spring" in t]
            cyl = [i for i, t in enumerate(tl) if "cylinder" in t]
            if pis and cyl and len(pis) + len(cyl) == len(kids):
                P = np.vstack([lib.flat(n).tris.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3] for n, M in kids
                               if lib.flat(n) is not None and len(lib.flat(n).tris)])
                ax = np.zeros(3); ax[int(np.argmax(P.max(0) - P.min(0)))] = 1.0
                # pushing the piston toward the cylinder shortens it: about a stud of travel, none the other way
                to_cyl = kids[cyl[0]][1][:3, 3] - kids[pis[0]][1][:3, 3]
                sg = 1.0 if float(to_cyl @ ax) >= 0 else -1.0
                out = dict(children=kids, fixed=[cyl, pis], sliders=[(pis[0], cyl[0], ax * sg, kids[pis[0]][1][:3, 3], 0.0, 20.0)])
    if out is not None:
        cs = colours(name)
        out["colors"] = cs if len(cs) == len(out["children"]) else [16] * len(out["children"])
    _ASSEMBLY[name] = out
    return out


def _kept_check(s, mname, insts):
    """The check (depth=False) the session keeps for the model as it stands, where it was made of these very parts
    - each the same part, colour, place, line and step - and nothing was added to it after (a tread's loop held
    round its wheels: Session._treads_held); else None. Only read, as the session's own."""
    kept = s._kept_now().get(("report", mname, False))
    if kept is None or len(kept[0]) != len(insts):
        return None
    if any("!BRICKCAD TREAD" in h for m_ in s.models.values() for h in (m_.header or [])):
        return None
    for a, b in zip(kept[0], insts):
        if a is b:
            continue
        if (a.part != b.part or a.color != b.color or a.role != b.role or a.flex != b.flex or a.path != b.path
                or a.step != b.step or a.line != b.line or not np.array_equal(a.m, b.m)):
            return None
    return kept[2]


def _expand(s, scope, insts, owners, stand=None, pieces=None, across=None):
    """The model's instances with every one-part assembly replaced by its sub-parts (same owner id), and
    what holds those together: groups that are one piece, and sliders.
    stand: where each instance of that list stands now (a 4x4 each) - a pose kept beside the model. The
    instances are taken there, and an assembly's slide and its screw are told from where its pieces are: a
    piston that stands 30 LDU out has that much less to go, in a body that may have swung meanwhile.
    pieces: a list to be filled, row for row - None for a part, (the assembly's name, which of its pieces,
    the colour the piece has in the assembly's file) for a piece (the studio draws each by itself).
    across: a list to be filled with the pairs of pieces that stand on either side of an assembly's slide."""
    from .kinematics import Screw
    out_i, out_o, fixed, sliders, screws = [], [], [], [], []
    asms = []
    for ins, o in zip(insts, owners):
        asm = _assembly(s.lib, ins.part) if ins.role == "part" and scope.file(ins.part) is not None \
            and s.lib.file(ins.part) is not None else None
        if not asm:
            out_i.append(ins); out_o.append(o)
            if pieces is not None:
                pieces.append(None)
            continue
        base = len(out_i)
        for i, (n, M) in enumerate(asm["children"]):
            c = copy.copy(ins)
            c.part, c.m = n, ins.m @ M
            out_i.append(c); out_o.append(o)
            if pieces is not None:
                pieces.append((ins.part, i, int(asm["colors"][i])))
        fixed += [[base + i for i in grp] for grp in asm["fixed"] if len(grp) > 1]
        asms.append((base, ins, asm))
    if stand is not None:
        if len(stand) != len(out_i):
            raise ValueError(f"the pose kept beside the model is of {len(stand)} parts, the model has {len(out_i)}: "
                             f"it is another model's")
        for k, W in enumerate(stand):
            c = copy.copy(out_i[k])
            c.m = np.asarray(W, float)
            out_i[k] = c
    for base, ins, asm in asms:
        kids = asm["children"]

        def frame(b):
            # the assembly's own frame, as its piece b carries it now
            return ins.m if stand is None else out_i[base + b].m @ np.linalg.inv(kids[b][1])

        def gone(a, F, u):
            # how far piece a stands along u from where the assembly's file has it
            if stand is None:
                return 0.0
            return float((out_i[base + a].m[:3, 3] - (F[:3, :3] @ kids[a][1][:3, 3] + F[:3, 3])) @ (F[:3, :3] @ u))
        for a, b, u, p, lo, hi in asm["sliders"]:
            F = frame(b)
            R, t = F[:3, :3], F[:3, 3]
            d = gone(a, F, u)
            sliders.append((base + a, base + b, R @ u, R @ p + t + (R @ u) * d, lo - d, hi - d))
            if across is not None:
                side = lambda k_: next((g_ for g_ in asm["fixed"] if k_ in g_), [k_])
                across += [(base + x_, base + y_) for x_ in side(a) for y_ in side(b)]
        for i_, p_, b_, u, p, lead, out_ in asm.get("screws", ()):
            F = frame(b_)
            R, t = F[:3, :3], F[:3, 3]
            ax = R @ u
            if stand is not None and out_ is not None:
                out_ = (float(out_[0]) + gone(p_, F, u / float(np.linalg.norm(u))), out_[1])
            screws.append(Screw(base + i_, base + p_, R @ p + t, ax / float(np.linalg.norm(ax)), lead,
                                base + i_, base + p_, base + b_, None, out_))
    return out_i, out_o, fixed, sliders, screws


# shock absorbers and pneumatic cylinders LDraw has as assemblies: where a model places the piston and the
# cylinder of one as parts of its own (older files; cylinders drawn part way out), the pair is found by these
_STRUT_FILES = ("73129.dat", "41838.dat", "76138.dat", "76537.dat", "75348.dat", "2909c01.dat", "41475-f1.dat",
                "74741-f1.dat", "63144-f1.dat", "76320-f1.dat",
                "41355-f1.dat", "22020-f1.dat", "127c01-f1.dat", "127c02-f1.dat", "127c03-f1.dat", "335c01-f1.dat",
                "2793c01-f1.dat", "2797c01-f1.dat", "19475-f1.dat", "19476-f1.dat", "19478-f1.dat", "19482-f1.dat",
                "26288c01-f1.dat", "26674-f1.dat")
# (rods, cylinders) that are the pieces of one of those under other names
_STRUT_ALIASES = ((("32183c01.dat", "32183c02.dat"),
                   ("32181c01.dat", "32181c02.dat", "32181c03.dat", "32181c04.dat", "32181c05.dat")),)
_STRUTS = {}


def _strut_pairs(lib) -> dict:
    """(piston part, cylinder part) -> (the piston in the cylinder's frame when fully out, the way in as the
    cylinder has it, the stroke, the names of the parts that go with the piston: its spring)."""
    hit = _STRUTS.get(id(lib))
    if hit is not None:
        return hit
    import re
    out = {}
    for name in _STRUT_FILES:
        try:
            asm = _assembly(lib, name) if lib.file(name) is not None else None
        except Exception:
            asm = None
        if not asm or len(asm.get("sliders", ())) != 1 or asm.get("screws"):
            continue
        mov, sta, u, _, lo, hi = asm["sliders"][0]
        kids = asm["children"]
        Ms, Mm = np.asarray(kids[sta][1], float), np.asarray(kids[mov][1], float)
        with_it = next((grp for grp in asm["fixed"] if mov in grp), [mov])
        out.setdefault((kids[mov][0].lower(), kids[sta][0].lower()),
                       (np.linalg.inv(Ms) @ Mm, Ms[:3, :3].T @ np.asarray(u, float), float(hi - lo),
                        {kids[i][0].lower() for i in with_it if i != mov}))
        # the file's own pieces too - the piston rod and the body as the assemblies a model places (a cylinder's
        # body with its cap, a rod with its head): what sits elsewhere in the other file is the piston
        fm = re.match(r"(.+)-f1\.dat$", name)
        f1, f2 = lib.file(name), lib.file(f"{fm.group(1)}-f2.dat") if fm else None
        same_ = lambda n_: re.sub(r"-f\d\.dat$", ".dat", n_.lower())
        if f1 is None or f2 is None or [same_(r.name) for r in f1.refs] != [same_(r.name) for r in f2.refs]:
            continue
        dv = [np.asarray(b.m, float)[:3, 3] - np.asarray(a.m, float)[:3, 3] for a, b in zip(f1.refs, f2.refs)]
        mv = [i for i, v in enumerate(dv) if float(np.linalg.norm(v)) > 0.5]
        for i in mv:
            stroke = float(np.linalg.norm(dv[i]))
            for j in range(len(f1.refs)):
                if j in mv or "spring" in ((lib.file(f1.refs[j].name).title if lib.file(f1.refs[j].name) else "") or "").lower():
                    continue                    # (the coil is not what the rod slides in)
                Ms, Mm = np.asarray(f1.refs[j].m, float), np.asarray(f1.refs[i].m, float)
                out.setdefault((f1.refs[i].name.lower(), f1.refs[j].name.lower()),
                               (np.linalg.inv(Ms) @ Mm, Ms[:3, :3].T @ (dv[i] / stroke), stroke, set()))
    # the same two pieces under their other names: a cylinder with its cap in another colour, a rod with its
    # gasket under the number it had before it was moved (8448's damped shock absorbers are 32181c01 on
    # 32183c01; the library's own assembly is made of 32181c05 and 32183c02, with another origin)
    def leaves(n, M=np.eye(4), depth=0):
        ff = lib.file(n)
        if ff is None or depth > 3:
            return []
        t_ = (ff.title or "").lower()
        if (ff.org or "").lower().startswith("shortcut") or t_.startswith("~moved to"):
            rows_ = []
            for r in ff.refs:
                rows_ += leaves(r.name, M @ np.asarray(r.m, float), depth + 1)
            return rows_
        return [(n.lower(), M)]
    for group in _STRUT_ALIASES:
        for pn in group[0]:
            for cn in group[1]:
                if (pn, cn) in out:
                    continue
                for lp, Mp in leaves(pn):
                    for lc, Mc in leaves(cn):
                        row = out.get((lp, lc))
                        if row is not None and (pn, cn) not in out:
                            out[(pn, cn)] = (Mc @ row[0] @ np.linalg.inv(Mp), Mc[:3, :3] @ row[1], row[2], set())
    _STRUTS[id(lib)] = out
    return out


def _loose_struts(lib, insts, off=3.0, skip=()) -> tuple:
    """Sliders for shock absorbers whose piston and cylinder stand in the model as two parts: the rod in its
    tube, on one line (within `off` LDU - LDCad's sprung pairs are a little out of line), between fully out
    and fully in. No connector joins the two: each hung on its own pin and flapped, and a suspension had no
    strut. -> (sliders as _expand gives them, groups that are one piece: a spring with its piston)."""
    pairs = _strut_pairs(lib)
    if not pairs:
        return [], []
    import re

    def now_named(n):                   # a number the part has been moved from: 2947 is 2947a now
        f, hops = lib.file(n), 0
        while f is not None and getattr(f, "alias_of", None) and hops < 4:
            n = str(f.alias_of).lower().replace("\\", "/")
            n = n if n.endswith((".dat", ".ldr")) else n + ".dat"
            f, hops = lib.file(n), hops + 1
        return n
    # (a file may carry its own copy of a part under the set's name: "42053 - 19466c01.dat")
    names = [base_name(str(i.part).lower()) for i in insts]
    # the same cylinder with one port or with two (2947a, 2947b), the same pump base plain or reinforced: one
    # bore and one stroke. The library has an assembly of one of them only - 42043's grab cylinder, a 2947a
    # with its rod 2944, was three loose pieces, and its body and its rod "stopped" the crane's telescope
    var_ = lambda n: re.sub(r"(?<=\d)[a-z](?=(?:c\d+)?\.dat$)", "", n)
    for (p_, c_), row_ in list(pairs.items()):
        pairs.setdefault((var_(p_), var_(c_)), row_)
    known_ = {x for pc in pairs for x in pc}

    def as_known(n):                    # the name as the pairs have it: its own, the one it was moved to, or the variant's
        cands = (n, now_named(n))
        return next((c for c in cands if c in known_), next((var_(c) for c in cands if var_(c) in known_), n))
    names = [as_known(n) for n in names]
    pist, cyls = {p for p, _ in pairs}, {c for _, c in pairs}
    # (skip: the pieces of a complete shock absorber, which has its slider already)
    P = [k for k, n in enumerate(names) if n in pist and insts[k].role == "part" and k not in skip]
    C = [k for k, n in enumerate(names) if n in cyls and insts[k].role == "part" and k not in skip]
    sliders, fixed, used = [], [], set()
    for a in P:
        best = None
        for b in C:
            row = pairs.get((names[a], names[b]))
            if row is None or b in used:
                continue
            ext, u_c, stroke, _ = row
            rel = np.linalg.inv(insts[b].m) @ insts[a].m
            d = rel[:3, 3] - ext[:3, 3]
            c = float(d @ u_c)                                          # how far in it is drawn
            away = float(np.linalg.norm(d - c * u_c))
            ua = rel[:3, :3] @ (ext[:3, :3].T @ u_c)                    # the way in as the piston carries it
            # (a strut drawn a little past its stroke is a strut: the gas struts of 8448's wing doors stand
            # 3.7 LDU further out than the part goes)
            if away > off or float(ua @ u_c) < 0.995 or not (-5.0 <= c <= stroke + 5.0):
                continue
            if best is None or away < best[0]:
                best = (away, b, c)
        if best is None:
            continue
        _, b, c = best
        used.add(b)
        ext, u_c, stroke, with_it = pairs[(names[a], names[b])]
        c = min(max(c, 0.0), stroke)
        u = insts[b].m[:3, :3] @ u_c
        u = u / float(np.linalg.norm(u))
        pa, pb = insts[a].m[:3, 3], insts[b].m[:3, 3]
        sliders.append((a, b, u, np.asarray(pa, float).copy(), -c, stroke - c))
        # its spring, where the model has it as a part: on the line between the two, and one piece with the piston
        grp = [a]
        for k, n in enumerate(names):
            if n in with_it and insts[k].role == "part":
                q = insts[k].m[:3, 3] - pb
                t = float(q @ -u)
                if -5.0 <= t <= float(np.linalg.norm(pa - pb)) + 5.0 and float(np.linalg.norm(q + t * u)) <= off + 2.0:
                    grp.append(k)
        if len(grp) > 1:
            fixed.append(grp)
    return sliders, fixed


def _only_for_an_instant(g, lost) -> bool:
    """Bodies that cannot move at the pose as built: do they a little way along the group's other motions? A
    changeover catch whose crank stands in line with its link (the gear it holds is engaged: the crank is at
    the end of its throw) does not turn for that instant - and with its shaft's play taken away it "could no
    longer move", so the play was kept, and the catch slid along its shaft instead of swinging on it."""
    from .kinematics import LC
    N = g.null0()[0]
    if not lost or not N.shape[1]:
        return False
    try:
        z = N @ np.random.default_rng(1).normal(size=N.shape[1])
        z *= 0.08 * LC / max(float(np.abs(z).max()), 1e-9)
        T, err = g.project(g.advance({}, z, 1.0), None)
        if err >= 1e-4:
            return False
        J, _, G, _ = g.build(T)
        N2 = g._null(np.vstack([J, G]))
    except Exception:
        return False
    return all(float(np.abs(N2[g.col[b]:g.col[b] + 6, :]).max()) > 1e-7 for b in lost if b in g.col)


def _stopper(s, scope, insts, rep, reach=2.0, world_boxes=None, pool=None, joints=None):
    """The test "does shifting these parts along a line run them into something": see `stopped` below.
    For a few things shifted in a scene of any size (slide.py, round 38): `world_boxes` - the parts' boxes
    (lo, hi) where the caller has them; `pool` - the parts that may stand in the way (an index array: those near
    what is shifted, not the whole scene for every shift); `joints` - the joints that tell which pairs are joined
    (those of the parts that are shifted will do; all of the model's by default)."""
    pk = lambda x, y: (min(x, y), max(x, y))
    base = {pk(c.a, c.b) for c in rep.collisions if c.kind == "collision"}
    clash = collections.defaultdict(float)
    for j in (rep.joints if joints is None else joints):
        clash[pk(j.a, j.b)] = max(clash[pk(j.a, j.b)], j.clash_depth)
    from .collide import Collider
    from .connect import find_joints
    col = Collider(lambda ins: scope.flat(ins.part), s.an.cache)
    if world_boxes is None:
        keys = [s.an._key(scope, i.part) for i in insts]
    else:
        # (each part's key as it is asked for: a scene's 375,000 are not looked up for a few shifts)
        class _Keys(dict):
            def __missing__(self, k):
                v = self[k] = s.an._key(scope, insts[k].part)
                return v
        keys = _Keys()
    box = {} if world_boxes is None else dict(lo=world_boxes[0], hi=world_boxes[1])
    solid = np.array([i.role in ("part", "chain") for i in insts])
    pool = None if pool is None else np.asarray(pool, np.int64)

    def boxes():
        if "lo" not in box:
            box["lo"], box["hi"] = col.aabbs(insts, keys)
        return box["lo"], box["hi"]

    def stopped(moved, against, dirn, reach=reach, hit=None):
        """Does shifting `moved` by `reach` along dirn run it into `against` (None: into anything else)? Only
        the pairs whose boxes meet are looked at: mesh against mesh, more than 1 LDU deep (a face sliding along
        a face it touches is no stop), and for two parts joined to each other, a stop or collar driven further
        into the hole. hit: a list that is given the pair it ran into (the part moved, the part in its way)."""
        lo, hi = boxes()
        ran = lambda ka_, kb_: (hit.append((ka_, kb_)) if hit is not None else None) or True
        sh = reach * dirn
        for ka in moved:
            la, ha = lo[ka] + sh, hi[ka] + sh
            if pool is None:
                near = np.where(solid & (lo <= ha).all(1) & (hi >= la).all(1))[0]
            else:
                near = pool[solid[pool] & (lo[pool] <= ha).all(1) & (hi[pool] >= la).all(1)]
            ia = None
            for kb in near:
                kb = int(kb)
                if kb in moved or (against is not None and kb not in against) or pk(ka, kb) in base:
                    continue
                if ia is None:
                    ia = copy.copy(insts[ka])
                    ia.m = insts[ka].m.copy()
                    ia.m[:3, 3] = ia.m[:3, 3] + sh
                if pk(ka, kb) in clash:
                    js, _ = find_joints([ia, insts[kb]], s.an.cdb, scope)
                    if any(j.clash_depth > clash[pk(ka, kb)] + 1.0 for j in js):
                        return ran(ka, kb)
                    # two parts joined to each other may still meet away from the joint (a bevel gear on a
                    # differential's pin runs into the housing's wall): contact outside every joint's own region
                    hits = col.test(ia, insts[kb], keys[ka], keys[kb], delta=0.5, max_contacts=400)
                    if hits:
                        regs = [j.region() for j in js if j.kind != "align"]
                        if any(not any(bool(r_.contains(np.asarray(p_)[None, :])[0]) for r_ in regs) for p_ in hits):
                            return ran(ka, kb)
                    continue
                if col.test(ia, insts[kb], keys[ka], keys[kb], delta=0.5) is not None:
                    return ran(ka, kb)
                # a thin stop: a bush's flange (radius 9) against the rim of a hole's counterbore (radius 8)
                # overlaps it by a ring 1 LDU wide - nothing once both are shrunk half an LDU, yet it is what
                # holds every Technic shaft in place. Shifted straight along the shaft, a pair that did not
                # touch before and now cuts into each other is a stop however narrow the overlap
                # (... and a pair drawn a few tenths into each other - official files have a joiner half an LDU
                # into the clutch gear on either side of it - is asked the same of with a little more taken off
                # both: touching as drawn, a stop when shifted it never was, and a gear that the joiner's end
                # stops in its counterbore 1.5 LDU on "could shift 14 LDU", up to the driving ring)
                for thin_ in (0.15, 0.3):
                    if col.test(ia, insts[kb], keys[ka], keys[kb], delta=thin_) is None:
                        break
                    if col.test(insts[ka], insts[kb], keys[ka], keys[kb], delta=thin_) is None:
                        return ran(ka, kb)
        return False
    return stopped


LOOSE_SMALL = 30        # parts: a piece joined to nothing, up to this size, does not stop a motion (drive)
FOLLOWER_ROOM = 6.0     # LDU a bare shaft must be able to slide between its stops to be taken for a follower
FOLLOWER_FAR = 40.0     # ... and both stops within this of where it is drawn


def _followers(s, mech, insts, rep) -> list:
    """Shafts made to slide: an axle with a bush on it, in round holes only, that can go more than
    FOLLOWER_ROOM along its holes and is stopped both ways - a piston lifted by a cam and let fall again (the
    engine of 42110: six of them on six cams), a bolt, a push rod. Slim, each was taken for an axle that only
    turns in its holes and made one piece with what it rides in: the cam under it met a part of the frame, and
    the crank "jammed" 43 degrees round. [dict(parts, u, lo, hi)]: how far it can go either way along u from
    where it is drawn."""
    from .kinematics import joint_freedom
    scope = mech.scope
    out, stopped, members = [], None, None
    of = collections.defaultdict(list)
    for j in rep.joints:
        of[j.a].append(j)
        of[j.b].append(j)
    # (a shaft whose stack is full - a fork and the tongue in it between the axle's stop and its bush - goes
    # nowhere: taken for "a piston drawn standing on its cam", because the fork that stops it is not the piece
    # it rides in, the pivot of a bulldozer's push arm was a slider 20 LDU either way, and the arm rose along
    # it when the blade was lifted. kinematics.packed_on_shafts says which those are)
    full = {a_ for a_, _ in getattr(mech, "packed", ())}
    for ps in mech.pins.values():
        if len(ps) < 2 or len(ps) > 6 or full & set(ps):
            continue                                # (a bare axle has no stop of its own to be held by)
        P, u, ok = set(ps), None, True
        for k in ps:
            for j in of.get(k, ()):
                if (j.a in P) == (j.b in P):
                    continue
                f = joint_freedom(j, insts, scope, s.an.cdb)
                if f is None:
                    continue
                if f != "cyl" or j.axis is None:
                    ok = False
                    break
                a_ = np.asarray(j.axis, float)
                a_ = a_ / float(np.linalg.norm(a_))
                if u is None:
                    u = a_
                elif abs(abs(float(u @ a_)) - 1.0) > 1e-3:
                    ok = False
                    break
            if not ok:
                break
        if not ok or u is None:
            continue
        if stopped is None:
            stopped = _stopper(s, scope, insts, rep)
        def room_in(against):
            room = []
            for d_ in (u, -u):
                far = next((x_ for x_ in np.arange(1.0, FOLLOWER_FAR + 0.5, 1.0)
                            if stopped(P, against, d_, float(x_))), None)
                if far is None:
                    return None                     # nothing stops it this way: a shaft that can slide out
                room.append(float(far) - 1.0)
            return room
        s_up, s_dn = stopped(P, None, u, 2.0), stopped(P, None, -u, 2.0)
        room = None if s_up and s_dn else room_in(None)     # (held between its stops, as nearly every such shaft is)
        guide = None
        if (s_up and s_dn) or (room is not None and room[0] + room[1] < FOLLOWER_ROOM):
            # ... or drawn lifted, standing on what lifts it: the one piston of 42110's six that is drawn on
            # its cam at the top of its stroke is held from above by the block and from below by the cam,
            # which will go from under it. Told by this: the shaft is upright, something stops it going
            # down, and it is not what it rides in - a part of another body. Its room is then what its guide
            # leaves it.
            if abs(float(u[1])) < 0.5:
                continue
            if members is None:
                members = collections.defaultdict(set)
                for k_ in mech.parts:
                    members[mech.body_of(k_)].add(k_)
            guide = members.get(mech.body_of(next(iter(P))), set()) - P
            down, s_down = (u, s_up) if u[1] > 0 else (-u, s_dn)
            if not guide or not s_down or stopped(P, guide, down, 2.0):
                continue
            room = room_in(guide)
        if room is not None and room[0] + room[1] >= FOLLOWER_ROOM:
            out.append(dict(parts=sorted(ps), u=u.copy(), lo=-room[1], hi=room[0], rests=guide is not None))
    return out


def _settle(s, mech, insts, rep, reach=2.0, out=(2.0, 5.0, 9.0, 14.0, 20.0)):
    """Axial play. A body, with whatever it carries, that could slide along a smooth shaft: where its
    neighbours stop it both ways it is held and nothing is said (a wheel with a few LDU of play between the
    arms of its fork is held); where nothing stops it within a stud's length it is reported. Either way the
    slide is taken out of the motions (it is not what the mechanism does)."""
    scope = mech.scope
    mech.end_play = []                      # (parts of a shaft, its direction, LDU within which it is stopped)
    mech.sleeve_play = {}                   # (bar, sleeve) -> the ways nothing stops the bar within a stud's length
    mech.held_slides = []                   # what would slide as one and stands between faces: see between_faces
    mech.held_slide_rels = set()            # ... the joints (their id) whose slide is held for that
    mech.before_held = {}                   # body -> the group it was in before those were held (see the end)
    body_k = {k: mech.body_of(k) for k in mech.parts}
    nz = lambda v, eps: float(np.linalg.norm(v)) > eps
    loose = []
    stopped = _stopper(s, scope, insts, rep, reach)

    frame_parts = {k for b_ in mech.grounds for k in mech.all_parts(b_)} if mech.grounds else set()
    made_to_slide = {k_ for f_ in getattr(mech, "followers", None) or () for k_ in f_["parts"]}

    def can_move(g_):
        N = g_.null0()[0]
        if not N.shape[1]:
            return frozenset()
        return frozenset(b_ for b_, k_ in g_.col.items() if float(np.abs(N[k_:k_ + 6, :]).max()) > 1e-9)

    def between_faces(drv, tw, movers):
        """A slide that takes something turning along is a mechanism - a rack and its pinion. But where all
        that slides in it goes the one way and stands against what does not move at once, both ways, it is no
        motion: two halves of a model that hang together on axles in round holes and nothing else, held by the
        beams and bushes that lie against each other - and a lever with a pivot on each half "turns as the one
        half slides". (A super car's front half so stood first in its list of motions - 213 parts slide, one
        lever turns - and took 90 seconds to be found not to move at all.) Not a driving ring (it has its
        own two ends, see shifting), not what has a stroke."""
        rel_ = drv.get("rel")
        if rel_ is None or str(getattr(rel_, "made", "") or "").startswith("ring"):
            return None
        sl = [b for b in movers if not nz(tw[b][0], 1e-7)]
        if not sl:
            return None
        fast = max(sl, key=lambda b: float(np.linalg.norm(tw[b][1])))
        v0 = tw[fast][1] / float(np.linalg.norm(tw[fast][1]))
        if any(nz(np.cross(tw[b][1], v0), 1e-5) for b in sl):
            return None
        mv = set(movers)
        moved = {k for k in mech.parts if body_k.get(k) in sl}
        rest = {k for k in mech.parts if body_k.get(k) not in mv}
        hits = ([], [])
        if not moved or not rest or not stopped(moved, rest, v0, reach, hits[0]) or \
                not stopped(moved, rest, -v0, reach, hits[1]):
            return None
        return dict(rel=rel_, parts=sorted(moved), along=v0.copy(), against=[h_[0] for h_ in hits if h_],
                    bodies=set(sl),
                    turns=sorted(k for k in mech.parts if body_k.get(k) in mv and body_k.get(k) not in sl))
    resplit, wedged_rels = set(), set()
    for g in mech.groups():
        if not g.tied or g.n > 2400:
            continue
        # a smooth shaft in a round hole between two bodies: where the two stop each other both ways (a bush
        # against a beam on either side) it turns but does not slide
        cands = []
        N0_ = g.null0()[0]

        def goes_along(b_, p_, u_):
            """How far the group's free motions take body b_'s point p_ along u_ (0: not at all)."""
            k_ = g.col.get(b_)
            if k_ is None or not N0_.shape[1]:
                return 0.0
            vp = N0_[k_ + 3:k_ + 6, :] + np.cross((N0_[k_:k_ + 3, :] / LC).T, np.asarray(p_, float) - mech.c0[b_]).T
            return float(np.linalg.norm(np.asarray(u_, float) @ vp))
        for r in g.rels:
            if r.kind != "cyl":
                continue
            A, B = set(mech.all_parts(r.a)), set(mech.all_parts(r.b))
            u = r.u / float(np.linalg.norm(r.u))
            mv, st = (A, B) if len(A) <= len(B) else (B, A)
            # Which of the two slides: the smaller - unless it cannot go along this line at all and the other
            # can. (A piston rod through a guide block that sits on a cross axle in the frame: the block, two
            # parts, was "the shaft", and moved along the rod's line it met at once the beams its own axle
            # runs in - "stopped both ways", so the piston's slide was held as play. The crank then turned
            # by the only slide left, the 3.5 LDU of end play of that cross axle: a loader's engine "came to
            # a dead point" six degrees on, and 20 degrees of its wheels took 200 seconds of halved steps.)
            small, big = (r.a, r.b) if len(A) <= len(B) else (r.b, r.a)
            if goes_along(small, r.p, u) < 1e-7 < goes_along(big, r.p, u):
                mv, st = st, mv
                small = big
            # (... and where neither can - the rod of a piston on a crank that its own bearings hold, a shaft
            # tied to the next by a universal joint - there is no slide to speak of: held like the rest, but
            # "5 LDU of play" was said of what cannot go anywhere, four rods of one engine in a row)
            can_go = goes_along(small, r.p, u) > 1e-7
            # what can stop it: the other side of this joint, and the frame itself (a knob against the handle's
            # end, when the shaft's own bearings are two cross blocks that are bodies of their own). Not other
            # moving bodies - a push rod's crank goes with it - and not a gear it is in mesh with
            st = (st | frame_parts) - mv
            tight = stopped(mv, st, u) and stopped(mv, st, -u)
            if not tight and not all(any(stopped(mv, st, d_, far_) for far_ in (2.0, 3.5, 5.0)) for d_ in (u, -u)):
                continue
            cands.append((r, mv, st, u, tight, small, can_go))

        def play(parts_, u_, far_):
            # (said once for a shaft: the same parts along the same line come up at each joint of theirs whose
            # other side cannot go along it - an axle of 42070 stood twice in the list)
            ks_ = sorted(parts_)
            for i_, (k0_, u0_, f0_) in enumerate(mech.end_play):
                if k0_ == ks_ and abs(float(u0_ @ u_)) > 0.99:
                    mech.end_play[i_] = (k0_, u0_, max(f0_, far_))
                    return
            mech.end_play.append((ks_, np.asarray(u_, float).copy(), far_))

        def held(c_):
            r, mv, st, u, tight = c_[:5]
            if not tight and c_[6]:
                # stopped both ways only after a few LDU: held, with end play worth a word (a worm's axle that
                # can shift 3 LDU lets the jaws it drives rock five degrees)
                play(mv, u, next((far_ for far_ in (3.5, 5.0) if all(stopped(mv, st, d_, far_) for d_ in (u, -u))), 5.0))

        def slides_only(b_, u_, N):
            """Can this body do nothing but slide along u_?"""
            k_ = g.col.get(b_)
            if k_ is None or not N.shape[1]:
                return False
            v_ = N[k_ + 3:k_ + 6, :]
            return float(np.abs(N[k_:k_ + 3, :]).max()) < 1e-7 and \
                float(np.abs(v_ - np.outer(u_, u_ @ v_)).max()) < 1e-7

        def settle_(cs):
            # Each of these shafts, in order: held - unless something that could move no longer can once this
            # slide is taken away: a shaft with a universal joint in it has to shift a little as the joint
            # bends, and holding it fast locks the whole train (8868's steering); such a shaft keeps its play.
            # Asked of several at once first: where all of them together take nothing away, none of them
            # does alone (more held can only mean less that moves) - one decomposition of the joint matrix
            # for the lot, where one for every shaft was more than half of mechanism()'s time on a model of
            # 4,000 parts. Where they do take something away, half of them are asked, and half of that.
            # (The shaft itself is not "something that could move": one that can do nothing but slide along
            # this line - a guide block on a cross axle with 3.5 LDU of end play in the frame, a piston's rod
            # through it - stands still once held, and that is what holding it is for. Left free because "it
            # could no longer move", it was a second freedom of each cylinder of a loader's engine.)
            if not cs:
                return
            could = can_move(g)
            N_ = g.null0()[0]
            own_ = frozenset(c_[5] for c_ in cs if slides_only(c_[5], c_[3], N_))
            before_ = g._null0                  # (what was worked out without these locks: put back if they go)
            n0 = len(g.locks)
            if len(cs) > 1:
                for c_ in cs:
                    g.lock(("slide", c_[0]))
                if can_move(g) | own_ >= could:
                    for c_ in cs:
                        held(c_)
                    return
                del g.locks[n0:]
                g._null0 = before_
                settle_(cs[:len(cs) // 2])
                settle_(cs[len(cs) // 2:])
                return
            g.lock(("slide", cs[0][0]))
            lost_ = could - can_move(g) - own_
            if lost_ and not _only_for_an_instant(g, lost_):
                g.locks.pop()
                g._null0 = before_
                return
            held(cs[0])
        settle_(cands)
        wedged = []
        for _ in range(12):
            found = []
            for drv, V in g.motions():
                if drv["mode"] != "slide":
                    continue
                rel_ = drv.get("rel")
                if getattr(rel_, "lim", None) is not None and not str(getattr(rel_, "made", "") or "").startswith("ring"):
                    # a piston in its cylinder: a stroke with two ends, not play. (A driving ring on its joiner
                    # has two ends as well - and stays where shift() or its catch puts it: play, as before)
                    continue
                tw = g.twists({}, V)
                movers = [b for b in g.bodies if nz(tw[b][0], 1e-7) or nz(tw[b][1], 1e-6)]
                if not movers:
                    continue
                if any(nz(tw[b][0], 1e-7) for b in movers):
                    # something turns with it: a mechanism, not play - unless what slides in it stands
                    # between faces
                    row_ = between_faces(drv, tw, movers)
                    if row_ is not None:
                        wedged.append(row_)
                    continue
                # (two loose things side by side on one shaft come out as one motion, the second carried along
                # at half the speed: still play, as long as all of it goes the one way)
                fast = max(movers, key=lambda b: float(np.linalg.norm(tw[b][1])))
                v0 = tw[fast][1] / float(np.linalg.norm(tw[fast][1]))
                if any(nz(np.cross(tw[b][1], v0), 1e-5) for b in movers):
                    continue
                found.append((drv, movers, v0))
            for row_ in wedged:
                g.lock(("slide", row_["rel"]))
                wedged_rels.add(id(row_["rel"]))
                # (held on a second shaft as well: the same parts, said once)
                if not any(h_["parts"] == row_["parts"] for h_ in mech.held_slides):
                    mech.held_slides.append(row_)
            if wedged:
                resplit.add(id(g))
            if not found and not wedged:
                break
            wedged = []
            for drv, movers, dirn in found:
                moved = {k for k in mech.parts if body_k.get(k) in movers}
                far_ = [next((f_ for f_ in sorted({3.5, *out}) if stopped(moved, None, sg * dirn, f_)), None)
                        for sg in (1.0, -1.0)]
                free = [sg for sg, f_ in zip((1.0, -1.0), far_) if f_ is None]
                g.lock(("slide", drv["rel"]))
                if getattr(drv["rel"], "made", None) == "ring":
                    continue                                    # (a driving ring: held where it stands, see shifting)
                if getattr(drv["rel"], "made", None) in ("sleeve", "telescope"):
                    # (a bar in its sleeve is made to run: said with the sleeve, not as a shaft come loose)
                    if free:
                        mech.sleeve_play[(drv["rel"].pa, drv["rel"].pb)] = [[round(float(x) * sg, 2) + 0.0 for x in dirn] for sg in free]
                elif free:
                    loose.append((movers, dirn, free, drv))
                elif max(far_) > reach and not moved <= made_to_slide:
                    # Stopped both ways, but one of them only some way off: end play as well, and more of it than
                    # the joints above look for. (A crankshaft with no bush at either end, stopped by nothing
                    # within 5 LDU: its rods - which their pistons hold - were "the shafts" of those joints and
                    # "had 5 LDU of play" against the frame beside them; with the side that can go along the
                    # line taken for the shaft, nothing was said of it at all.) Not what is made to slide
                    # between its stops - a piston on its cam: that is said as what it is.
                    play(moved, dirn, max(far_))
        # (after the play of the shafts is held, above: taken before it, a rack's carriage on its two rails
        # "could do nothing but slide" and what it drives "lost nothing" when it was held - the pinion over
        # the rack could still shift along its own shaft's play, which was held a moment later)
        # ... and a shaft that nothing stops within those few LDU, but that can do nothing except slide along
        # its holes, where nothing else needs that slide in order to move: no motion of the mechanism either
        # - held, and said as a shaft come loose. (The guide block of a piston on a cross axle with no bush
        # either side: the block can wander 10 LDU one way and 50 the other, the rod swinging and the piston
        # shifting with it. That was "a motion" of the engine - a rod to be driven about its crank pin - and
        # a crank turned by the wheels took the guides along for the ride. Not a pure slide, which the loop
        # below takes: something turns with it. A rack on its pinion, a slider on its crank are needed by
        # what they drive: held, the pinion could not turn - they stay.)
        N0_ = g.null0()[0]
        for r in (g.rels if N0_.shape[1] else ()):
            if r.kind != "cyl" or r.lim is not None or \
                    str(r.made or "").startswith(("ring", "sleeve", "telescope", "actuator")):
                continue
            u = r.u / float(np.linalg.norm(r.u))
            mb = next((b_ for b_, o_ in ((r.a, r.b), (r.b, r.a))
                       if goes_along(o_, r.p, u) < 1e-7 < goes_along(b_, r.p, u) and slides_only(b_, u, N0_)), None)
            if mb is None:
                continue
            could = can_move(g)
            before_ = g._null0
            k_ = g.col[mb]
            z = N0_ @ (N0_[k_ + 3:k_ + 6, :].T @ u)             # (the shaft slid, and what has to go with it)
            g.lock(("slide", r))
            lost_ = could - can_move(g) - {mb}
            if lost_ and not _only_for_an_instant(g, lost_):
                g.locks.pop()
                g._null0 = before_
                continue
            # what is shifted to see where it stops: the shaft and what goes along the line with it without
            # turning (the piston in the guide); against what stands still in that (the rod swings: neither)
            tw = g.twists({}, z)
            rate = float(tw[mb][1] @ u)
            carried = {b_ for b_ in g.bodies if not nz(tw[b_][0], 1e-7 * abs(rate)) and
                       abs(float(tw[b_][1] @ u) - rate) < 0.1 * abs(rate)} | {mb}
            still = {b_ for b_ in g.bodies if not nz(tw[b_][0], 1e-7 * abs(rate)) and not nz(tw[b_][1], 1e-6 * abs(rate))}
            moved = {k for k in mech.parts if body_k.get(k) in carried}
            rest = {k for k in mech.parts if body_k.get(k) not in g.col or body_k.get(k) in still} - moved
            far_ = [next((f_ for f_ in out if stopped(moved, rest, sg * u, f_)), None) for sg in (1.0, -1.0)]
            free = [sg for sg, f_ in zip((1.0, -1.0), far_) if f_ is None]
            if free:
                loose.append(([mb], u.copy(), free, dict(rel=r, mode="slide")))
            elif max(far_) > reach:
                play(mech.all_parts(mb), u, max(far_))
            N0_ = g.null0()[0]
    if resplit:
        # what a slide so held was the one freedom of stands still now: it is frame, and what is left falls
        # into the smaller groups it really is (a car whose front half "could slide" on its shafts was one
        # group of 89 bodies - steering, four corners of suspension, the drive train and the engine solved as
        # one, every step of every one of them)
        # (A shaft that has only its play along its holes left stands still with them - and a drive that asks
        # for that play by name lets it go: such a body keeps the group it was in, mech.before_held, for that)
        out_ = []
        for g in mech._groups:
            if id(g) not in resplit:
                out_.append(g)
                continue
            subs = mech._split(g)
            in_ = {b_ for sub in subs for b_ in sub.bodies}
            mech.before_held.update({b_: g for b_ in g.bodies if b_ not in in_})
            out_ += subs
        out_.sort(key=lambda g_: -len(g_.bodies))
        mech._groups = out_
    mech.held_slide_rels = wedged_rels
    return loose


def _r(v, n=2):
    return [round(float(x), n) + 0.0 for x in v]


def _why_rigid(mech, owners, k) -> dict | None:
    """What makes part k one piece with its frame (Mechanism.why_rigid), said by ids: the joints that do it and
    a sentence. (round 33: a carousel's crank stood still, "neither can turn as the model stands", and nothing
    said that the handle's pin went down into the plate under it.)"""
    try:
        got = mech.why_rigid(k)
    except Exception:
        got = None
    if not got:
        return None
    kind, data = got
    me = owners[k]
    if kind == "lines":
        joins, words = [], []
        for rs in data[:3]:
            rows, ws = [], []
            for r in rs[:4]:
                via = list(dict.fromkeys(owners[x] for x in (r.via or ())))[:3]
                pa, pb = owners[r.pa], owners[r.pb]
                row = dict(parts=[pa, pb], at=_r(r.p, 1))
                if r.kind == "ball":
                    row["joint"] = "ball"
                    ws.append(f"{pa} on {pb} by a ball joint at {_r(r.p, 1)}")
                else:
                    row["about"] = _r(r.u, 3)
                    if via:
                        row["by"] = via
                    ws.append((f"{' and '.join(via)} {'joins' if len(via) == 1 else 'join'} {pa} to {pb}" if via else
                               f"{pa} in {pb}") + f" about {_r(r.u, 3)} at {_r(r.p, 1)}")
                rows.append(row)
            joins.append(dict(lines=rows))
            words.append("; ".join(ws))
        what = (f"{me} is one piece with the frame: " +
                ("its piece is held to it on two lines at once - " + words[0] if len(data) == 1 else
                 f"its piece was made one with others {len(data)} times, each time on two lines at once - " +
                 " | then ".join(f"({i + 1}) {w}" for i, w in enumerate(words)) + (" ..." if len(data) > 3 else "")) +
                ". About any one line it could turn, about two it cannot: take away (or move) the joint that "
                "should not be there and it turns")
        out = dict(part=me, joins=joins, what=what)
        if len(data) > 3:
            out["joins_in_all"] = len(data)
        return out
    hops = []
    for a, b, j in data[:6]:
        how = getattr(j, "kind", None) or "one piece"
        hops.append(dict(parts=[owners[a], owners[b]], joint=how))
    axle_ = any(h["joint"] == "axle" for h in hops)
    what = (f"{me} is fixed to the frame: " + ", ".join(f"{h['parts'][0]} - {h['parts'][1]} ({h['joint']})" for h in hops) +
            (" ..." if len(data) > 6 else "") +
            (". An axle in a cross hole turns with what it is in: a shaft that should turn goes through round holes"
             if axle_ else ". Fixed joints do not turn"))
    return dict(part=me, fixed_by=hops, what=what)


def _still_mesh_why(mech, owners, m, said) -> dict | str | None:
    """Why a pair of gears in mesh stands still: the gear of the two - or the nearest one geared to them -
    that is one piece with a frame, and what makes it so (_why_rigid). Said once; another still pair that
    the same gear holds points to it. said: part -> the pair it was said for."""
    ground_ = lambda k_: mech.body_of(k_) in mech.grounds
    by = collections.defaultdict(list)
    for q in mech.meshes:
        by[q.a].append(q.b)
        by[q.b].append(q.a)
    seen, todo, hit = {m.a: None, m.b: None}, collections.deque([m.a, m.b]), None
    while todo:
        x = todo.popleft()
        if ground_(x):
            hit = x
            break
        for y in by[x]:
            if y not in seen:
                seen[y] = x
                todo.append(y)
    if hit is None:
        return None
    path = [hit]
    while seen.get(path[-1]) is not None:
        path.append(seen[path[-1]])
    through = [owners[x] for x in path[::-1]]
    if hit in said:
        return f"as for {said[hit]}: {owners[hit]} is one piece with the frame" + \
            (f" (geared to these through {', '.join(through[1:-1])})" if len(through) > 2 else "")
    got = _why_rigid(mech, owners, hit)
    if not got:
        return None
    said[hit] = f"{owners[m.a]} - {owners[m.b]}"
    if len(through) > 2 or hit not in (m.a, m.b):
        got = dict(geared_through=through, **got)
    return got


def _what(s, scope, insts, ks, n=3) -> str:
    """A body in a few words: its biggest kinds of part."""
    cnt = collections.Counter()
    size, title = {}, {}
    for k in ks:
        nm = base_name(insts[k].part)
        nm = nm[:-4] if nm.endswith(".dat") else nm
        cnt[nm] += 1
        if nm not in size:
            f = scope.flat(insts[k].part)
            lo, hi = f.bbox() if f is not None and len(f.tris) else (np.zeros(3), np.zeros(3))
            size[nm] = float(np.linalg.norm(hi - lo))
            title[nm] = s.an.title_of(insts[k], scope).lstrip("~=_ ")
    top = sorted(cnt, key=lambda x: -size[x])[:n]
    txt = ", ".join((f"{cnt[x]}x " if cnt[x] > 1 else "") + f"{x} {' '.join(title[x].split())[:34]}".strip() for x in top)
    rest = sum(cnt.values()) - sum(cnt[x] for x in top)
    return txt + (f" + {rest} more" if rest else "")


def _body_row(s, mech, insts, owners, body, limit=10):
    ks = mech.all_parts(body)
    ids = list(dict.fromkeys(owners[k] for k in ks))       # (the sub-parts of a one-part assembly share its id)
    row = dict(parts=ids if len(ids) <= limit else ids[:limit], n=len(ids), what=_what(s, mech.scope, insts, mech.body_parts[body]))
    return row


def _ratio(x):
    """A speed ratio as a fraction when it is one (gears), e.g. "-1/3"."""
    if abs(x) < 1e-9:
        return None
    f = Fraction(x).limit_denominator(600)
    return (f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)) if abs(float(f) - x) < 2e-7 else None


def _now(tw, mode):
    """One body's motion right now, per turn of the driver (per LDU when the driver slides)."""
    d = describe_twist(*tw)
    k = TURN if mode == "turn" else 1.0
    per = "per_turn" if mode == "turn" else "per_ldu"
    if d[0] == "still":
        return None
    if d[0] == "slides":
        return dict(does="slides", along=_r(d[1], 3), **{f"ldu_{per}": round(d[2] * k, 2)})
    out = dict(does="turns", about=_r(d[1], 3), through=_r(d[2], 1))
    if mode == "turn":
        # (a rate too small for four decimals keeps three figures: "0.0" beside "turns" said nothing)
        out["turns_per_turn"] = round(d[3], 4) if abs(d[3]) >= 1e-3 else float(f"{d[3]:.3g}")
        fr = _ratio(d[3])
        if fr:
            out["ratio"] = fr
    else:
        out["degrees_per_ldu"] = round(math.degrees(d[3]), 3)
    if d[0] == "screws":
        out["does"] = "turns and shifts"
        out[f"ldu_{per}"] = round(d[4] * d[3] * k, 2)
    return out


def _drive_id(mech, owners, drv):
    """The part to name for a driver (the body's part at the joint) and the part it turns against."""
    r = drv["rel"]
    pa, pb = (r.pa, r.pb) if mech.body_of(r.pa) == drv["a"] else (r.pb, r.pa)
    return owners[pa], owners[pb]


_PITCH_CACHE = {}


def blade_pitch(tris, P, u):
    """How a part's faces are set to its turning: (pitch, area) - `area` (LDU^2) of faces that lie slanted to
    both the axis and the way they travel round it (blades), `pitch` the mean of (n.t)(n.a) over them: half
    the sine of twice the blades' angle to the plane they turn in, positive when turning by the right hand
    about u sends the air along +u. Flat discs, spokes, paddles and straight teeth come out at nothing, and
    so does anything with as much slanted one way as the other (a tyre's tread, a bevel's teeth). The sign
    does not depend on which way round a triangle is given."""
    tris = np.asarray(tris, float)
    if not len(tris):
        return 0.0, 0.0
    P, u = np.asarray(P, float), np.asarray(u, float)
    u = u / float(np.linalg.norm(u))
    cr = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ar = np.linalg.norm(cr, axis=1) / 2
    ok = ar > 1e-9
    n = np.zeros_like(cr)
    n[ok] = cr[ok] / (2 * ar[ok])[:, None]
    c = tris.mean(1) - P
    rad = c - np.outer(c @ u, u)
    r = np.linalg.norm(rad, axis=1)
    t = np.cross(u, rad)
    tn = np.linalg.norm(t, axis=1)
    okr = ok & (tn > 1e-9) & (r > 12.0)                   # (beyond the hub)
    t[okr] = t[okr] / tn[okr][:, None]
    na, nt = n @ u, np.einsum("ij,ij->i", n, t)
    blade = okr & (np.abs(na) > 0.15) & (np.abs(nt) > 0.15)
    A = float(ar[blade].sum())
    if A < 1e-9:
        return 0.0, 0.0
    # (blades reach out from the hub: a tread's blocks all lie at one radius)
    rb = r[blade]
    order = np.argsort(rb)
    cum = np.cumsum(ar[blade][order]) / A
    r10, r90 = float(rb[order][np.searchsorted(cum, 0.1)]), float(rb[order][min(np.searchsorted(cum, 0.9), len(rb) - 1)])
    if r90 - r10 < 10.0:
        return 0.0, 0.0
    return float((ar[blade] * na[blade] * nt[blade]).sum() / A), A


def _blows(s, mech, insts, owners, scope, body, P, u, turned):
    """The parts of a turning body that are fans: pitched blades, and which way they send the air when the
    body turns `turned` (degrees, by the right hand about u)."""
    rows = []
    u = np.asarray(u, float)
    u = u / float(np.linalg.norm(u))
    for k_ in mech.all_parts(body):
        ins = insts[k_]
        try:
            if mech.gears.of(ins, scope) is not None:
                continue                                  # (a worm is a screw, and no fan)
        except Exception:
            pass
        f_ = scope.flat(ins.part)
        if f_ is None or len(f_.tris) < 8:
            continue
        R, t0 = ins.m[:3, :3], ins.m[:3, 3]
        ul, Pl = R.T @ u, R.T @ (np.asarray(P, float) - t0)
        key = (s.an._key(scope, ins.part), tuple(np.round(ul, 3)), tuple(np.round(Pl, 1)))
        if key not in _PITCH_CACHE:
            sc = float(abs(np.linalg.det(R))) ** (1 / 3)
            _PITCH_CACHE[key] = blade_pitch(np.asarray(f_.tris, float), Pl, ul) if abs(sc - 1.0) < 1e-3 else (0.0, 0.0)
        pitch, area = _PITCH_CACHE[key]
        if area < 250.0 or abs(pitch) < 0.08:
            continue
        way = u * (1.0 if pitch * turned > 0 else -1.0)
        i_ = int(np.argmax(np.abs(way)))
        toward = ("upward" if way[1] < 0 else "downward") if abs(way[1]) > 0.85 else \
            (f"toward {'+' if way[i_] > 0 else '-'}{'xyz'[i_]}" if abs(way[i_]) > 0.85 else
             f"along [{way[0]:.2f}, {way[1]:.2f}, {way[2]:.2f}]")
        ang = math.degrees(0.5 * math.asin(min(1.0, 2 * abs(pitch))))
        rows.append(dict(part=owners[k_], what=s.an.title_of(ins, scope).lstrip("~=_ "), blows=toward,
                         blades_set_at_deg=round(ang),
                         note="turned the other way it blows the other way (blades are read off the part's shape: "
                              "the mean slant of the faces that lie askew to both the axis and their way round it)"))
    if not rows:
        # blades built up of parts (sails of plates set askew on a hub): the same measure over the whole body
        try:
            ks = [k_ for k_ in mech.all_parts(body) if mech.gears.of(insts[k_], scope) is None]
            if 2 <= len(ks) <= 400:
                allt = []
                for k_ in ks:
                    f_ = scope.flat(insts[k_].part)
                    if f_ is not None and len(f_.tris):
                        allt.append(np.asarray(f_.tris, float) @ insts[k_].m[:3, :3].T + insts[k_].m[:3, 3])
                if allt:
                    pitch, area = blade_pitch(np.vstack(allt), P, u)
                    if area >= 1000.0 and abs(pitch) >= 0.08:
                        way = u * (1.0 if pitch * turned > 0 else -1.0)
                        i_ = int(np.argmax(np.abs(way)))
                        toward = ("upward" if way[1] < 0 else "downward") if abs(way[1]) > 0.85 else \
                            (f"toward {'+' if way[i_] > 0 else '-'}{'xyz'[i_]}" if abs(way[i_]) > 0.85 else
                             f"along [{way[0]:.2f}, {way[1]:.2f}, {way[2]:.2f}]")
                        rows.append(dict(part=owners[ks[0]], built_of=len(ks), blows=toward,
                                         blades_set_at_deg=round(math.degrees(0.5 * math.asin(min(1.0, 2 * abs(pitch))))),
                                         note="blades built up of parts set askew to the plane they turn in; turned "
                                              "the other way they send the air the other way"))
        except Exception:
            pass
    return rows


def _open_end(s, mech, insts, scope, body, P, u):
    """The end of a shaft's body that a hand gets at: (+1 or -1 along u, the instance there) - (0, None) when
    it cannot be told. From each end a line is run on along the axis: the end from which it meets no other
    part is in the open (a steering wheel above its dashboard, a knob on a roof, a crank outside a wall);
    where both are, or neither, it is the end with the body's widest part (what a hand holds is wider than
    the shaft it sits on)."""
    from .collide import Collider
    from .strings import rod
    P, u = np.asarray(P, float), np.asarray(u, float)
    u = u / float(np.linalg.norm(u))
    ks = list(mech.all_parts(body))
    span = {}                                             # instance -> (least, most along u, widest about the axis)
    cor = {}
    for k_ in range(len(insts)):
        f_ = scope.flat(insts[k_].part)
        if f_ is None or not len(f_.tris):
            continue
        lo_p, hi_p = (np.asarray(x_, float) for x_ in f_.bbox())
        c8 = np.array([[x_, y_, z_] for x_ in (lo_p[0], hi_p[0]) for y_ in (lo_p[1], hi_p[1]) for z_ in (lo_p[2], hi_p[2])])
        cor[k_] = c8 @ insts[k_].m[:3, :3].T + insts[k_].m[:3, 3]
    for k_ in ks:
        if k_ not in cor:
            continue
        rel = cor[k_] - P
        ax = rel @ u
        rad = np.linalg.norm(rel - np.outer(ax, u), axis=1)
        span[k_] = (float(ax.min()), float(ax.max()), float(rad.max()))
    if not span:
        return 0, None
    s_lo, s_hi = min(v_[0] for v_ in span.values()), max(v_[1] for v_ in span.values())
    allc = np.vstack(list(cor.values()))
    far = float(np.linalg.norm(allc.max(0) - allc.min(0))) + 40.0
    col = Collider(lambda ins: scope.flat(ins.part), s.an.cache)
    key = lambda ins: s.an._key(scope, ins.part)
    mine = set(ks)
    free = {}
    for sg, s_end in ((1, s_hi), (-1, s_lo)):
        p0 = P + u * (s_end + sg * 1.0)
        p1 = p0 + u * (sg * far)
        r_ = rod(p0, p1, radius=0.6)
        lo_r, hi_r = np.minimum(p0, p1) - 1.0, np.maximum(p0, p1) + 1.0
        hit = False
        for j, c_ in cor.items():
            if j in mine or (c_.min(0) > hi_r).any() or (c_.max(0) < lo_r).any():
                continue
            if col.test(r_, insts[j], key(r_), key(insts[j]), delta=0.0) is not None:
                hit = True
                break
        free[sg] = not hit
    widest = max(span, key=lambda k_: span[k_][2])
    mid = (s_lo + s_hi) / 2
    w_side = (span[widest][0] + span[widest][1]) / 2 - mid
    if free[1] != free[-1]:
        side = 1 if free[1] else -1
    elif abs(w_side) >= 2.0:
        side = 1 if w_side > 0 else -1
    else:
        return 0, None
    # the part to name there: the widest of those that reach within a stud of that end
    end = s_hi if side > 0 else s_lo
    near = [k_ for k_ in span if abs((span[k_][1] if side > 0 else span[k_][0]) - end) <= 20.0]
    return side, max(near, key=lambda k_: span[k_][2]) if near else widest


def _rack_runs(mech, insts, owners, scope, g):
    """Each pinion on a rack, with the stretch of teeth it can run along: the rack it is in mesh with and
    every other rack on the same body that carries the line of teeth on (two 1 x 4 racks end to end are one
    rack of twenty teeth - the pinion at their joint is in mesh with both, and leaves neither). Rows of
    dict(pinion, racks, wa, wb, oa, c0, d0, lo, hi): positions along d0 from c0, as built."""
    rows, seen = [], set()
    for m_, wa_, wb_ in g.meshes:
        if m_.kind != "rack":
            continue
        tg_ = mech.gears.of(insts[m_.b], scope)
        if tg_ is None or not tg_.half:
            continue
        Mb_ = insts[m_.b].m
        c0, d0 = Mb_[:3, :3] @ tg_.center + Mb_[:3, 3], Mb_[:3, :3] @ tg_.axis
        d0 = d0 / float(np.linalg.norm(d0))
        spans = [(-float(tg_.half), float(tg_.half), m_.b)]
        for k2 in mech.all_parts(wb_):
            if k2 == m_.b:
                continue
            t2 = mech.gears.of(insts[k2], scope)
            if t2 is None or t2.kind != "rack" or not t2.half:
                continue
            M2 = insts[k2].m
            c2, d2 = M2[:3, :3] @ t2.center + M2[:3, 3], M2[:3, :3] @ t2.axis
            if abs(abs(float(d2 @ d0)) / float(np.linalg.norm(d2)) - 1.0) > 1e-3:
                continue
            off = (c2 - c0) - d0 * float((c2 - c0) @ d0)
            if float(np.linalg.norm(off)) > 1.5:
                continue                                   # (another line of teeth: a rack beside it, or facing it)
            s2 = float((c2 - c0) @ d0)
            spans.append((s2 - float(t2.half), s2 + float(t2.half), k2))
        # the stretch the pinion stands on, grown by every rack that reaches it
        s0 = float((np.asarray(m_.oa, float) - c0) @ d0)
        lo, hi, ks = spans[0][0], spans[0][1], [spans[0][2]]
        grew = True
        while grew:
            grew = False
            for a_, b_, k_ in spans[1:]:
                if k_ in ks:
                    continue
                if a_ <= hi + 0.5 and b_ >= lo - 0.5:
                    lo, hi = min(lo, a_), max(hi, b_)
                    ks.append(k_)
                    grew = True
        key = (wa_, wb_, round(lo + float(c0 @ d0), 1), round(hi + float(c0 @ d0), 1), m_.a)
        if key in seen:
            continue
        seen.add(key)
        rows.append(dict(pinion=owners[m_.a], racks=sorted(owners[k_] for k_ in ks), wa=wa_, wb=wb_,
                         oa=np.asarray(m_.oa, float), c0=c0, d0=d0, lo=lo, hi=hi, s0=s0))
    return rows


def _differentials(s, mech, insts, owners, g, limit=4):
    """Gears carried round: a gear that turns on a body which itself turns (the bevel in a differential's
    casing, a planet on its carrier) and meshes with two gears on other bodies. Carrier and the two sides
    are three members of which any two decide the third: what each does is theirs to share, and which share
    a drive shows depends on what is held. Found by what the joints and meshes allow - holding one and
    turning another - not by the parts' names. Rows for the report, each with `_bodies` (carrier, side,
    side) for the caller."""
    rows = []
    try:
        if not g.meshes or len(g.bodies) < 4 or g.dof() < 2:
            return rows
        lines = collections.defaultdict(list)             # body -> [(other body, rel)]: the lines it turns on
        for r in g.rels:
            if r.kind in ("rev", "cyl"):
                lines[r.a].append((r.b, r)); lines[r.b].append((r.a, r))
        partners = collections.defaultdict(set)
        for m_, a, b in g.meshes:
            if m_.kind == "gear":
                partners[a].add(b); partners[b].add(a)
        found = collections.OrderedDict()                 # (carrier, side, side) -> [(planet, its line)]
        for P in sorted(partners):
            if P not in g.col or len(partners[P]) < 2:
                continue
            for C, rel in lines[P]:
                if C not in g.col:
                    continue
                sides = sorted(o for o in partners[P] if o != C and o in g.col)
                for i_, S1 in enumerate(sides):
                    for S2 in sides[i_ + 1:]:
                        found.setdefault((C, S1, S2), []).append((P, rel))
        if not found:
            return rows
        drivers = [d for d in g.drivers() if d["mode"] == "turn" and not d.get("ball")]
        def driver_of(S, C):
            best = None
            for d in drivers:
                if S not in (d["a"], d["b"]):
                    continue
                o = d["b"] if d["a"] == S else d["a"]
                rank = 0 if o not in g.col else (1 if o == C else 2)
                if best is None or rank < best[0]:
                    best = (rank, dict(d, a=S, b=o))
            return best[1] if best is not None and best[0] < 2 else None
        spin = lambda tw, b, u: float(tw[b][0] @ u)
        for (C, S1, S2), planets in found.items():
            if len(rows) >= limit:
                break
            d1, d2 = driver_of(S1, C), driver_of(S2, C)
            if d1 is None or d2 is None:
                continue
            u = np.asarray(d1["u"], float)
            if abs(abs(float(u @ np.asarray(d2["u"], float))) - 1.0) > 1e-3:
                continue                                  # (the two sides on one line: a differential, a planetary set)
            Va, _ = g.velocity({}, d1, (C,))              # the carrier held: side against side
            Vb, _ = g.velocity({}, d1, (S2,))             # one side held: the carrier against the other
            if Va is None or Vb is None:
                continue
            ta, tb = g.twists({}, Va), g.twists({}, Vb)
            w1a, w2a = spin(ta, S1, u), spin(ta, S2, u)
            w1b, wcb = spin(tb, S1, u), spin(tb, C, u)
            if min(abs(w1a), abs(w2a), abs(w1b), abs(wcb)) < 1e-6:
                continue
            if float(np.linalg.norm(np.cross(tb[C][0], u))) > 1e-4 * abs(wcb) + 1e-9:
                continue                                  # (the carrier turns about the sides' own line)
            rho, sig = w2a / w1a, wcb / w1b
            pa_ = lambda d: _drive_id(mech, owners, d)[0]
            s1, s2 = pa_(d1), pa_(d2)
            rel0 = planets[0][1]
            ck = rel0.pb if mech.body_of(rel0.pa) == planets[0][0] else rel0.pa
            cid = owners[ck]
            pids = list(dict.fromkeys(owners[(r_.pa if mech.body_of(r_.pa) == P_ else r_.pb)] for P_, r_ in planets))
            fmt = lambda x: _ratio(x) or str(round(x, 3))
            # what turns the carrier from outside: a gear on its body in mesh with one that is neither side
            # nor carried by it
            carried = {P_ for P_, _ in planets}
            inp = None
            for m_, a, b in g.meshes:
                if m_.kind not in ("gear", "worm") or C not in (a, b):
                    continue
                o = b if a == C else a
                if o in carried or o in (S1, S2):
                    continue
                ko = m_.b if a == C else m_.a
                inp = dict(part=owners[ko], teeth=[int(m_.nb if a == C else m_.na), int(m_.na if a == C else m_.nb)],
                           **({"a_worm": True} if m_.kind == "worm" else {}))
                break
            even = abs(sig - 0.5) < 2e-3
            turn_ = inp["part"] if inp else cid
            row = dict(
                carrier=cid, what=s.an.title_of(insts[ck], mech.scope).lstrip("~=_ "), carries=pids, between=[s1, s2],
                with_the_carrier_held=f"{s2} turns {fmt(rho)} for each turn of {s1}",
                with_one_side_held=f"{s1} turns {fmt(1.0 / sig)} for each turn of the carrier while {s2} is held"
                                   + (f", {s2} {fmt(1.0 / (1.0 - sig))} while {s1} is" if abs(1.0 - sig) > 1e-6 else ""),
                law=("the carrier turns at the mean of the two sides" if even else
                     f"carrier = {fmt(sig)} x {s1} + {fmt(1.0 - sig)} x {s2} (in turns)"),
                says=("a differential: what turns the carrier is shared between the two sides - alike while both go "
                      "as easily, one the faster by what the other is slower when they do not (a car in a bend)"
                      if even else
                      "an epicyclic train: three members, any two of which decide the third"),
                **({"carrier_turned_by": inp} if inp else {}),
                try_it=f"drive('{turn_}') turns both sides alike (nothing held back); drive('{turn_}', hold=['{s2}']) "
                       f"shows {s1} taking all of it; drive('{s1}', hold=['{turn_}']) shows the two sides turning "
                       f"against each other",
                _bodies=(C, S1, S2))
            rows.append(row)
    except Exception:
        return rows
    return rows


def mechanism(s, model=None, ground=None, limit=40, budget=25.0) -> dict:
    """What can move in the model as it stands. budget: seconds after which the motions still to be described
    are described from their speeds at the pose as built instead of from a short way along them."""
    import time as _time
    t_start = _time.time()
    mech, insts, owners, rep, mname = build(s, model, ground)
    groups = mech.groups()
    out = dict(parts=len(mech.parts), bodies=len(mech.body_parts),
               frame=dict(parts=len(mech.all_parts(mech.ground)) if mech.ground in mech.body_parts else 0,
                          has=[owners[k] for k in mech.body_parts.get(mech.ground, [])[:6]]))
    # a frame of a few parts is a guess (a test rig, a mechanism begun before its base): a rod with a bush and a
    # figure on it outnumbers the one beam it stands in, and is then what "stands still" - said, with the way out
    n_frame = out["frame"]["parts"]
    n_all = sum(len(mech.all_parts(b)) for b in mech.body_parts if mech.ground_of.get(b) == mech.ground)
    if 0 < n_frame and (n_frame <= 6 or n_frame < 0.12 * n_all) and len(mech.body_parts) > 1 and not ground:
        others = sorted(((len(mech.all_parts(b)), b) for b in mech.body_parts
                         if b != mech.ground and mech.ground_of.get(b) == mech.ground), reverse=True)
        if others:
            out["frame"]["note"] = (
                f"taken as what stands still: a body of {n_frame} of the {n_all} parts (the one with most parts "
                f"among those joined on more than one line, or what stands on the table) - everything else is "
                f"described moving against it. With so little of the model in it that is a guess (a chassis whose "
                f"sides are not yet tied to each other is several bodies): if another part is the one that stands "
                f"still (e.g. {owners[min(mech.body_parts[others[0][1]])]}), pass ground=<its id> to mechanism(), "
                f"drive() and travel()")
    motions, singles, dof, floating = [], [], 0, []
    swivels = collections.OrderedDict()
    hurried = 0
    moving_bodies = set()
    diffs = []
    for g in groups:
        if not g.tied:
            floating.append(sorted(owners[k] for b in g.bodies for k in mech.body_parts[b])[:8])
            continue
        if g.n > 2400:
            motions.append(dict(skipped=f"a group of {len(g.bodies)} bodies is too large to analyse as a whole; "
                                        f"drive() one of its parts instead"))
            continue
        if _time.time() - t_start <= budget:
            diffs += _differentials(s, mech, insts, owners, g)
        earlier = []                                     # this group's drivers already listed
        for drv, V in g.motions():
            dof += 1
            tw = g.twists({}, V)
            # a motion is listed with the ones before it held still (what a hand does with the others let
            # be): where those are turned against the frame, the short way along it is followed so too - a
            # differential's second motion is one side against the other, not the whole axle going round
            # once more
            held_ = [d_["a"] for d_ in earlier if d_["b"] not in g.col and d_["a"] in g.col and d_["a"] != drv["a"]]
            if len(held_) != len(earlier) or not getattr(g, "motions_strict", False):
                held_ = []
            if held_:
                V0_, _ = g.velocity({}, drv, sparse=True)
                if V0_ is None or not any(float(np.abs(V0_[g.col[b_]:g.col[b_] + 6]).max()) > 1e-9 for b_ in held_):
                    held_ = []                           # (they stand still in it anyway: nothing to say)
            earlier.append(drv)
            rows = collections.OrderedDict()
            for b in g.bodies:
                now = _now(tw[b], drv["mode"])
                if now is None:
                    continue
                moving_bodies.add(b)
                key = repr(sorted(now.items()))
                if key in rows:
                    extra = _body_row(s, mech, insts, owners, b)
                    rows[key]["parts"] = (rows[key]["parts"] + extra["parts"])[:10]
                    rows[key]["n"] += extra["n"]
                else:
                    rows[key] = dict(_body_row(s, mech, insts, owners, b), **now)
            part, against = _drive_id(mech, owners, drv)
            rws = sorted(rows.values(), key=lambda r_: -r_["n"])
            push = g.gravity({}, V, mech.weights)
            fric = bool(drv["rel"].fric)
            if len(rows) > 1 and _time.time() - t_start > budget:
                hurried += 1
            elif len(rows) > 1:
                # a short way along it: at the pose as built a piston may stand at its dead point, where its
                # speed is nothing, and a link's speed says little
                far, stp = (math.radians(24), math.radians(6)) if drv["mode"] == "turn" else (6.0, 1.5)
                gf = g.focus(drv, held_)
                frames, _ = gf.sweep(drv, far, stp, held_, rough=False)
                if len(frames) <= 3:
                    # (drawn at an end - an actuator with its piston in, a door shut against its frame: the
                    # short way is the other way. A piston could be pushed a twentieth of an LDU past its end,
                    # and that was "a short way along it".)
                    back, _ = gf.sweep(drv, -far, stp, held_, rough=False)
                    if len(back) > len(frames):
                        frames = back
                if len(frames) > 3:
                    rws = _rows(s, mech, insts, owners, gf, track(frames, gf), drv["mode"], frames=frames, least=0.02)
                    for r_ in rws:
                        for key in ("turned", "moved", "centre_moved", "between", "through"):
                            r_.pop(key, None)
                        if r_.get("slides_in"):
                            # (a short way along the motion only: that it slides in a guide that is itself
                            # carried, and in what - the stroke is travel()'s to give)
                            r_["slides_in"] = dict(against=r_["slides_in"]["against"], along=r_["slides_in"]["along"],
                                                   stroke="travel() of the driver gives it")
                    moving_bodies.update(b for b in gf.bodies if
                                         any(float(np.abs(f[2][gf.col[b]:gf.col[b] + 6]).max()) > 1e-9 for f in frames))
            if len(rws) == 1 and drv["mode"] == "turn" and rws[0].get("does") == "turns" and drv.get("ball"):
                # a ball in its socket: one row for all the ways it turns (a head that turns, nods and tilts)
                r0 = rws[0]
                row = swivels.setdefault(id(drv["rel"]), dict(
                    part=part, on=against, n=r0["n"], what=r0["what"], **({"parts": r0["parts"]} if 1 < r0["n"] <= 6 else {}),
                    at=_r(drv["p"], 1), ways=0,
                    turns="any way across its shaft, about the middle of the constant-velocity joint (its spin goes "
                          "over to the other shaft)" if drv.get("bends") else "any way about the ball's centre",
                    **({"in_a_friction_socket": True} if fric else {})))
                row["ways"] += 1
                if abs(push) >= 0.02:
                    row["gravity_nmm"] = max(row.get("gravity_nmm", 0.0), round(abs(push), 3))
            elif len(rws) == 1 and drv["mode"] == "turn" and rws[0].get("does") == "turns":
                # one thing turning on its own joint and taking nothing with it: a wheel, a rotor, a flap - or
                # something held by a single pin that was meant to be fixed
                r0 = rws[0]
                # (a locking hinge - 44301/44302, 60470/60471, 30383 - holds at its clicks: a fighter's wings on
                # them were "free to turn and out of balance" like a door's, round 37)
                click_ = False
                if getattr(drv["rel"], "made", "") == "hinge":
                    for i_ in (drv["rel"].pa, drv["rel"].pb):
                        try:
                            click_ = click_ or (0 <= i_ < len(insts) and
                                                "locking" in s.an.title_of(insts[i_], s.doc().scope).lower())
                        except Exception:
                            pass
                singles.append(dict(part=part, about=against, n=r0["n"], what=r0["what"], axis=r0["about"],
                                    **({"parts": r0["parts"]} if 1 < r0["n"] <= 6 else {}),
                                    **({"gravity_nmm": round(push, 3)} if abs(push) >= 0.02 else
                                       {"hangs_at_rest": "its weight is below its joint: it stays here, and hangs "
                                                         "plumb when what carries it tips"}
                                       if _hangs(mech, drv) else {"balanced": True}),
                                    **({"on_a_friction_pin": True} if fric else {}),
                                    **({"swings_on": "a hinge" if drv["rel"].made == "hinge" else "a clip"}
                                       if getattr(drv["rel"], "made", "") in ("hinge", "clip") else {}),
                                    **({"on_a_click_hinge": True} if click_ else {})))
            else:
                loop = _bare_loop(g, tw)
                held_ids = [owners[min(mech.body_parts[b_])] for b_ in held_]
                for d_ in earlier[:-1]:
                    if d_["a"] in held_:
                        held_ids[held_.index(d_["a"])] = _drive_id(mech, owners, d_)[0]
                motions.append(dict(drive=dict(part=part, about=against, **({"slide": True} if drv["mode"] == "slide" else {}),
                                               **({"with_held": held_ids,
                                                   "note": "the motion that is left with the drivers listed before it "
                                                           "held still: drive(part, hold=with_held) follows it"}
                                                  if held_ids else {})),
                                    **({("gravity_nmm" if drv["mode"] == "turn" else "gravity_n"): round(push, 3)}
                                       if abs(push) >= 0.02 else {}),
                                    **({"looks_like": loop} if loop else {}),
                                    moves=rws))
    motions.sort(key=lambda m_: -sum(r_["n"] for r_ in m_.get("moves", [])))
    singles.sort(key=lambda r_: -r_["n"])
    # a figure's own joints - arms, legs, hands, head - are freedoms, but not mechanisms of the model: counted,
    # and kept out of the lists (a minifig on a sliding table made "a second mechanism" of its legs)
    fig_ = lambda what_: all("minifig" in x_.lower() for x_ in str(what_).split(", ") if not x_.strip().startswith("+")) \
        and "minifig" in str(what_).lower()
    figs_m = [m_ for m_ in motions if m_.get("moves") and all(fig_(r_["what"]) for r_ in m_["moves"])]
    figs_s = [r_ for r_ in singles if fig_(r_["what"])]
    if figs_m or figs_s:
        motions = [m_ for m_ in motions if not any(m_ is f_ for f_ in figs_m)]
        singles = [r_ for r_ in singles if not any(r_ is f_ for f_ in figs_s)]
        out["a_figures_own_joints"] = dict(n=len(figs_m) + len(figs_s),
                                           what="arms, legs, hands and heads of minifigs turn on their own joints: "
                                                "counted in degrees_of_freedom, not listed among the motions "
                                                "(drive(part) turns one; minifig(arms=[...]) raises the arms)",
                                           turn=[dict(part=r_["part"], about=r_["about"],
                                                      **({"on_a_friction_pin": True} if r_.get("on_a_friction_pin") else {}))
                                                 for r_ in figs_s[:16]] +
                                                [dict(part=m_["drive"]["part"], about=m_["drive"]["about"]) for m_ in figs_m[:8]])
    out["degrees_of_freedom"] = dof
    if diffs:
        out["differentials"] = [{k_: v_ for k_, v_ in d_.items() if not k_.startswith("_")} for d_ in diffs[:6]]
    if hurried:
        out["note"] = (f"a large model: {hurried} of the motions are described from their speeds at the pose as "
                       f"built only (a piston at its dead point shows as still there) - drive() follows any of them")
    out["motions"] = motions[:limit]
    if len(motions) > limit:
        out["more_motions"] = len(motions) - limit
    if singles:
        out["turns_freely"] = singles[:limit]
    if swivels:
        rows_ = sorted(swivels.values(), key=lambda r_: -r_["n"])
        for r_ in rows_:
            if r_["ways"] == 3:
                r_.pop("ways")
            else:
                r_["turns"] = f"{r_.pop('ways')} ways about the ball's centre (something else holds the rest)"
        out["swivels_on_a_ball"] = dict(
            what="each turns about the centre of its ball: drive(part, by=degrees, axis=[x, y, z]) turns it about "
                 "any axis through it ([0, 1, 0]: to the side, a level axis: nodding or tilting), travel(part, "
                 "axis=...) says how far it goes each way before its neck meets the socket's rim or it runs into "
                 "something. `gravity_nmm`: the most its weight turns it about a level axis; in a friction "
                 "socket it stays where it is put",
            parts=rows_[:limit])
    if mech.loose_slides:
        from .slide import SHAFT_PROBE, shaft_says, table_gap, tilt_out
        rows_ = []
        boxes_ = {}
        for movers, dirn, free, drv in mech.loose_slides[:12]:
            ks = sorted(k for b in movers for k in mech.all_parts(b))
            # down, the table stops it: an axle upright in a plate on the table stands on its end (round 38)
            if any(float(sg * np.asarray(dirn, float)[1]) > 1e-6 for sg in free):
                if not boxes_:
                    from .sturdy import _parts
                    sol_, _, _, lo_, hi_ = _parts(insts, mech.scope)
                    boxes_.update(floor=float(hi_[sol_, 1].max()) if sol_.any() else 0.0, hi=hi_)
                low_ = float(boxes_["hi"][ks, 1].max())
                free = [sg for sg in free if (table_gap(boxes_["floor"], low_, sg * np.asarray(dirn, float)) or
                                              math.inf) > SHAFT_PROBE[-1]]
                if not free:
                    continue
            # what its weight does along the free way: friction alone holds a smooth shaft (round 38: a flower's
            # stem "could slide out" - upward, its weight keeping it in)
            t_ = min(tilt_out(sg * np.asarray(dirn, float)) for sg in free)
            fric_ = bool(getattr(drv.get("rel"), "fric", False))
            rows_.append(dict(parts=[owners[k] for k in ks[:8]], n=len(ks), what=_what(s, mech.scope, insts, ks),
                              along=_r(dirn, 3), free="both ways" if len(free) == 2 else
                              ("toward " + str(_r(dirn * free[0], 0))), tilt_deg=round(t_, 1),
                              weight=shaft_says(t_) + (" - unless the friction joint it sits in grips it (how much "
                                                       "brickcad does not know)" if fric_ and t_ <= 90.0 else "")))
        if rows_:
            out["can_slide_out"] = dict(what="nothing stops these within a stud's length along their shaft: add a "
                                             "bush, a stop or a neighbour. `weight`: what their weight does, friction "
                                             "(0.4) alone holding them; `tilt_deg`: how far the model is tilted first",
                                        shafts=rows_)
    if getattr(mech, "end_play", None):
        # (a row shows six of a shaft's parts, its gears first: review() asks the rows for the geared shafts,
        # and a gear that was the seventh part of its shaft was not seen - a crankshaft of nine parts)
        toothed_ = {k for m_ in getattr(mech, "meshes", None) or () for k in (m_.a, m_.b)}
        out["end_play"] = dict(
            what="shafts that can shift along their holes before something stops them (`stopped_within_ldu`, 3.5 "
                 "up to 20): what they drive has that much slack, and with 9 LDU and more a gear on one can leave "
                 "its mesh - move a bush or a gear up against the frame",
            shafts=[dict(parts=[owners[k] for k in sorted(ks, key=lambda k_: (k_ not in toothed_, k_))[:6]], n=len(ks),
                         what=_what(s, mech.scope, insts, ks), along=_r(u_, 3), stopped_within_ldu=far_)
                    for ks, u_, far_ in mech.end_play[:12]])
    if getattr(mech, "held_slides", None):
        out["held_between_faces"] = dict(
            what="each of these would slide as one along its line by its joints alone - axles in round holes are "
                 "all that joins it to what it stands against - and it stands against that at once, both ways "
                 "(`stands_against`: a part of it and the part in its way, one pair for each way): taken not to "
                 "slide, and what would turn as it slid is held with it. Faces hold it, no connector: a pin or a "
                 "beam across the two makes them one piece",
            n=len(mech.held_slides),
            slides=[dict(parts=[owners[k] for k in h["parts"][:6]], n=len(h["parts"]),
                         what=_what(s, mech.scope, insts, h["parts"]), along=_r(h["along"], 3),
                         stands_against=[[owners[a_], owners[b_]] for a_, b_ in h["against"]],
                         **({"would_turn_with_it": [owners[k] for k in h["turns"][:6]]} if h["turns"] else {}))
                    for h in mech.held_slides[:8]])
    # two large rigid parts of the model joined on one line and by nothing else: a chassis in two halves that
    # fold about it. (Each half carrying mechanisms, the line was a "motion" like any other, and nothing said
    # the model was not rigid: a crane's chassis, 85 parts and 65, hung together on two pins of one line
    # through the whole design, its cab and its tool box on one pin each.) Not where something else ties the
    # two - an actuator, a steering link, a gear train: that is a joint with its drive.
    try:
        pairs_ = collections.Counter(frozenset((r_.a, r_.b)) for r_ in mech.rels)
        nb_ = collections.defaultdict(set)
        for r_ in mech.rels:
            nb_[r_.a].add((r_.b, id(r_)))
            nb_[r_.b].add((r_.a, id(r_)))
        for _, a_, b_ in mech.mesh_bodies:
            nb_[a_].add((b_, 0))
            nb_[b_].add((a_, 0))
        for sc_ in mech.screws:
            nb_[sc_.a].add((sc_.b, 0))
            nb_[sc_.b].add((sc_.a, 0))

        def tied_otherwise(r_):
            seen_, todo_ = {r_.a}, [r_.a]
            while todo_:
                x_ = todo_.pop()
                for y_, e_ in nb_[x_]:
                    if e_ == id(r_) or y_ in seen_:
                        continue
                    if y_ == r_.b:
                        return True
                    seen_.add(y_)
                    todo_.append(y_)
            return False
        rows1 = []
        for r_ in mech.rels:
            if r_.kind not in ("rev", "cyl") or pairs_[frozenset((r_.a, r_.b))] != 1:
                continue
            n_ = [len(mech.all_parts(r_.a)), len(mech.all_parts(r_.b))]
            if min(n_) < 12 or any("turntable" in s.an.title_of(insts[k_], mech.scope).lower() for k_ in (r_.pa, r_.pb)):
                continue
            if tied_otherwise(r_):
                continue
            rows1.append(dict(between=[owners[r_.pa], owners[r_.pb]], parts_either_side=n_,
                              at=_r(r_.p, 1), about=_r(r_.u, 3)))
        if rows1:
            out["large_bodies_on_one_line"] = rows1[:6]
    except Exception:
        pass
    if getattr(mech, "followers", None):
        out["slides_between_stops"] = dict(
            what="shafts with room to slide along their holes and a stop either way: a piston on a cam, a bolt, "
                 "a push rod. Not a motion of their own - they go where they are pushed and fall back by their "
                 "weight: drive(what pushes it, push=True) follows them (`pushed` in its reply)",
            shafts=[dict(parts=[owners[k] for k in f_["parts"][:6]], n=len(f_["parts"]),
                         what=_what(s, mech.scope, insts, f_["parts"]), along=_r(f_["u"], 3),
                         room_ldu=[round(f_["lo"], 1), round(f_["hi"], 1)]) for f_ in mech.followers[:24]])
    idle = sum(len(g.idle) for g in groups)
    # (... and those of bodies that stand in no group since what stood between faces was held: see _settle)
    idle += sum(1 for b_, g0_ in getattr(mech, "before_held", {}).items() if b_ in g0_.idle)
    if idle:
        out["idle_spins_ignored"] = idle
    meshes = []
    said_ = {}
    for m in mech.meshes:
        ba, bb = mech.body_of(m.a), mech.body_of(m.b)
        row = dict(a=owners[m.a], b=owners[m.b], kind="chain or tread" if m.how == "belt" else m.how,
                   teeth=[("worm" if m.kind == "worm" else m.na),
                          ("rack" if m.kind == "rack" or (m.kind == "worm" and m.nb_dir is not None) else m.nb)])
        if m.label:
            # a rubber belt noted in the model: no teeth, the ratio is that of where it lies on the two wheels
            row = dict(a=owners[m.a], b=owners[m.b], kind="belt (crossed)" if m.across else "belt", belt=m.label,
                       radii_ldu=[round(m.ra, 1), round(m.rb, 1)],
                       ratio=f"{owners[m.b]} makes {m.ra / m.rb:.3g} turns for one of {owners[m.a]}")
        if m.how == "worm":
            # which way the thread runs is read off the part's shape, and decides which way the gear goes
            row["thread"] = ("right-handed" if m.lead > 0 else "left-handed") + \
                (f", {m.na} starts" if m.na > 1 else "") + \
                (f": one turn moves the rack {abs(m.lead):.3g} LDU along its length - and the worm holds it there"
                 if m.nb_dir is not None else
                 f": one turn moves the gear {'one tooth' if m.na == 1 else str(m.na) + ' teeth'}")
        if ba == bb:
            row["jammed"] = "both are on the same rigid body: they cannot turn against each other"
        elif ba not in moving_bodies and bb not in moving_bodies:
            row["still"] = "neither can turn as the model stands"
            held_ = _still_mesh_why(mech, owners, m, said_)
            if held_:
                row["held_by"] = held_
        if m.how == "parallel" and m.ra and m.rb:
            # how far the two axles stand from where the teeth want them (a diagonal pair of holes is rarely
            # exact: 16 and 20 teeth across 2 studs and 1 are 0.28 LDU close, and run)
            dv = np.asarray(m.ob, float) - np.asarray(m.oa, float)
            ua_ = np.asarray(m.ua, float) / max(float(np.linalg.norm(m.ua)), 1e-9)
            off_ = float(np.linalg.norm(dv - ua_ * float(dv @ ua_))) - (m.ra + m.rb)
            if abs(off_) >= 0.1:
                row["axles"] = (f"{abs(off_):.2f} LDU {'closer than' if off_ < 0 else 'further apart than'} the teeth want" +
                                (": tight - it runs, stiffly if the frame does not give" if off_ <= -0.45 else
                                 ": it runs" if off_ < 0.35 else ": loose - more backlash, and under load the teeth can skip"))
        if m.how == "crossed" and max(abs(m.deva), abs(m.devb)) >= 1.0:
            # how far each stands from where its pitch circle touches the other's (official models: 0, rarely 1)
            row["depth"] = "; ".join(
                f"{owners[k]} sits {abs(d):.1f} LDU {'nearer to' if d < 0 else 'further from'} the other gear's axle "
                f"than a clean mesh has it" + (": the teeth run that much too deep" if d <= -1.5 else
                                               ": the teeth barely reach" if d >= 1.5 else "")
                for k, d in ((m.a, m.deva), (m.b, m.devb)) if abs(d) >= 1.0)
        ph = _phase(m, insts, mech)
        if ph is not None:
            # as drawn, do the teeth go between each other? (a real gear cannot sit tooth on tooth)
            worm = m.how == "worm"
            if abs(ph["off"]) <= PHASE_OK:
                row["teeth_as_drawn"] = "in the thread's groove" if worm else "between each other"
            else:
                row["teeth_as_drawn"] = (("tooth on the thread's crest" if worm else "tooth on tooth") if abs(ph["off"]) >= 0.35
                                         else f"{abs(ph['off']):.2f} of a tooth off")
                if ph.get("turn_b") is None:
                    row["to_mesh"] = (f"turn {owners[m.a]} by {ph['turn_a']:g} deg about its own axle, or shift the "
                                      f"rack {owners[m.b]} by {ph['slide_b']:g} LDU along {_r(ph['along_b'], 2)} - "
                                      f"mesh_teeth() turns the gear; built for real, the gear or the rack sits that "
                                      f"far from this drawing, with everything on it")
                else:
                    row["to_mesh"] = (f"turn {owners[m.a]} by {ph['turn_a']:g} deg or {owners[m.b]} by {ph['turn_b']:g} "
                                      f"deg about its own axle - mesh_teeth() does it; built for real, one of the two "
                                      f"shafts sits that far round from this drawing, with everything on it")
        meshes.append(row)
    out["gear_meshes"] = meshes
    try:
        from . import strings as _strings
        strs_ = _strings.describe(s, model)
        if strs_:
            out["strings"] = strs_
            # what winds each: the crank its drum is geared to, or the drum's own shaft when nothing is - and
            # which way round (a positive `by` or a negative one: read off the drum's speed for that driver)
            body_ = lambda pid: mech.body_of(_index(owners, pid)) if _index(owners, pid) is not None else None
            geo_ = {n_: G_ for n_, G_, _ in _strings.geometries(s, mech, insts, owners, model) if G_ is not None}

            def rate_of(part_, name_):
                # how fast the drum turns on its own shaft for a turn of part_ (None: not worked out)
                try:
                    from .kinematics import LC
                    G_ = geo_[name_]
                    D_ = G_["drum"]
                    a_ = body_(part_)
                    g_ = mech.group_of(a_)
                    oth_ = lambda d_: d_["b"] if d_["a"] == a_ else d_["a"]
                    cs_ = sorted([d_ for d_ in g_.drivers() if a_ in (d_["a"], d_["b"]) and d_["mode"] == "turn"],
                                 key=lambda d_: oth_(d_) not in mech.grounds)
                    V_, _ = g_.velocity({}, dict(cs_[0], a=a_, b=oth_(cs_[0])), ())
                    om_ = lambda b_: (np.asarray(V_[g_.col[b_]:g_.col[b_] + 3], float) / LC) if b_ in g_.col else np.zeros(3)
                    return float((om_(D_["body"]) - om_(D_["carrier"])) @ D_["u"]) * G_["winds"]
                except Exception:
                    return None

            def way_(part_, name_):
                rate_ = rate_of(part_, name_)
                if rate_ is None or abs(rate_) < 1e-9:
                    return ""
                return (f": a {'positive' if rate_ > 0 else 'negative'} `by` winds it in, "
                        f"{abs(rate_) * geo_[name_]['drum']['r'] * 2 * math.pi:.1f} LDU of string for a turn of {part_}")
            for st_ in strs_:
                if not st_.get("per_turn_of_the_drum_ldu"):
                    continue
                bd_ = body_(st_["wound_on"])
                for row_ in out.get("turns_freely", []):
                    if bd_ is not None and body_(row_["part"]) == bd_:
                        row_["winds_the_string"] = st_["name"]
                        st_["wound_by"] = (f"drive('{row_['part']}'){way_(row_['part'], st_['name'])}. Nothing is "
                                           f"geared to the drum, so what the string carries turns it back when it "
                                           f"is let go")
                for mo_ in out.get("motions", []):
                    ids_ = {p_ for r_ in mo_.get("moves", []) for p_ in r_.get("parts", [])}
                    if st_["wound_on"] in ids_ or any(body_(p_) == bd_ for p_ in list(ids_)[:40]):
                        r_w = rate_of(mo_["drive"]["part"], st_["name"])
                        if r_w is not None and abs(r_w) < 1e-9:
                            # (it carries the drum round and winds nothing: a crane's turntable - the hoist was
                            # said to be wound by the slewing drive, the crank on the drum's own axle unnamed;
                            # a harbour's crane, round 33)
                            continue
                        st_["wound_by"] = (f"drive('{mo_['drive']['part']}'), through its gears"
                                           f"{way_(mo_['drive']['part'], st_['name'])}")
                        break
                st_.pop("a_positive_turn_of_the_drum", None) if st_.get("wound_by") else None
            # what slides on its rails by a string is meant to: said where the loose shafts are listed
            for st_ in strs_:
                if st_.get("slides_on") and st_.get("holds"):
                    for key_ in ("can_slide_out", "end_play"):
                        for row_ in (out.get(key_) or {}).get("shafts", []):
                            if st_["holds"] in row_.get("parts", []) or body_(st_["holds"]) in {body_(p_) for p_ in row_.get("parts", [])[:8]}:
                                row_["on_the_string"] = st_["name"]
    except Exception:
        pass
    try:
        weak_ = _shaft_support(s, mech, insts, owners)
    except Exception:
        weak_ = []
    if weak_:
        out["shafts_in_one_hole"] = dict(
            what="gear shafts whose bearings reach over less than a stud and a half of the shaft (one hole): the "
                 "shaft can tilt in it, and under load its gear leans out of mesh - run the axle through a second "
                 "hole a stud or more along (a beam on the other side of the gear is best)",
            shafts=weak_[:12])
    if mech.screws or mech.screws_stuck:
        rows_ = []
        for sc in list(mech.screws) + list(mech.screws_stuck):
            row = dict(input=owners[sc.pa], body=owners[sc.pc], piston=owners[sc.pb], ldu_per_turn=abs(sc.lead))
            if owners[sc.pa] == owners[sc.pb] == owners[sc.pc]:
                row = dict(actuator=owners[sc.pa], one_part="its input, body and piston are one part in the file: "
                                                             f"drive('{owners[sc.pa]}') turns the input",
                           ldu_per_turn=abs(sc.lead))
            if sc.out is not None:
                row.update(out_now_ldu=round(sc.out[0], 1), stroke_ldu=round(sc.out[1], 1),
                           turns_to_full_out=round((sc.out[1] - sc.out[0]) / abs(sc.lead), 1),
                           turns_to_full_in=round(sc.out[0] / abs(sc.lead), 1))
            if any(sc is x for x in mech.screws_stuck):
                row["cannot_turn"] = "its input is fixed to its own body or piston"
            else:
                why = _screw_stuck(mech, owners, sc)
                if why:
                    row["cannot_turn"] = why
            rows_.append(row)
        out["actuators"] = dict(
            what="linear actuators: turning the input sends the piston out or in by the screw's lead (about; from "
                 "builders' counts of turns per stroke, thread taken as right-handed), and nothing pushes it back - "
                 "what the piston carries stays where the input leaves it. drive() the input, or what is geared to it.",
            actuators=rows_[:12])
    if mech.near:
        out["nearly_meshing"] = [dict(a=owners[a], b=owners[b], off=w.replace("{a}", owners[a]).replace("{b}", owners[b]))
                                 for a, b, w in mech.near[:20]]
    if getattr(mech, "held_by_faces", None):
        out["held_by_faces"] = dict(
            what="each hangs on one pin or axle and would swing on it by its joints alone - but the parts round it "
                 "are in its way at once, both ways (within 5 degrees). It is taken not to turn on that pin against "
                 "what holds it (`against`), as in the hand; what it hangs on turns in it as before. Once what is "
                 "in the way has been moved off (a drive with apply=True, or an edit), it swings",
            n=len(mech.held_by_faces),
            parts=[dict(parts=[owners[k] for k in h["parts"][:6]], n=len(h["parts"]),
                        what=_what(s, mech.scope, insts, sorted(h["parts"])), hangs_on=h["hangs_on"],
                        against=h["against"], in_the_way=h["in_the_way"]) for h in mech.held_by_faces[:12]])
    if getattr(mech, "racks_on_faces", None):
        out["racks_on_faces"] = dict(
            what="each rack is in mesh, and by its joints alone it could lift, roll or yaw as well as slide (a "
                 "steering rack with a link on a ball at either end) - but the faces behind it and beside it are "
                 "in its way within 2 LDU (`in_the_way`). It is taken to slide along its length (`along`) against "
                 "what holds it (`against`), as in the hand. No joint says so: where the faces end, so does its "
                 "guide",
            n=len(mech.racks_on_faces),
            racks=[dict(rack=owners[h["rack"]], pinion=owners[h["pinion"]],
                        parts=[owners[k] for k in h["parts"][:6]], n=len(h["parts"]),
                        what=_what(s, mech.scope, insts, sorted(h["parts"])), along=h["along"],
                        against=h["against"], in_the_way=h["in_the_way"]) for h in mech.racks_on_faces[:12]])
    if getattr(mech, "sleeves", None):
        part_ = lambda k: base_name(insts[k].part).removesuffix(".dat")
        out["slides_in_a_sleeve"] = dict(
            what="a square bar in a square sleeve - an outrigger's rack in its housing, the sections of a crane's arm "
                 "or of a ladder - is a slider: it runs along its sleeve and cannot turn in it. It stays where it is "
                 "put unless a motion needs it to slide (a pinion on its rack), or drive(bar, slide=True) asks",
            n=len(mech.sleeves),
            pairs=[dict(bar=owners[a_], sleeve=owners[b_], parts=[part_(a_), part_(b_)],
                        **({"nothing_stops_it_toward": getattr(mech, "sleeve_play", {})[(a_, b_)]}
                           if (a_, b_) in getattr(mech, "sleeve_play", {}) else {}))
                   for a_, b_ in mech.sleeves[:12]])
    off_ = [c for c in rep.collisions if c.kind == "collision" and (c.note or "").startswith("a shaft drawn off its hole")]
    if off_:
        out["drawn_off_their_holes"] = dict(
            what="an axle or pin that runs through a hole of another part beside the hole's line - further off "
                 "than a joint allows: no joint is made there, so what should turn on that shaft is loose of it. A "
                 "motion that needs the joint is not found, or ends at once on these very parts. Drawn off (a "
                 "file made by hand): put one of the two on the other - `off_ldu` says by how much - and ask again",
            n=len(off_),
            pairs=[dict(parts=[owners[c.a], owners[c.b]], off_ldu=float(c.err)) for c in
                   sorted(off_, key=lambda c_: -float(c_.err))[:12]])
    if getattr(mech, "telescopes", None):
        part_ = lambda k: base_name(insts[k].part).removesuffix(".dat")
        out["telescopic_shafts"] = dict(
            what="an axle in a sliding axle hole (77590, the ball of the 8 mm CV joint) slides in it and turns with "
                 "it: a drive shaft that changes its length as what it drives moves. `can_go_ldu`: how far the axle "
                 "can still go from where it is drawn - in, to the hole's closed end; out, to where %g LDU of it are "
                 "left in the hole. A motion that needs more ends there" % TELESCOPE_IN,
            n=len(mech.telescopes),
            shafts=[dict(axle=owners[a_], sleeve=owners[b_], parts=[part_(a_), part_(b_)],
                         can_go_ldu=dict(further_in=round(float(rm_[0]), 1), further_out=round(float(rm_[1]), 1)),
                         **({"nothing_stops_it_toward": getattr(mech, "sleeve_play", {})[(a_, b_)]}
                            if (a_, b_) in getattr(mech, "sleeve_play", {}) else {}))
                    for a_, b_, rm_ in mech.telescopes[:12]])
    if getattr(mech, "selectors", None):
        from . import shifting as _shifting
        out["driving_rings"] = dict(
            what="a driving ring turns with its shaft and slides along it; the gears beside it turn free on the "
                 "shaft until the ring's teeth are in one of them - that gear then turns with the shaft. Everything "
                 "in this reply is for the rings as they stand (`stands`): as drawn, or as shift(ring, toward) "
                 "noted. gear_ratios(input, output) goes through every position of every ring",
            n=len(mech.selectors), rings=_shifting.rows(s, mech, insts, owners)[:24])
        # two rings in gears of different ratios hold their shafts against each other: nothing turns
        stuck_ = [owners[st_["ring"]] for st_ in mech.selectors
                  if st_.get("engaged") and _shifting.stands_still(mech, mech.body_of(st_["ring"]))]
        if len(stuck_) > 1:
            out["driving_rings"]["locked"] = dict(
                rings=stuck_, what="these rings stand in gears at once and their shafts cannot turn: two ratios "
                                   "held together lock a gearbox. Put all but one back into the middle "
                                   "(shift(ring)); gear_ratios() shows which combinations lock")
    off_ = [j for j in rep.joints if j.kind == "ball" and joint_moves(j) and not joint_holds(j)]
    if off_:
        out["balls_drawn_off"] = dict(
            what="these balls are drawn a little out of the middle of their sockets - the pose of a linkage "
                 "drawn by eye. Each is taken as the joint it is meant to be, so that the linkage moves; check() "
                 "says it does not hold as drawn, and snap_part() puts one right",
            n=len(off_), joints=[dict(a=owners[j.a], b=owners[j.b], off_ldu=round(float(j.err), 1))
                                 for j in sorted(off_, key=lambda j: -j.err)[:12]])
    if getattr(mech, "steps_failed", None):
        out["not_looked_at"] = dict(
            what="these steps of the analysis failed on this model and what they find is missing from this "
                 "reply (a fault of the tool, not of the model)",
            steps=[dict(step=a_, error=b_) for a_, b_ in mech.steps_failed])
    if getattr(mech, "sits_on", None):
        out["carried_along"] = dict(
            what="single parts joined to nothing that sit on one body, its faces round them (a fit the part data does "
                 "not describe, or a part laid on and never joined): each is taken to go with that body. No joint "
                 "holds them - check() lists them as loose",
            n=len(mech.sits_on),
            parts=[dict(part=owners[k_], on=owners[on_]) for k_, on_ in mech.sits_on[:12]])
    if floating:
        out["not_attached"] = floating[:10]
    if len(mech.grounds) > 1 or _unjoined_but_tied(mech, insts, rep, owners):
        try:
            loose = _lies_loose(s, mech, insts, owners, rep)
        except Exception:
            loose = []
        # (what hangs on a string does not lie loose: `strings` says where it hangs)
        hung_ = {p_ for st_ in out.get("strings", []) for p_ in st_.get("load", [])}
        loose = [r_ for r_ in loose if not (set(r_.get("parts", [])) & hung_)]
        if loose:
            out["lies_loose"] = dict(what="assemblies joined to nothing, and how the faces round each hold it: found "
                                          "by shifting each and seeing what it meets (a drawer or a sliding door "
                                          "shows as a slider with its travel; no joint holds it)", pieces=loose)
    if len(mech.grounds) > 1:
        out["assemblies"] = dict(n=len(mech.grounds), what="the model is several assemblies not joined to each "
                                 "other; each is looked at against its own largest rigid body")
        n_hung = sum(1 for st_ in out.get("strings", []) if st_.get("load"))
        if n_hung:
            out["assemblies"]["on_strings"] = n_hung        # (of them: what hangs on a string, as it should)
    if getattr(mech, "centred", None):
        out["read_as_on_their_shafts"] = dict(
            parts=[owners[k] for k in mech.centred[:12]],
            what="gears drawn a little off the line their shaft turns about (a step of the grid: up to 2.3 LDU). "
                 "They are taken as on it - the ratios are those of the gears as meant. check() lists each such "
                 "joint as misaligned with how far off; snap_part(part) puts it right in a model of your own")
    if mech.assumed:
        out["assumed"] = dict(parts=[owners[k] for k in mech.assumed[:12]],
                              what="nothing holds these gears' shafts: they are taken to turn in place. In a real "
                                   "model each needs holes to turn in.")
    if mech.not_simulated:
        out["not_simulated"] = f"{len(mech.not_simulated)} tread or chain contacts: treads and chains do not drive anything here"
    return out


def _bare_loop(g, tw) -> str | None:
    """A motion that is nothing but beams on pin joints with parallel axes - a parallelogram, a four-bar: said
    in a word, because it is as often a frame nobody braced as a linkage somebody meant."""
    movers = {b for b in g.bodies if float(np.abs(np.asarray(tw[b][0])).max()) > 1e-9 or float(np.abs(np.asarray(tw[b][1])).max()) > 1e-9}
    if not 2 <= len(movers) <= 6:
        return None
    if any(a in movers or b in movers for _, a, b in g.meshes):
        return None
    rels = [r for r in g.rels if r.a in movers or r.b in movers]
    if len(rels) != len(movers) + 1 or any(r.kind != "rev" or r.u is None for r in rels):
        return None
    u0 = rels[0].u
    if any(abs(abs(float(r.u @ u0)) - 1.0) > 1e-3 for r in rels):
        return None
    n = len(rels)
    return (f"{'a four-bar' if n == 4 else f'a loop of {n} links'} on {n} pin joints with parallel axes and nothing else: "
            f"if this is meant to be a rigid frame it is not braced (it racks like a parallelogram) - a diagonal "
            f"beam, or a second pin at one corner, fixes it; if it is a linkage, this is its motion")


def _slides(mech, owners, g, frames, summ, least=0.5) -> dict:
    """A body that slides in something that is itself carried about - a horse's pole in a turning platform, a
    piston in a swinging cylinder: seen from the ground it "moves", and how far it has slid in its guide is
    what was asked. Per body: the part it slides against, the way, the travel over the sweep and where it
    ends. Only where the guide moves too (against a guide that stands still the body's own row says it)."""
    from .kinematics import upright
    out = {}
    still = lambda b: b not in summ or summ[b]["kind"] == "still"
    # What the motion holds, it does not slide in: a shaft held along its hole for not being needed there, the
    # piston of an actuator nobody turns. (Each pose is pulled back onto its joints, and that pull does not
    # know of such a hold: after 24 degrees a pose stood two or three hundredths of an LDU along it, and a
    # short look along a motion listed that as a slide - 21 of them in one motion of a crane.)
    held = {id(lk[1]) for lk in g.locks if lk[0] == "slide"}
    for r in g.rels:
        if r.kind not in ("cyl", "pri") or r.u is None or still(r.a) or still(r.b) or id(r) in held:
            continue
        u = upright(r.u)
        vals = []
        for _, T, _ in frames:
            (Ra, ta), (Rb, tb) = g._pose(T, r.a), g._pose(T, r.b)
            vals.append(float(((Ra @ r.p + ta) - (Rb @ r.p + tb)) @ (Rb @ u)))
        lo, hi = min(vals), max(vals)
        if hi - lo < least:
            continue
        # told on the row of the smaller of the two: the slider, in its guide - an actuator's piston in its
        # body whatever hangs on it, and counted outward
        na, nb = len(mech.all_parts(r.a)), len(mech.all_parts(r.b))
        slider, guide, sg = (r.a, r.b, 1.0) if na <= nb else (r.b, r.a, -1.0)
        sc = next((x for x in g.screws if x.rel is r), None)
        if sc is not None:
            slider, guide = (r.a, r.b) if r.a == sc.b else (r.b, r.a)
            sg = (1.0 if slider == r.a else -1.0) * (1.0 if float(u @ sc.u) > 0 else -1.0)
            u = sc.u
        ks = sorted(mech.all_parts(guide))
        via = r.pb if mech.body_of(r.pb) == guide else r.pa if mech.body_of(r.pa) == guide else (ks[0] if ks else None)
        lo_, hi_ = sorted((sg * lo, sg * hi))
        row = dict(against=owners[via] if via is not None else None, along=_r(u, 3), between=[round(lo_, 1), round(hi_, 1)],
                   travel=round(hi - lo, 1), ends_at=round(sg * vals[-1], 1))
        if sc is not None and sc.out is not None:
            row["piston_out_ldu"] = [round(sc.out[0], 1), round(sc.out[0] + sg * vals[-1], 1)]
            row["of_stroke_ldu"] = round(sc.out[1], 1)
        if slider not in out or row["travel"] > out[slider]["travel"]:
            out[slider] = row
    return out


def _rows(s, mech, insts, owners, g, summ, mode, first=None, frames=None, least=0.5):
    """What each moving body did over a sweep, as rows for the agent."""
    rows = []
    slides = _slides(mech, owners, g, frames, summ, least) if frames else {}
    per = "per_turn" if mode == "turn" else "per_ldu"
    kq = TURN if mode == "turn" else 1.0
    even = lambda d: abs(d["rate_hi"] - d["rate_lo"]) <= 2e-3 * max(abs(d["rate_hi"]), abs(d["rate_lo"]), 1e-9)
    for b in g.bodies:
        d = summ.get(b)
        if d is None or d["kind"] == "still":
            continue
        row = _body_row(s, mech, insts, owners, b)
        if d["kind"] == "turns":
            row.update(does="turns", about=_r(d["axis"], 3), through=_r(d["point"], 1),
                       turned=round(math.degrees(d["end"]), 1))
            if even(d):
                if mode == "turn":
                    row["turns_per_turn"] = round(d["rate0"], 4)
                    fr = _ratio(d["rate0"])
                    if fr:
                        row["ratio"] = fr
                else:
                    row["degrees_per_ldu"] = round(math.degrees(d["rate0"]), 3)
            else:
                row["does"] = "swings"
                row["between"] = [round(math.degrees(d["lo"]), 1), round(math.degrees(d["hi"]), 1)]
        elif d["kind"] == "slides":
            row.update(does="slides", along=_r(d["along"], 3), moved=round(d["end"], 2),
                       between=[round(d["lo"], 2), round(d["hi"], 2)])
            if even(d):
                row[f"ldu_{per}"] = round(d["rate0"] * kq, 3)
        else:
            row.update(does="moves", centre_moved=round(d["moved"], 1), turned=round(d["turned"], 1))
            if d.get("spin_axis") is not None:
                # it turns about a fixed direction as it goes: the whole angle, and the rate when it is a gear's
                conv = (lambda v: round(math.degrees(v), 1)) if mode == "turn" else (lambda v: round(math.degrees(v), 1))
                row.update(turned=conv(d["spun"]), about=_r(d["spin_axis"], 3))
                if mode == "turn" and abs(d["spin_rate_hi"] - d["spin_rate_lo"]) <= 1e-4 * max(1.0, abs(d["spin_rate_hi"])):
                    row["turns_per_turn"] = round(d["spin_rate_hi"], 4)
                    fr = _ratio(d["spin_rate_hi"])
                    if fr:
                        row["ratio"] = fr
                    row["while"] = "its centre is carried round"
                elif abs(d["spin_hi"] - d["spin_lo"]) > abs(d["spun"]) + 1e-6:
                    row["between"] = [conv(d["spin_lo"]), conv(d["spin_hi"])]
        if b in slides:
            row["slides_in"] = slides[b]
        rows.append(row)
    rows.sort(key=lambda r_: (first is not None and first not in r_["parts"], -r_["n"]))
    return rows


def _friction(s, mech, insts, rel) -> bool:
    """Is a joint made with a friction pin (it stays where it is put under a light load)?"""
    for k in tuple(rel.via) + (rel.pa, rel.pb):
        if k is not None and k >= 0 and "friction" in s.an.title_of(insts[k], mech.scope).lower() \
                and "without friction" not in s.an.title_of(insts[k], mech.scope).lower():
            return True
    return False


FRICTION = 0.4      # plastic on plastic, to tell a slider that will jam from one that will run


def _transmission(mech, g, frames, summ, owners, driver, shown) -> list:
    """How well each link of a motion passes its push on. A link held at two joints pushes along the line
    between them. On a slider, the part of the push across the slide presses it against its guides: with
    friction it jams when   friction x tan(angle off the slide) x (1 + 2 x overhang / guide length) >= 1
    (overhang: how far beyond its nearer guide the push comes in). On a lever, a push nearly in line with the
    lever's arm turns it hardly at all (a dead point). Only what is poor is reported."""
    out = []
    if len(frames) < 2:
        return out
    pose = lambda T, b: T.get(b, (np.eye(3), np.zeros(3)))
    at = lambda T, b, p: pose(T, b)[0] @ p + pose(T, b)[1]
    pivots = collections.defaultdict(list)                  # body -> [(other body, rel)]
    for r in g.rels:
        if r.kind in ("rev", "cyl", "ball", "cv"):
            pivots[r.a].append((r.b, r)); pivots[r.b].append((r.a, r))
    geared = {b for _, x, y in g.meshes for b in (x, y)}
    # which way the push runs: outward from the driver, joint by joint and mesh by mesh
    far_ = {driver: 0}
    todo = collections.deque([driver])
    nbrs = collections.defaultdict(set)
    for r in g.rels:
        nbrs[r.a].add(r.b); nbrs[r.b].add(r.a)
    for _, x, y in g.meshes:
        nbrs[x].add(y); nbrs[y].add(x)
    for sc in g.screws:
        nbrs[sc.a].add(sc.b); nbrs[sc.b].add(sc.a)
    while todo:
        x = todo.popleft()
        for y in nbrs[x]:
            if y in g.col and y not in far_:
                far_[y] = far_[x] + 1
                todo.append(y)
    pick = frames[:: max(1, len(frames) // 60)]
    for link in g.bodies:
        if link == driver or link in geared or summ.get(link, {}).get("kind") in (None, "still", "slides"):
            continue
        ends = {}
        for o, r in pivots[link]:
            ends.setdefault(tuple(np.round(r.p, 1)), (o, r))
        if len(ends) != 2:
            continue
        (o1, r1), (o2, r2) = ends.values()
        for (o, r), (o_in, rr) in (((o1, r1), (o2, r2)), ((o2, r2), (o1, r1))):
            kind = summ.get(o, {}).get("kind")
            if o == driver or o not in g.col or kind not in ("slides", "turns"):
                continue
            if far_.get(o, 99) <= far_.get(o_in, -1 if o_in not in g.col else 99):
                continue                                    # it is pushed from that end, not pushing it
            if far_.get(link, 99) > far_.get(o, 99):
                continue                                    # the push reaches it through that body: it is the one pushed
            sl_, so_ = summ.get(link, {}), summ.get(o, {})
            if kind == "turns" and sl_.get("kind") == "turns" and abs(sl_["end"] - so_["end"]) < 1e-6 + 1e-3 * abs(so_["end"]) \
                    and abs(abs(float(np.asarray(sl_["axis"]) @ np.asarray(so_["axis"]))) - 1.0) < 1e-6 \
                    and float(np.linalg.norm(np.cross(np.asarray(sl_["point"]) - np.asarray(so_["point"]), np.asarray(so_["axis"])))) < 1.0:
                continue                                    # the two turn as one about one line: nothing is pushed
            worst = None
            for q, T, _ in pick:
                p, far = at(T, link, r.p), at(T, link, rr.p)
                line = far - p
                if r.kind in ("rev", "cyl") and rr.kind in ("rev", "cyl") and r.u is not None and rr.u is not None:
                    # a link on two pins that lie parallel pushes across them: how far along the pins its two
                    # joints sit from each other (a rod beside its crank, the slider's block a stud further in) is
                    # no part of the push's direction. (A rod swinging 30 degrees was given as 51 off the slide,
                    # and 57 LDU long where its holes are 40 apart.)
                    Rl = pose(T, link)[0]
                    ua_, ub_ = Rl @ r.u, Rl @ rr.u
                    if abs(abs(float(ua_ @ ub_)) - 1.0) < 1e-3:
                        line = line - ua_ * float(line @ ua_)
                ln = float(np.linalg.norm(line))
                if ln < 1e-6:
                    continue
                line = line / ln
                if kind == "slides":
                    ax = summ[o]["along"]
                    c = min(1.0, abs(float(line @ ax)))
                    ang = math.degrees(math.acos(c))
                    guides = []
                    for gb, r2_ in pivots[o]:               # the holes it slides in stay with the body they are in
                        if r2_ is r or r2_.kind != "cyl" or abs(abs(float(r2_.u @ ax)) - 1) > 0.02:
                            continue
                        guides += [float((at(T, gb, r2_.p + r2_.u * s_) - p) @ ax) for s_ in r2_.span]
                    if not guides:
                        continue
                    lo_, hi_ = min(guides), max(guides)
                    span = max(hi_ - lo_, 8.0)
                    over = 0.0 if lo_ <= 0.0 <= hi_ else min(abs(lo_), abs(hi_))
                    jam = FRICTION * math.tan(math.radians(min(ang, 89.0))) * (1 + 2 * over / span)
                    if worst is None or jam > worst[0]:
                        worst = (jam, q, ang, over, span, ln)
                else:
                    ax, pt = summ[o]["axis"], summ[o]["point"]
                    arm = p - pt
                    arm = arm - ax * float(arm @ ax)
                    flat = line - ax * float(line @ ax)
                    na, nf = float(np.linalg.norm(arm)), float(np.linalg.norm(flat))
                    if na < 1.0 or nf < 1e-6:
                        continue
                    lever = abs(float(np.cross(arm / na, flat / nf) @ ax))      # 1: square on, 0: in line
                    if worst is None or lever < worst[0]:
                        worst = (lever, q, math.degrees(math.asin(min(1.0, lever))))
            if worst is None:
                continue
            lid, oid = owners[min(mech.body_parts[link])], owners[min(mech.body_parts[o])]
            if kind == "slides" and worst[0] >= 0.5:
                out.append(dict(link=lid, pushes=oid, on="a slider", at=shown(worst[1]),
                                angle_off_the_slide=round(worst[2], 1), overhang_ldu=round(worst[3], 1),
                                guide_length_ldu=round(worst[4], 1), jam_factor=round(worst[0], 2),
                                verdict=("it jams: friction holds the slider against this push" if worst[0] >= 1.0 else
                                         "stiff: much of the push goes into the guides") +
                                        " - a longer link, guides further apart, or the push between the guides",
                                to_mend=_mend(worst[2], worst[3], worst[4], worst[5])))
            elif kind == "turns" and worst[0] < 0.35:
                out.append(dict(link=lid, pushes=oid, on="a lever", at=shown(worst[1]),
                                angle_to_the_arm=round(worst[2], 1),
                                verdict="nearly in line with the lever's arm here: hardly any turning effect, and "
                                        "it can flip either way (a dead point)"))
    return out[:8]


def _mend(ang, over, span, link, want=0.4) -> dict:
    """What would bring a slider's jam factor down to `want`, each change taken alone: guides that far apart,
    or the link that long (its angle off the slide that small), or the push between the guides."""
    t = FRICTION * math.tan(math.radians(min(ang, 89.0)))
    out = {}
    if over > 0.5:
        out["with_the_push_between_the_guides"] = round(t, 2)            # the factor it would then have
        if t < want:
            out["or_guides_at_least_ldu_apart"] = round(2 * over / (want / t - 1.0), 0)
    a_ok = math.degrees(math.atan(want / (FRICTION * (1 + 2 * over / span))))
    if 0.5 < a_ok < ang:
        out["or_link_at_least_ldu_long"] = round(link * math.sin(math.radians(ang)) / math.sin(math.radians(a_ok)), 0)
        out["its_angle_off_the_slide_then_deg"] = round(a_ok, 1)
    out["now"] = dict(link_ldu=round(link, 0), guides_ldu_apart=round(span, 0), push_beyond_the_guides_ldu=round(over, 0))
    return out


def _push(s, mech, insts, owners, rep, g, frames, body_k, shown, most=90):
    """Contacts that give way. Where a moving part runs into something that is itself free to turn or slide
    (a lever over a cam, a flap, a pawl, a hinged arm in the way), that thing is moved along its own freedom
    just far enough to clear - and falls back as far as it can when its weight pulls it back. What cannot
    give way stays a collision, for the stop that follows. Returns the frames with the pushed bodies' poses
    added, and what was pushed."""
    clash, of_body = _clasher(s, mech, insts, owners, rep, body_k)
    tables = {}
    return _push_on(mech, insts, owners, g, frames, body_k, shown, most, clash, of_body, tables)


def _shaft_support(s, mech, insts, owners) -> list:
    """Gear shafts held in one hole. An axle that turns in a single hole - a stud long, or the half stud of a
    thin beam - is free to tilt in it, and a gear on it leans away from the one it meshes with as soon as there
    is load. Per shaft with gears on it: over what length of the shaft its bearings reach, and how far the gear
    stands beyond them. Only the doubtful ones are returned (bearings reaching under a stud and a half)."""
    rows = []
    scope = mech.scope
    seen = set()
    for m in mech.meshes:
        for k in (m.a, m.b):
            b = mech.body_of(k)
            g = mech.gears.of(insts[k], scope)
            if b is None or b in seen or b in mech.grounds or g is None or g.kind != "gear":
                continue
            seen.add(b)
            ks = mech.all_parts(b)
            titles_ = [s.an.title_of(insts[x], scope).lower() for x in ks]
            if not any("technic axle" in t_ and "pin" not in t_ for t_ in titles_):
                continue                                    # a gear that turns on a fixed axle: the axle is its bearing
                                                            # (and an axle pin is made to sit in one hole)
            M = insts[k].m
            u = M[:3, :3] @ np.asarray(g.axis, float)
            u = u / max(float(np.linalg.norm(u)), 1e-9)
            o = M[:3, :3] @ np.asarray(g.center, float) + M[:3, 3]
            iv, others = [], set()
            for r in mech.rels:
                if b not in (r.a, r.b) or r.kind not in ("rev", "cyl") or r.u is None:
                    continue
                if abs(abs(float(r.u @ u)) - 1.0) > 1e-3 or float(np.linalg.norm((r.p - o) - u * float((r.p - o) @ u))) > 1.0:
                    continue
                ss = sorted(float((r.p + r.u * t_ - o) @ u) for t_ in r.span)
                if ss[1] - ss[0] < 1.0:
                    continue
                iv.append(ss)
                other = r.b if r.a == b else r.a
                others.update(owners[x] for x in (r.pa, r.pb) if mech.body_of(x) == other)
            if not iv:
                continue
            lo_, hi_ = min(a_ for a_, _ in iv), max(b_ for _, b_ in iv)
            if hi_ - lo_ >= 30.0:
                continue
            gears_ = [x for x in ks if mech.gears.of(insts[x], scope) is not None]
            over = 0.0
            for x in gears_:
                gx = mech.gears.of(insts[x], scope)
                sx = float((insts[x].m[:3, :3] @ np.asarray(gx.center, float) + insts[x].m[:3, 3] - o) @ u)
                over = max(over, lo_ - sx, sx - hi_, 0.0)
            rows.append(dict(shaft=sorted({owners[x] for x in ks}, key=lambda t: (len(t), t))[:6],
                             gears=sorted({owners[x] for x in gears_})[:4], held_over_ldu=round(hi_ - lo_, 1),
                             held_in=sorted(others)[:4],
                             **({"gear_beyond_its_bearing_ldu": round(over, 1)} if over > 0.5 else {})))
    return rows


LOOSE_PROBE = (1.5, 3.0, 6.0, 12.0, 25.0, 50.0, 100.0, 200.0)
TABLE_TOL = 1.0         # LDU: a piece whose lowest point is this near the model's lowest stands on the table


def _lies_loose(s, mech, insts, owners, rep, most=6) -> list:
    """Assemblies joined to nothing, and how the faces round each hold it: what it rests on, how far it can go
    each way before it meets something (LDU; None: nothing within 200), and what that makes it - held all
    round, a slider on a line (a drawer, a sliding door, a trolley between rails), or simply lying loose.
    No connector says any of this: it is found by shifting the piece and seeing what it runs into."""
    # ... and what no connector joins to the rest though a rack in mesh ties it to the mechanism: a table lying
    # in a channel under its pinion is one of the model's motions, and still a piece that lies loose
    tied = _unjoined_but_tied(mech, insts, rep, owners)
    if len(mech.grounds) <= 1 and not tied:
        return []
    _small_pieces(mech, owners)         # (mech.on_flex: the pieces a flexible axle holds)
    body_k = {k: mech.body_of(k) for k in mech.parts}
    clash, of_body = _clasher(s, mech, insts, owners, rep, body_k)
    comps = collections.defaultdict(list)
    for b, g0 in mech.ground_of.items():
        comps[g0].append(b)
    for i_, bs_ in enumerate(tied):
        comps[("tied", i_)] = bs_
    size = lambda bs: sum(len(of_body.get(b, [])) for b in bs)
    ways = {"+x": (1.0, 0, 0), "-x": (-1.0, 0, 0), "+z": (0, 0, 1.0), "-z": (0, 0, -1.0), "down": (0, 1.0, 0), "up": (0, -1.0, 0)}
    # the table: what reaches down to the model's lowest point stands on it. (Shifted down, a road plate or a
    # length of track lying on the table meets nothing - and "nothing is under it: it would fall" was said of
    # them all; round 38)
    lo0_, hi0_ = getattr(clash, "boxes", (None, None))
    low_ = None if hi0_ is None else hi0_[:, 1]
    floor_ = float(np.max(low_[np.isfinite(low_)])) if low_ is not None and np.isfinite(low_).any() else None
    rows = []
    for g0, bodies in sorted(comps.items(), key=lambda kv: size(kv[1])):
        if g0 == mech.ground or len(rows) >= most:
            continue
        parts = [k for b in bodies for k in of_body.get(b, [])]
        if not parts or len(parts) > 150:
            continue
        inside = set(parts)
        # (a rack shifted by itself runs into the teeth of its own pinion at once: the gear in mesh with the
        # piece is no wall - the two go together)
        partners = set()
        if isinstance(g0, tuple):
            for m_ in getattr(mech, "meshes", []):
                if m_.a in inside and m_.b not in inside:
                    partners.add(m_.b)
                elif m_.b in inside and m_.a not in inside:
                    partners.add(m_.a)

        def hits(v, d):
            sh = np.asarray(v, float) * d
            h_ = clash({b: (np.eye(3), sh) for b in bodies}, parts)
            return [(x, y) for x, y in h_ if x not in partners and y not in partners] if partners else h_
        free, stops = {}, {}
        for name, v in ways.items():
            prev, hit = 0.0, None
            for d in LOOSE_PROBE:
                h = hits(v, d)
                if h:
                    hit = (d, h)
                    break
                prev = d
            if hit is None:
                free[name] = None
                continue
            lo, hi = prev, hit[0]
            for _ in range(5):
                mid = (lo + hi) / 2
                if hits(v, mid):
                    hi = mid
                else:
                    lo = mid
            free[name] = round(lo, 1)
            stops[name] = sorted({owners[y if x in inside else x] for x, y in hit[1]})[:3]
        row = dict(parts=sorted({owners[k] for k in parts}, key=lambda x: (len(x), x))[:8], n=len(parts),
                   what=_what(s, mech.scope, insts, sorted(parts)))
        if isinstance(g0, tuple):
            row["moved_by"] = "a rack in mesh: it is one of the model's motions (drive() moves it), and joined to nothing"
        rests = free["down"] is not None and free["down"] <= 1.0
        on_table = (not rests and floor_ is not None and
                    max(float(low_[k]) for k in parts) >= floor_ - TABLE_TOL)
        if rests:
            row["rests_on"] = stops["down"]
        elif on_table:
            rests = True
            row["rests_on"] = ["the table"]
        held = {ax: all(free[sg + ax] is not None and free[sg + ax] <= 2.0 for sg in "+-") for ax in "xz"}
        lifts = free["up"] is None or free["up"] > 20.0
        up_txt = "nothing holds it down: it lifts out" if lifts else f"{', '.join(stops.get('up', []))} above keeps it in"
        row["free_ldu"] = {k: v for k, v in free.items() if v is None or v > 1.0}
        on_flex_ = None if isinstance(g0, tuple) else getattr(mech, "on_flex", {}).get(g0)
        if on_flex_:
            row["verdict"] = ("on the end of a flexible axle (or hose): held by it, and joined to nothing else. "
                              "A motion that meets it stops there")
        elif on_table:
            # (whatever stands on it: a length of track a train stands in is "held" by the train's flanges)
            row["verdict"] = "stands on the table by itself, joined to nothing: a piece of the scene of its own"
        elif not rests:
            row["verdict"] = ("nothing is under it" + (f" for {free['down']:g} LDU" if free["down"] is not None else "") +
                              ": joined to nothing, it would fall")
        elif held["x"] and held["z"]:
            row["verdict"] = f"held in place by the faces round it, joined to nothing; {up_txt}"
        elif held["x"] != held["z"]:
            ax = "z" if held["x"] else "x"
            a, b = free["-" + ax], free["+" + ax]
            row["slides_along"] = ax
            if a is not None and b is not None:
                row["travel_ldu"] = round(a + b, 1)
                row["verdict"] = (f"a slider held by faces only: it runs {a + b:g} LDU along {ax}, from "
                                  f"{', '.join(stops['-' + ax])} to {', '.join(stops['+' + ax])}; {up_txt}")
            else:
                way = [sg + ax for sg in "+-" if free[sg + ax] is None]
                row["verdict"] = (f"a slider held by faces only, along {ax}: nothing stops it toward "
                                  f"{' or '.join(way)} - it runs out of its guide; {up_txt}")
        else:
            row["verdict"] = f"lies loose on {', '.join(row['rests_on'])}: nothing keeps it in place sideways; {up_txt}"
        rows.append(row)
    return rows


def _unjoined_but_tied(mech, insts, rep, owners=None) -> list:
    """Sets of bodies that no connector joins to the frame's piece, but that belong to its mechanism all the
    same (a rack in mesh makes a slider of what carries it): [[body, ...], ...]."""
    try:
        par = list(range(len(insts)))

        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x
        for j in rep.joints:
            if j.kind != "align":
                par[find(j.a)] = find(j.b)
        # (the pieces of an actuator that is one part in the file are one piece of the model: its input turns
        # inside it and is "joined" by the screw - with the bevel on it, it was said to lie loose and fall)
        for sc in getattr(mech, "screws", []) or []:
            for x_ in (sc.pb, sc.pc):
                if x_ >= 0 and sc.pa >= 0:
                    par[find(x_)] = find(sc.pa)
        if owners is not None:
            first = {}
            for k_, o_ in enumerate(owners):
                if o_ in first:
                    par[find(k_)] = find(first[o_])
                else:
                    first[o_] = k_
        ground_parts = mech.body_parts.get(mech.ground, [])
        if not ground_parts:
            return []
        home = find(ground_parts[0])
        out = collections.defaultdict(set)
        for b, ks in mech.body_parts.items():
            if b == mech.ground or mech.ground_of.get(b) != mech.ground:
                continue
            for k in ks:
                if find(k) != home:
                    out[find(k)].add(b)
        # (only whole bodies that lie apart: a body with any part joined home is joined)
        res = []
        for root, bs in out.items():
            bs = sorted(b for b in bs if all(find(k) != home for k in mech.body_parts[b]))
            if bs:
                res.append(bs)
        return res
    except Exception:
        return []


HANG_STEP = math.radians(2.0)
TETHER_TOL = 0.05                       # LDU: a string this much too short still reaches
TETHER_SHARE = 2.5                      # LDU of slack within which a second string on the same part still carries


def _hangers(mech, g, drv, hold=(), any_carrier=False) -> list:
    """Bodies that hang: held to one moving body by one free joint line and nothing else (a tailgate on two
    pins, a gondola on its axle, a bucket on a hook), heavier on one side of that line. Where such a body
    comes to rest is gravity's doing, not the driver's: (body, carrier, joint, centre of mass as built)."""
    out = []
    geared = {b for _, x, y in g.meshes for b in (x, y)} | {b for sc in g.screws for b in (sc.a, sc.b)} | \
        set(getattr(mech, "string_drums", ()))
    # what the faces round it keep from swinging on its pin does not hang on it: it turns as what is in its way
    # does. (Taken for a hanger too, it was held to its carrier as well - and with a carrier that turns, the two
    # holds together stopped the whole mechanism: an outrigger's pinion "held rigid")
    geared |= {lk[1] for lk in getattr(mech, "face_locks", ()) if lk[0] == "spin"}
    by = collections.defaultdict(list)
    for r in g.rels:
        by[r.a].append(r); by[r.b].append(r)
    for h in g.bodies:
        rs = by.get(h, [])
        if not rs or h in geared or h in hold or (drv is not None and h in (drv["a"], drv["b"])) or h in mech.grounds:
            continue
        if any(r.kind not in ("rev", "cyl") or r.fric or r.u is None for r in rs):
            continue
        # (what carries it may be more than one body - a hook's axle through the two beams of a boom that are
        # bodies of their own: as long as all its joints lie on one line, that line is where it hangs)
        others = sorted({r.b if r.a == h else r.a for r in rs})
        if not others or (not any_carrier and any(o not in g.col for o in others)) or \
                any(not _coaxial_rel(rs[0], r) for r in rs[1:]):
            continue
        c = rs[0].b if rs[0].a == h else rs[0].a
        ws = mech.weights.get(h) or []
        mass = sum(m_ for m_, _ in ws)
        if mass <= 0:
            continue
        com = sum(m_ * p_ for m_, p_ in ws) / mass
        u = rs[0].u / float(np.linalg.norm(rs[0].u))
        off = (com - rs[0].p) - u * float((com - rs[0].p) @ u)
        if float(np.linalg.norm(off)) < 2.0:
            continue                                        # balanced on its joint: a wheel, a rotor
        out.append((h, c, rs[0], com))
    # Several bodies that hang as one: two links side by side on an axle, a second axle through their lower
    # ends with the hook's wheel on it (a hook block; a swing's seat on its two ropes of beams). Cut at the
    # line they hang on, they are joined to nothing else: the lot swings about that line, and its weight says
    # where to. (Carried stiffly with the boom, a designer's hook block came out 48 degrees off plumb.)
    taken = {h for h, _, _, _ in out}
    with_ = {}
    barred = lambda b: b in geared or b in hold or b in mech.grounds or (drv is not None and b in (drv["a"], drv["b"]))
    for h in g.bodies:
        rs = [r for r in by.get(h, []) if r.kind in ("rev", "cyl") and r.u is not None]
        if h in taken or barred(h) or len(rs) < 2:
            continue
        lines = []
        for r in rs:
            if not any(_coaxial_rel(r, q) for q in lines):
                lines.append(r)
        if len(lines) < 2:
            continue
        for L in lines:
            S, todo, ok = {h}, [h], True
            while todo and ok:
                x = todo.pop()
                for r in by.get(x, []):
                    if r.kind in ("rev", "cyl") and r.u is not None and _coaxial_rel(L, r):
                        continue                            # on the line it hangs on: the way out, not a tie
                    o = r.b if r.a == x else r.a
                    if o in S:
                        continue
                    if barred(o) or o not in g.col or len(S) >= 8:
                        ok = False
                        break
                    S.add(o)
                    todo.append(o)
            if not ok or len(S) < 2 or S & taken:
                continue
            outer = [r for x in S for r in by.get(x, []) if r.kind in ("rev", "cyl") and r.u is not None
                     and _coaxial_rel(L, r) and (r.b if r.a == x else r.a) not in S]
            if not outer or any(r.fric for r in outer):
                continue
            carriers = {r.b if r.a in S else r.a for r in outer}
            if not any_carrier and any(c_ not in g.col for c_ in carriers):
                continue
            ws = [(m_, p_) for x in S for m_, p_ in (mech.weights.get(x) or [])]
            mass = sum(m_ for m_, _ in ws)
            if mass <= 0:
                continue
            com = sum(m_ * p_ for m_, p_ in ws) / mass
            u = L.u / float(np.linalg.norm(L.u))
            off = (com - L.p) - u * float((com - L.p) @ u)
            if float(np.linalg.norm(off)) < 2.0:
                continue
            r0 = outer[0]
            rep_ = r0.a if r0.a in S else r0.b
            out.append((rep_, r0.b if r0.a == rep_ else r0.a, r0, com))
            with_[rep_] = (sorted(S - {rep_}), [r for r in outer if r is not r0])
            taken |= S
            break
    # (which bodies go with a hanger, and their own joints on its line: read by _hang() and by drive())
    kept = {k_: v_ for k_, v_ in getattr(mech, "hang_with", {}).items() if k_ not in g.col}
    kept.update(with_)
    mech.hang_with = kept
    return out


def _hangs(mech, drv) -> bool:
    """Is a body that turns freely on one joint heavier on one side of it (and so hangs), rather than balanced
    on it like a wheel? Its centre of mass stands off a joint line that is not upright."""
    ws = mech.weights.get(drv["a"]) or []
    mass = sum(m_ for m_, _ in ws)
    if mass <= 0 or drv.get("u") is None:
        return False
    com = sum(m_ * p_ for m_, p_ in ws) / mass
    u = np.asarray(drv["u"], float)
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    off = (com - drv["p"]) - u * float((com - drv["p"]) @ u)
    return float(np.linalg.norm(off)) >= 2.0 and abs(float(u[1])) < 0.94


def let_hang(s, model=None, apply=True) -> dict:
    """Everything in the model that hangs - held by one free joint line, heavier on one side of it - put where
    its weight takes it in the model as it stands, or as near as what it meets allows. After a shaft has been
    turned to seat its gears, or a wheel posed by hand, the gondolas on it are drawn tilted: this lets them
    come to rest. Returns what swung and by how much; applied as one undo step unless apply is False."""
    mech, insts, owners, rep, mname = build(s, model)
    body_k = {k: mech.body_of(k) for k in mech.parts}
    geoms = _string_geoms(s, mech, insts, owners, model)
    hangers = _all_hangers(mech)
    if not hangers:
        return dict(hangs=[], note="nothing here hangs on a free joint with its weight to one side")
    shown = lambda q: q
    frames0 = [(0.0, {}, None)]
    tethers = _tethers(mech, None, hangers, (), geoms)
    _tether_ready(tethers, geoms, frames0, None, mech)
    frames, state, _, _ = _hang(s, mech, insts, owners, rep, None, frames0, body_k, hangers, shown, tethers=tethers)
    rows = []
    for h, c, r, com in hangers:
        lg = state["log"][h]
        a = math.degrees(lg[-1][1])
        if abs(a) < 0.25:
            continue
        on = r.pb if mech.body_of(r.pb) == c else r.pa
        row = dict(_body_row(s, mech, insts, owners, h), hangs_on=owners[on], swung_deg=round(a, 1),
                   off_plumb_deg=round(math.degrees(lg[-1][2]), 1))
        for b_ in state.get("with_", {}).get(h, []):
            extra = _body_row(s, mech, insts, owners, b_)
            row["parts"] = (row["parts"] + [x for x in extra["parts"] if x not in row["parts"]])[:10]
            row["n"] += extra["n"]
        if lg[-1][3]:
            row["rests_against"] = sorted({owners[y if body_k.get(x) == h else x] for x, y in lg[-1][3]})[:4]
        rows.append(row)
    out = dict(hangs=rows, hanging=len(hangers))
    if not rows:
        out["note"] = "everything that hangs is where its weight leaves it already"
    elif apply:
        hung_ = {h for h, _, _, _ in hangers} | {b_ for h, _, _, _ in hangers for b_ in state.get("with_", {}).get(h, [])}
        T = {b_: frames[0][1][b_] for b_ in hung_ if b_ in frames[0][1]}
        res = pose(s, mech, insts, owners, mname, T)
        out.update(applied=bool(res.get("applied")), **({"why": res["why"]} if res.get("why") else {}))
        s._mech_cache = s._mech_cache_road = s._mech_cache_slide = s._parts_cache = None
        if res.get("applied"):
            out["rev"] = s.rev
    else:
        out["dry_run"] = "nothing was moved"
    return out


def _coaxial_rel(a, b) -> bool:
    from .kinematics import _coaxial
    return _coaxial(a, b)


def _all_hangers(mech) -> list:
    """Everything in the model that hangs, whatever carries it."""
    out = []
    for g in mech.groups():
        if g.tied and g.n <= 6000:
            out += _hangers(mech, g, None, (), any_carrier=True)
    return out


def _string_geoms(s, mech, insts, owners, model) -> list:
    """Where the model's strings run as built (and, on the mechanism, which bodies are their drums)."""
    from . import strings as _strings
    try:
        return _strings.geometries(s, mech, insts, owners, model)
    except Exception:
        mech.string_drums = set()
        return []


def _tethers(mech, g, hangers, hold, geoms) -> dict:
    """The strings that hold something that hangs: {hanger: [what _hang() needs of each]}. A part held by a
    string that hangs in another assembly than the one driven (a bridge deck on its hinge, the winch in the
    tower) is added to `hangers`: it is the string that moves it."""
    from . import strings as _strings
    tethers = {}
    groups = None
    for name, G, err in geoms:
        if G is None or G["load"]["free_piece"]:
            continue
        b = G["load"]["body"]
        h = _strings._hung_on(mech, hangers, b)
        if h is None and (g is None or b not in g.col) and b not in hold and b not in mech.grounds:
            if groups is None:
                groups = mech.groups()
            g2 = next((x for x in groups if b in x.col), None)
            if g2 is not None and g2.tied and g2.n <= 6000:
                found = _hangers(mech, g2, None, hold, any_carrier=True)
                h = _strings._hung_on(mech, found, b)
                if h is not None:
                    hangers.append(next(x for x in found if x[0] == h))
        if h is not None:
            tethers.setdefault(h, []).append(dict(name=name, body=b, tie=G["load"]["tie"], falls=G["falls"], G=G))
    return tethers


def _tether_ready(tethers, geoms, frames, g, mech=None, hold=()) -> list:
    """Once the sweep is known: how far each drum has turned at each frame, and for each string that holds a
    hanger what is left of it there (avail)."""
    from . import strings as _strings
    recs = _strings.prepare(geoms, frames, g, mech, hold) if geoms else []
    by = {r["name"]: r for r in recs}
    for ts in tethers.values():
        for t in ts:
            rec = by[t["name"]]
            t["avail"] = (lambda q, T, rec=rec: _strings.avail(rec, q, T))
    return recs


def _hang(s, mech, insts, owners, rep, g, frames, body_k, hangers, shown, most=90, deadline=None, tethers=None):
    """Where the things that hang come to rest along a sweep. Each is carried by its joint; about that joint it
    turns to where its weight takes it - its centre of mass as low as it will go - or as near as what it meets
    on the way lets it, and when its carrier pushes against it, it gives. Returns the frames (those looked at)
    with the hanging bodies so posed, a row for each, and their parts. Past `deadline` the rest of the way is
    not settled any more: what hangs is carried on at the angle it last had (state["cut_short"]: from where)."""
    from .gears import _rot
    from .kinematics import upright
    clash, of_body = _clasher(s, mech, insts, owners, rep, body_k, deep_built=True)
    n = len(frames) - 1
    idx = sorted(set(int(round(x)) for x in np.linspace(0, n, min(most, n) + 1)))
    down = np.array([0.0, 1.0, 0.0])
    with_ = {h: list(v_[0]) for h, v_ in getattr(mech, "hang_with", {}).items()}
    phi = {h: 0.0 for h, _, _, _ in hangers}
    log = collections.defaultdict(list)                      # body -> [(driver, angle, off plumb, blockers)]
    held_log = collections.defaultdict(list)                 # body -> [(driver, names of the strings taut on it)]
    tethers = tethers or {}
    halt = None                                              # a string that ends the motion: why
    pose_of = lambda T, b: T.get(b, (np.eye(3), np.zeros(3)))
    out_frames = []
    import time as _time
    cut = None
    for i in idx:
        q, T, V = frames[i]
        T2 = dict(T)
        if cut is None and deadline is not None and _time.time() > deadline and out_frames:
            cut = q
        if cut is not None:
            # out of time: carried on as it last hung (every frame settled costs a contact search)
            for h, c, r, com in hangers:
                Rc, tc = pose_of(T, c)
                p = Rc @ r.p + tc
                u = Rc @ r.u
                u = u / float(np.linalg.norm(u))
                Rr = _rot(u, phi[h]) if abs(phi[h]) > 1e-12 else np.eye(3)
                for b_ in [h] + with_.get(h, []):
                    Rh, th = pose_of(T, b_)
                    T2[b_] = (Rr @ Rh, Rr @ (th - p) + p)
            out_frames.append((q, T2, V))
            continue
        at_frame = clash.posed(T2)
        for h, c, r, com in hangers:
            if halt is not None:
                break
            mates = with_.get(h, [])                        # what hangs with it as one
            parts = of_body.get(h, []) + [k_ for b_ in mates for k_ in of_body.get(b_, [])]
            Rc, tc = pose_of(T, c)
            Rh, th = pose_of(T, h)
            p = Rc @ r.p + tc
            u = Rc @ r.u
            u = u / float(np.linalg.norm(u))

            def at(a, b_=None):
                Rr = _rot(u, a) if abs(a) > 1e-12 else np.eye(3)
                Rb_, tb_ = (Rh, th) if b_ is None else pose_of(T, b_)
                return Rr @ Rb_, Rr @ (tb_ - p) + p

            def all_at(a):
                return {h: at(a), **{b_: at(a, b_) for b_ in mates}}

            def blocked(a):
                return clash(all_at(a), parts, on=at_frame, inner=not mates)
            # the strings that hold it: where each leaves the last thing it runs over at this frame, and how
            # much of it there is from there on
            tf = [(t_,) + tuple(t_["avail"](q, T2)) for t_ in tethers.get(h, []) if t_.get("avail")]

            def short(a, one=None):
                # by how much the strings on it are too short with it at angle a (LDU; <= 0: they reach)
                worst = -1e9
                for t_, tip_, fr_ in tf:
                    if one is not None and t_ is not one:
                        continue
                    Rt_, tt_ = at(a, None if t_["body"] == h else t_["body"])
                    worst = max(worst, t_["falls"] * float(np.linalg.norm(Rt_ @ t_["tie"] + tt_ - tip_)) - fr_)
                return worst

            def reach(a_bad, a_good):
                # between an angle the string does not reach to and one it does: where it is just taut
                for _ in range(26):
                    mid = (a_bad + a_good) / 2
                    if short(mid) > TETHER_TOL:
                        a_bad = mid
                    else:
                        a_good = mid
                return a_good
            a0 = phi[h]
            rest = []
            pulled = False
            if tf and short(a0) > TETHER_TOL:
                # a string on it is shorter now than where it hung leaves room for: it is pulled round - the
                # nearer way - to where the string just reaches
                best = None
                for sg in (1, -1):
                    s_prev, a_prev = short(a0), a0
                    for k in range(1, 91):
                        cand = a0 + sg * k * HANG_STEP
                        sc = short(cand)
                        if sc <= TETHER_TOL:
                            cand = reach(a_prev, cand)
                            if best is None or abs(cand - a0) < abs(best - a0):
                                best = cand
                            break
                        if sc > s_prev + 1e-6:
                            break                           # (this way it only gets tighter)
                        s_prev, a_prev = sc, cand
                tight = max(tf, key=lambda x: short(a0, x[0]))[0]
                if best is None:
                    if out_frames:
                        halt = (f"the string {tight['name']} is wound in as far as {owners[tight['G']['load']['k']]} "
                                f"can follow: turned whichever way, it is further from what the string runs over "
                                f"than there is string left")
                        try:
                            row_ = next(x for x in tf if x[0] is tight)
                            Rt_, tt_ = at(a0, None if tight["body"] == h else tight["body"])
                            halt += _roller_hint(p, u, Rt_ @ tight["tie"] + tt_, np.asarray(row_[1], float))
                        except Exception:
                            pass
                        break
                else:
                    hit = blocked(best)
                    if hit and out_frames:
                        # (the two parts that meet - not the pin the string is tied to, which may be far from it)
                        x_, y_ = hit[0]
                        mine_, other = (x_, y_) if body_k.get(x_) in [h] + mates else (y_, x_)
                        halt = (f"the string {tight['name']} has pulled {owners[mine_]} up against "
                                f"{owners[other]}: it cannot be wound in further")
                        break
                    a0 = best
                    pulled = True
            if not pulled and blocked(a0):
                # its carrier (or something on the way) leans on it: it gives, the shorter way
                for k in range(1, 91):
                    free = [a0 + sg * k * HANG_STEP for sg in (1, -1) if not blocked(a0 + sg * k * HANG_STEP)
                            and not (tf and short(a0 + sg * k * HANG_STEP) > TETHER_TOL)]
                    if free:
                        a0 = free[0]
                        break
            R_, t_ = at(a0)
            cw = R_ @ com + t_
            w = (cw - p) - u * float((cw - p) @ u)
            gp = down - u * float(down @ u)
            off = 0.0
            if float(np.linalg.norm(w)) > 1.0 and float(np.linalg.norm(gp)) > 0.3:
                delta = math.atan2(float(u @ np.cross(w, gp)), float(w @ gp))
                steps = max(1, int(math.ceil(abs(delta) / HANG_STEP)))
                ok = a0
                for k in range(1, steps + 1):
                    cand = a0 + delta * k / steps
                    if tf and short(cand) > TETHER_TOL:
                        # as far down as its string lets it: there it hangs on the string
                        new = reach(cand, ok)
                        hit = blocked(new) if abs(new - ok) > 1e-9 else []
                        if hit:
                            rest = hit
                        else:
                            ok = new
                        off = abs(a0 + delta - ok)
                        break
                    hit = blocked(cand)
                    if hit:
                        rest = hit
                        off = abs(delta) * (steps - k + 1) / steps
                        break
                    ok = cand
                a0 = ok
            phi[h] = a0
            T2.update(all_at(a0))
            at_frame = clash.posed(all_at(a0), on=at_frame)
            log[h].append((q, a0, off, rest))
            if tf:
                # (taut: within what a knot gives - two strings to the two corners of a deck are never alike to
                # the tenth of an LDU, and both carry it)
                sh_ = {t_["name"]: round(short(a0, t_), 2) for t_, _, _ in tf}
                held_log[h].append((q, tuple(n_ for n_, v_ in sh_.items() if v_ > -TETHER_SHARE), sh_))
        if halt is not None:
            break
        out_frames.append((q, T2, V))
    hung = {h for h, _, _, _ in hangers} | {b_ for h, _, _, _ in hangers for b_ in with_.get(h, [])}
    parts_all = {k for b_ in hung for k in of_body.get(b_, [])}
    if halt is not None:
        log = collections.defaultdict(list, {h_: [x for x in v_ if abs(x[0]) <= abs(out_frames[-1][0]) + 1e-12]
                                             for h_, v_ in log.items()})
    return out_frames, dict(hangers=hangers, log=log, of_body=of_body, cut_short=cut, with_=with_, held=held_log,
                            string_stop=halt), parts_all, hung


def _hang_rows(s, mech, insts, owners, state, body_k, shown, upto) -> list:
    """A row for each thing that hung differently from how it is drawn, over the part of the sweep that was
    gone through (up to `upto` of the driver)."""
    from .kinematics import upright
    rows = []
    for h, c, r, com in state["hangers"]:
        lg = [x for x in state["log"][h] if abs(x[0]) <= abs(upto) + 1e-9]
        if not lg:
            continue
        vals = [math.degrees(a) for _, a, _, _ in lg]
        if max(abs(v) for v in vals) < 0.5 and not any(x[3] for x in lg):
            continue                                        # it hangs as it is drawn all the way: nothing to say
        on = r.pb if mech.body_of(r.pb) == c else r.pa
        last = lg[-1]
        row = dict(_body_row(s, mech, insts, owners, h), hangs_on=owners[on], axis=_r(upright(r.u), 3),
                   swings=[round(min(vals), 1), round(max(vals), 1)], ends_at=round(vals[-1], 1),
                   off_plumb_deg=round(math.degrees(last[2]), 1))
        for b_ in state.get("with_", {}).get(h, []):        # the bodies that hang with it as one
            extra = _body_row(s, mech, insts, owners, b_)
            row["parts"] = (row["parts"] + [x for x in extra["parts"] if x not in row["parts"]])[:10]
            row["n"] += extra["n"]
        if abs(vals[0]) >= 2.0:
            row["at_the_start"] = (f"as drawn it is {abs(vals[0]):.0f} deg from where its weight leaves it: it swings "
                                   f"there before anything is turned")
        if last[3]:
            row["rests_against"] = sorted({owners[y if body_k.get(x) == h else x] for x, y in last[3]})[:4]
        held_ = {x_[0]: x_[1] for x_ in state.get("held", {}).get(h, [])}
        if held_.get(last[0]):
            row["held_by_string"] = list(held_[last[0]])    # (why it is off plumb: it hangs on its string)
        leans = [q_ for q_, _, _, rest_ in lg if rest_]
        if leans and not last[3]:
            row["rested_against_something_until"] = shown(leans[-1])
        rows.append(row)
    return rows


MESH_DELTA = 0.75                       # LDU of shrink for two toothed parts in mesh: 1.5 LDU into each other passes


SWEEP_STEP = 8.0        # LDU: how far a part may go between two looks for a collision, unseen
_ROUND = {}


def _round_about(scope, name, key):
    """Is the part a solid of revolution, near enough, about one of its own axes through the middle of its box -
    a gear, a wheel, a tyre, a turntable, a pulley? -> (the axis 0/1/2, the middle of the box, half its length
    along that axis), or None. Turning about that axis it sweeps nothing new: only where the axis goes counts.
    Round: seen along the axis, the outline reaches four fifths of its greatest radius in each eighth of the
    turn (a square plate does not, nor a beam, a crank, a wheel of four knobs or a propeller)."""
    if key in _ROUND:
        return _ROUND[key]
    out = None
    try:
        f = scope.flat(name)
        V = np.asarray(f.tris, float).reshape(-1, 3) if f is not None and len(f.tris) else np.zeros((0, 3))
        if len(V):
            lo, hi = V.min(0), V.max(0)
            c = (lo + hi) / 2.0
            for a in range(3):
                p, q = [x for x in range(3) if x != a]
                x, y = V[:, p] - c[p], V[:, q] - c[q]
                r = np.hypot(x, y)
                far = float(r.max())
                if far < 12.0:
                    continue                    # (slender about this line: it sweeps little whichever way it turns)
                sec = ((np.arctan2(y, x) + np.pi) / (np.pi / 4.0)).astype(int) % 8
                rm = np.zeros(8)
                np.maximum.at(rm, sec, r)
                if float(rm.min()) >= 0.8 * far and (out is None or far > out[3]):
                    out = (a, c, float(hi[a] - lo[a]) / 2.0, far)
    except Exception:
        out = None
    _ROUND[key] = out = None if out is None else out[:3]
    return out


def _sweep_guard(s, mech, insts, body_k, frames, sub, clasher):
    """A drive looks for collisions at 24 poses of the whole way. A part that goes far between two of them -
    an arm geared up three times, the tip of a boom that slews - passed through what stood in its path: a crank
    "went round" although its arm met a pin after 14 degrees, and a turn of 20 degrees stopped where one of
    360 did not. -> between(prev, i): the frames between two looks at which such a part is into something,
    in order - poses no further apart than SWEEP_STEP of the fastest part's way (as far as the frames go:
    one for each degree of the driver). How far a part goes is the way of its box's corners; a round part
    turning about its own axis goes nowhere."""
    scope = mech.scope
    by_body = collections.defaultdict(list)
    for k in sorted(sub):
        if body_k.get(k) is not None:
            by_body[body_k[k]].append(k)
    I3, Z3_ = np.eye(3), np.zeros(3)
    cum = {}                                        # part -> its way up to each frame (LDU)
    for b, ks in by_body.items():
        if not any(b in fr[1] for fr in frames):
            continue
        X, cnt = [], []
        for k in ks:
            ins = insts[k]
            rnd = _round_about(scope, ins.part, s.an._key(scope, ins.part))
            if rnd is not None:
                a_, c_, h_ = rnd
                e_ = np.zeros(3); e_[a_] = h_
                P = np.array([c_ + e_, c_ - e_])
            else:
                f = scope.flat(ins.part)
                lo, hi = f.bbox() if f is not None and len(f.tris) else (np.zeros(3), np.zeros(3))
                P = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            X.append(P @ ins.m[:3, :3].T + ins.m[:3, 3]); cnt.append(len(P))
        X = np.vstack(X)
        R = np.stack([np.asarray(fr[1][b][0], float) if b in fr[1] else I3 for fr in frames])
        t = np.stack([np.asarray(fr[1][b][1], float) if b in fr[1] else Z3_ for fr in frames])
        Y = np.einsum("fij,mj->fmi", R, X) + t[:, None, :]
        d = np.linalg.norm(Y[1:] - Y[:-1], axis=2)
        o = 0
        for k, c_ in zip(ks, cnt):
            cum[k] = np.concatenate([[0.0], np.cumsum(d[:, o:o + c_].max(1))])
            o += c_
    state = {}

    def between(prev, i):
        fast = [k for k, c in cum.items() if float(c[i] - c[prev]) > SWEEP_STEP]
        if not fast or i - prev < 2:
            return
        if "clash" not in state:
            state["clash"] = clasher()[0]
        C = np.stack([cum[k] for k in fast])
        last = prev
        for f in range(prev + 1, i):
            if float((C[:, f + 1] - C[:, last]).max()) > SWEEP_STEP:      # (one frame more would be too far)
                last = f
                hit = state["clash"](frames[f][1], fast)
                if hit:
                    yield f, hit
    return between


def _clasher(s, mech, insts, owners, rep, body_k, deep_built=False):
    """clash(T, parts): the new overlaps (more than 0.9 LDU deep) of `parts` with anything at pose T - not the
    pairs a joint holds together or that overlap as built. And the parts of each body.
    deep_built: pairs that are well into each other as built (2 LDU and more) count all the same - for what
    hangs: a hook drawn through a piston is not let swing on through it, it is moved out and rests against it."""
    from .collide import Collider
    scope = mech.scope
    col = Collider(lambda ins: scope.flat(ins.part), s.an.cache)
    keys = [s.an._key(scope, i.part) for i in insts]
    pk = lambda x, y: (min(x, y), max(x, y))
    mesh_pairs = {pk(m_.a, m_.b) for m_ in getattr(mech, "meshes", []) if m_.kind in ("gear", "worm", "rack")}
    skip = {pk(j.a, j.b) for j in rep.joints if j.kind != "align"}
    for c in rep.collisions:
        # ("tight" too: two parts stacked on one axle that the file draws an LDU into each other - a gear
        # and the connector beside it, one of them a stud off the grid by a twentieth - are passed by check()
        # as a file's tolerance and are 0.9 LDU deep by the measure here. Not among the pairs drawn so, the
        # gear "met" the connector as soon as its shaft turned: the blade of 42131 lifted 1.1 LDU of 100)
        if c.kind not in ("collision", "tight") or (deep_built and float(getattr(c, "depth", 0.0) or 0.0) >= 2.0):
            continue
        # into each other as built - by the measure used here, 0.9 LDU: what merely touches as built (a follower
        # set down on its cam, a lever against its stop: a few tenths of an LDU into it by the finer measure
        # check() has) is watched like anything else. Left out, a cam went through the follower that an
        # earlier drive had set on it.
        try:
            if col.test(insts[c.a], insts[c.b], keys[c.a], keys[c.b], delta=0.45) is None:
                continue
        except Exception:
            pass
        skip.add(pk(c.a, c.b))
    # a driving ring and the gear whose clutch faces it: the ring's teeth go into that clutch - at whatever
    # angle the gear is drawn (the old ring's four dogs cut into the gear's between its slots; built, the gear
    # turns a little and takes them). Not a gear turned its smooth face to the ring: that one the ring does meet
    for st_ in getattr(mech, "selectors", None) or []:
        for x_ in st_["sides"].values():
            if not x_["wrong_way"]:
                skip.add(pk(st_["ring"], x_["first"]))
    # ... and a CV joint's two halves, drawn a little out of each other (see drive())
    skip |= {pk(r_.pa, r_.pb) for r_ in mech.rels if r_.kind == "cv" and r_.made == "cv"}
    solid = np.array([i.role in ("part", "chain") for i in insts])
    corners = {}

    def box(k, m):
        if k not in corners:
            f = scope.flat(insts[k].part)
            lo, hi = f.bbox() if f is not None and len(f.tris) else (np.zeros(3), np.zeros(3))
            corners[k] = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        c = corners[k] @ m[:3, :3].T + m[:3, 3]
        return c.min(0), c.max(0)
    lo0 = np.zeros((len(insts), 3)); hi0 = np.zeros((len(insts), 3))
    for k, ins in enumerate(insts):
        if solid[k]:
            lo0[k], hi0[k] = box(k, ins.m)
        else:
            lo0[k], hi0[k] = np.inf, -np.inf
    of_body = collections.defaultdict(list)
    for k in mech.parts:
        if body_k.get(k) is not None:
            of_body[body_k[k]].append(k)

    def posed(T, on=None):
        """Every part's matrix and box at pose T (bodies not in T as built) - or, with `on` (a result of this),
        that pose with only the bodies of T put elsewhere: a whole model posed once, one body tried many ways."""
        if on is None:
            mats, lo, hi = {}, lo0.copy(), hi0.copy()
        else:
            mats, lo, hi = dict(on[0]), on[1].copy(), on[2].copy()
        for b in T:
            M = _mat(T[b])
            for k in of_body.get(b, ()):
                mats[k] = M @ insts[k].m
                lo[k], hi[k] = box(k, mats[k])
        return mats, lo, hi

    def clash(T, parts, on=None, delta=0.45, inner=True):
        """New overlaps (more than 0.9 LDU deep; 2 x delta) of `parts` with anything, at pose T (see posed()).
        inner=False: not with each other - for parts that are moved as one (what a push shifts along its
        joint: how they stand to each other does not change, and an overlap among them as built - a figure's
        hand a little into its helmet - is no reason the whole cannot give way)."""
        mats, lo, hi = posed(T, on)
        inst = lambda k: insts[k] if k not in mats else _moved(insts[k], mats[k])
        out = []
        pset = set(parts) if not inner else ()
        # (what is near all of them first, the whole model gone through once - not once a part: a hanging sign
        # of seventeen parts, tried at ten thousand angles in a 7,800-part street, went through it 170,000
        # times. The same parts, in the same order: a box that meets one part's meets the box round them all)
        pool = np.arange(len(lo))
        if len(parts) > 1:
            pl_ = list(parts)
            u_lo, u_hi = lo[pl_].min(0), hi[pl_].max(0)
            pool = np.where(solid & (lo <= u_hi).all(1) & (hi >= u_lo).all(1))[0]
        for ka in parts:
            ia_ = None
            sub_ = pool[solid[pool] & (lo[pool] <= hi[ka]).all(1) & (hi[pool] >= lo[ka]).all(1)]
            for kb in sub_:
                kb = int(kb)
                if kb == ka or body_k.get(kb) == body_k.get(ka) or pk(ka, kb) in skip or owners[ka] == owners[kb]:
                    continue
                if kb in pset:
                    continue
                if kb in parts and kb < ka:
                    continue
                # (teeth in mesh run a little into each other at some point of the turn as the files draw
                # them - a 20-tooth bevel on a differential's ring up to 1.2 LDU, where 0.9 passes for a
                # clash: a knob was stopped after 15 degrees "by" the gear it drives. A mesh is that contact)
                dl = max(delta, MESH_DELTA) if pk(ka, kb) in mesh_pairs else delta
                if ia_ is None:
                    ia_ = inst(ka)
                if col.test(ia_, inst(kb), keys[ka], keys[kb], delta=dl) is not None:
                    out.append((ka, kb))
        return out

    def touch(T, ka, kb):
        """Where two parts are into each other at pose T: a point of the contact (world), or None."""
        mats, _, _ = posed(T)
        inst = lambda k: insts[k] if k not in mats else _moved(insts[k], mats[k])
        try:
            pts = col.test(inst(ka), inst(kb), keys[ka], keys[kb], delta=0.45, max_contacts=4)
        except Exception:
            pts = None
        return np.mean(np.array(pts), axis=0) if pts else None
    clash.touch = touch
    clash.posed = posed
    clash.boxes = (lo0, hi0)            # (each part's box as built: what lies on the table, _lies_loose)
    return clash, of_body


def _push_on(mech, insts, owners, g, frames, body_k, shown, most, clash, of_body, tables):
    def make(gb, b, d0):
        """Body b's poses along one of its joints (a turn or a slide), with what its weight does there."""
        drvb = dict(d0, a=b, b=d0["b"] if d0["a"] == b else d0["a"])
        try:
            gf = gb.focus(drvb)
        except Exception:
            return None
        # (a driving ring: its slide alone is what gives - looked at below, once its slide is let go. Held as
        # it is in the mechanism, "what moves with it" is its whole group, the catch that pushes it included:
        # 42029's ring, in one group with its catch, was given no way to go)
        ring_c = getattr(drvb.get("rel"), "made", "") == "ring"
        if not ring_c and any(x in g.col for x in gf.col):
            return None
        turn = drvb["mode"] == "turn"
        if not turn:
            # a shaft's slide along its holes is held still as play, not counted a motion - but what is
            # pushed along it gives that way: a follower lifted through its hole by a cam, a pin shoved by a
            # lever (it falls back by its weight like anything else that was pushed)
            if gf is gb:
                gf = gb.sub(set(gb.col))        # (focus() hands the kept group itself back when the slide is locked:
                #                                 its lock is lifted on a group of its own, not on the kept one -
                #                                 or every later call saw one freedom more)
            gf.locks = [lk for lk in gf.locks if not (lk[0] == "slide" and lk[1] is drvb.get("rel"))]
            gf._null0 = None
            try:
                gf = gf.focus(drvb)             # now that it can move: only what moves with it
            except Exception:
                pass
        if ring_c and (not set(gf.col) <= {b, drvb["b"]} or (b in g.col and b not in rings_carried)):
            return None
        # a driving ring on its joiner: half a stud of travel, and what pushes it is a blade in its groove with
        # a few tenths of play - followed in quarter LDU (in whole ones the ring stood 3 LDU short of its
        # gear when the blade had lifted out of the groove, and the lever swung on over it)
        ring = getattr(drvb.get("rel"), "made", "") == "ring"
        far, stp = (math.radians(100), math.radians(2)) if turn else ((60.0, 0.25) if ring else (60.0, 1.0))
        fp, _ = gf.sweep(drvb, far, stp)
        fm, _ = gf.sweep(drvb, -far, stp)
        if not (fp or fm):
            return None
        # (every pose names every body of the table: the pose as built is "nothing moved", and laid over a
        # pose in which the body had been pushed it left it there - it was let fall back into what pushed it)
        still_ = {x: (np.eye(3), np.zeros(3)) for x in gf.col}
        seq = [(q, {**still_, **T_}) for q, T_, _ in reversed(fm[1:])] + \
            [(q, {**still_, **T_}) for q, T_, _ in (fp or [(0.0, {}, None)])]
        V0, _ = gf.velocity({}, drvb)
        if ring:
            # (the ring alone goes: its shaft, in the same group, stands - or is where the motion has turned it
            # to: the table says nothing of it - and a notch holds the ring where it is put)
            seq = [(q, {b: T_[b]}) for q, T_ in seq]
            return dict(seq=seq, zero=max(len(fm) - 1, 0), turn=turn, bodies={b}, grav=0.0, fine=True,
                        parts=list(of_body.get(b, ())))
        return dict(seq=seq, zero=max(len(fm) - 1, 0), turn=turn, bodies=set(gf.col),
                    grav=gf.gravity({}, V0, mech.weights) if V0 is not None else 0.0,
                    parts=[k for x in gf.col for k in of_body.get(x, ())])

    # A driving ring on a shaft the motion itself turns (42056: the paddles' selector and the gearbox it shifts
    # are one geared assembly) still gives way along its joiner: its slide is held in the motion, not part of
    # it. Its place along the shaft is laid over the pose the motion gives it.
    ring_site = {}
    for st_ in getattr(mech, "selectors", None) or []:
        if st_.get("carrier") is not None and body_k.get(st_["ring"]) is not None:
            ring_site[body_k[st_["ring"]]] = (np.asarray(st_["axis"], float), body_k.get(st_["carrier"]),
                                              np.asarray(st_["at"], float))

    def pushers(b_, parts_):
        """What can push the ring of body b_ (its parts: parts_) - looked at closely, a blade in a groove: the
        parts that move against the shaft the ring is on. A ring that stands: what the motion moves. A ring
        carried round by its shaft: what does not go round with the shaft; and where the shaft itself is
        carried off its line (the whole gearbox swung about a lever that is held), what stands still as well."""
        mv = set(movers) - set(parts_)
        Pc = own[0].get(ring_site[b_][1]) if b_ in rings_carried else None
        if Pc is None:
            return mv
        u_, _, p_ = ring_site[b_]
        Rc, tc = np.asarray(Pc[0], float), np.asarray(Pc[1], float)
        for x in g.col:
            Px = own[0].get(x)
            if Px is not None and np.allclose(np.asarray(Px[0], float), Rc, atol=1e-6) and \
                    np.allclose(np.asarray(Px[1], float), tc, atol=1e-4):
                mv -= set(of_body.get(x, ()))
        if float(np.linalg.norm(Rc @ u_ - u_)) > 1e-6 or float(np.linalg.norm(Rc @ p_ + tc - p_)) > 1e-3:
            mv |= {k for k in range(len(insts)) if body_k.get(k) is not None and body_k[k] not in g.col} - set(parts_)
        return mv

    def slid(T, b_):
        """How far the ring of body b_ stands along its joiner in pose T, against the shaft that carries it."""
        u_, c_, _ = ring_site[b_]
        Rc, tc = T.get(c_, (np.eye(3), np.zeros(3)))
        return float((np.asarray(Rc, float).T @ (np.asarray(T[b_][1], float) - np.asarray(tc, float))) @ u_)
    # (carried: it goes wherever its shaft goes, and not along it - a ring slid by hand is the motion itself)
    rings_carried = {b_ for b_ in ring_site if b_ in g.col and not any(
        b_ in f_[1] and abs(slid(f_[1], b_)) > 1e-3 for f_ in frames[:: max(1, len(frames) // 12)] + frames[-1:])}

    own = [frames[0][1]]                                    # the motion's own pose at the point being looked at

    def laid(tb, j, T0=None):
        """Table tb at its step j, over the motion's own pose (T0, else the point being looked at)."""
        P = tb["seq"][j][1]
        if not tb.get("fine") or not rings_carried:
            return P
        T0 = own[0] if T0 is None else T0
        out_ = {}
        for b_, (R_, t_) in P.items():
            if b_ in rings_carried and b_ in T0:
                R0, t0 = np.asarray(T0[b_][0], float), np.asarray(T0[b_][1], float)
                out_[b_] = (R0 @ np.asarray(R_, float), t0 + R0 @ np.asarray(t_, float))
            else:
                out_[b_] = (R_, t_)
        return out_

    def table(b, T=None, pt=None):
        """The ways body b can give: its poses along the joint it turns or slides on. A body with more than one
        way (a rod in a round hole turns in it and slides through it) is given the first way that gets it
        clear of what pushes it at pose T - a cam lifts its follower along the hole, it does not spin it.
        pt: where it is pushed. A push on a shaft's own end, on its axis, has no arm to turn it by: turning
        about that axis is no way to give then (a cross-shaped axle end over a thin cam "cleared" it by a
        28 degree spin, for a moment, and the cam then stopped against it)."""
        if b in tables:
            return tables[b]
        tables[b] = None
        gb = mech.group_of(b)
        cands = [d for d in gb.drivers() if b in (d["a"], d["b"]) and not d.get("ball")] if gb is not None else []
        if pt is not None and any(d["mode"] != "turn" for d in cands):
            arm_ = lambda d: float(np.linalg.norm(np.cross(np.asarray(pt, float) - np.asarray(d["rel"].p, float),
                                                           np.asarray(d["u"], float) / max(float(np.linalg.norm(d["u"])), 1e-9))))
            cands = [d for d in cands if d["mode"] != "turn" or d.get("rel") is None or arm_(d) >= 8.0]
        made = []
        for d0 in sorted(cands, key=lambda d: d["mode"] != "turn")[:4]:
            tb = make(gb, b, d0)
            if tb is None:
                continue
            seq = tb["seq"]
            made.append(tb)
            if T is None:
                break
            # does this way get it clear here?
            clear = False
            for step_ in range(1, 61, 2):
                for sg in (1, -1):
                    j = tb["zero"] + sg * step_
                    if 0 <= j < len(seq):
                        T2 = dict(T)
                        T2.update(laid(tb, j))
                        if not clash(T2, tb["parts"], inner=False):
                            clear = True
                            break
                if clear:
                    break
            if clear:
                made = [tb]
                break
        if made:
            tables[b] = made[0]
            for x in made[0]["bodies"]:
                tables.setdefault(x, made[0])
        return tables[b]

    movers = [k for b in g.col for k in of_body.get(b, ())]
    at, last, seen_by, log = {}, {}, collections.defaultdict(set), collections.defaultdict(list)
    roots = {}                                              # id(table) -> a body of it
    n = len(frames) - 1
    # What stands on a moving part as the motion begins goes down with it when that part gives way under it: a
    # follower left on its cam by an earlier drive that was applied (it used to stay in the air - nothing let
    # fall what this very motion had not lifted). Told by its weight: a step the way its weight pulls runs
    # into a moving part.
    carried = set()
    stuck = {}                                              # a body that was pushed and found no way to give
    try:
        _, lo_s, hi_s = clash.posed(frames[0][1])
        mset = set(movers)
        mov = np.array(sorted(mset), int)
        near_b = []
        for k in range(len(insts)):
            b = body_k.get(k)
            if b is None or b in g.col or b in mech.grounds or k in mset or b in near_b or b in tables:
                continue
            if len(mov) and bool(((lo_s[mov] - 2.0 <= hi_s[k]).all(1) & (hi_s[mov] + 2.0 >= lo_s[k]).all(1)).any()):
                near_b.append(b)
        # (first of all the shafts that are drawn standing on what lifts them - a piston on its cam at the top
        # of its stroke: every one of them, and then the nearest six of the rest)
        fb_ = {body_k.get(k_) for f_ in getattr(mech, "followers", None) or () if f_.get("rests") for k_ in f_["parts"]}
        for b in [b_ for b_ in near_b if b_ in fb_] + [b_ for b_ in near_b if b_ not in fb_][:6]:
            gb = mech.group_of(b)
            if gb is None:
                continue
            for d0 in [d for d in gb.drivers() if b in (d["a"], d["b"]) and not d.get("ball")][:4]:
                tb = make(gb, b, d0)
                if tb is None or abs(tb["grav"]) < (0.02 if tb["turn"] else 0.0004):
                    continue
                sg = 1 if tb["grav"] > 0 else -1
                rests = False
                for st_ in (1, 2):
                    j = tb["zero"] + sg * st_
                    if not 0 <= j < len(tb["seq"]):
                        break
                    T2 = dict(frames[0][1])
                    T2.update(tb["seq"][j][1])
                    hit = clash(T2, tb["parts"], inner=False)
                    if hit:
                        rests = any(x in mset or y in mset for x, y in hit)
                        break
                if rests:
                    tables[b] = tb
                    for x in tb["bodies"]:
                        tables.setdefault(x, tb)
                    rb = roots.setdefault(id(tb), b)
                    at[rb], last[rb] = tb["zero"], -sg
                    carried.add(rb)
                    break
    except Exception:
        carried = set()
    idx = sorted(set(int(round(x)) for x in np.linspace(0, n, min(most, n) + 1)))
    stride = max(1, int(math.ceil(n / max(len(idx) - 1, 1))))
    poses_at = {}

    def pose(i):
        own[0] = frames[i][1]
        T = dict(frames[i][1])
        for rb, j in at.items():
            T.update(laid(tables[rb], j))
        return T
    # A driving ring pressed by its catch with nowhere left to go - home in its gear at the end of its joiner, or
    # before a gear turned the wrong way - ends the motion there. Left to the stop that follows, the blade went
    # on: a few tenths into the ring's wall is under the play that is let pass, and by the time it would have
    # been more the lever had swung the blade up out of the groove ("the fork kept turning after the ring was
    # fully in its gear, until the lever hit the frame at 68 degrees").
    jam_now, ring_jam = {}, None
    for i in idx:
        for _ in range(8):
            T = pose(i)
            parts = movers + [k for rb in at for k in tables[rb]["parts"]]
            hits = clash(T, parts)
            for rb in at:
                if tables[rb].get("fine"):
                    # (what pushes a ring, looked at closely: 0.2 LDU into it is pushing it)
                    mv_ = pushers(rb, tables[rb]["parts"])
                    hits += [h_ for h_ in clash(T, tables[rb]["parts"], delta=0.1)
                             if (h_[0] in mv_ or h_[1] in mv_) and h_ not in hits]
            moved_any = False
            for x, y in hits:
                for kk, other in ((x, y), (y, x)):
                    b = body_k.get(kk)
                    if b is None or (b in g.col and b not in rings_carried) or b in mech.grounds:
                        continue
                    tb = table(b, T, clash.touch(T, kk, other) if b not in tables else None)
                    if tb is None:
                        continue
                    rb = roots.setdefault(id(tb), b)
                    j0 = at.get(rb, tb["zero"])
                    order = [last.get(rb, 1), -last.get(rb, 1)]
                    done_ = False
                    fine_tb = bool(tb.get("fine"))
                    mv_ = pushers(rb, tb["parts"]) if fine_tb else set(movers)

                    def blocked(T2, loose=False, tb=tb, fine_tb=fine_tb, mv_=mv_):
                        # (clear by what check() calls clear, half an LDU: the pose may be applied)
                        h_ = clash(T2, tb["parts"], delta=0.25, inner=False)
                        if not fine_tb:
                            return h_
                        if loose:
                            return [p_ for p_ in h_ if not (p_[0] in mv_ or p_[1] in mv_)] or \
                                [p_ for p_ in clash(T2, tb["parts"], inner=False) if p_[0] in mv_ or p_[1] in mv_]
                        return h_ or [p_ for p_ in clash(T2, tb["parts"], delta=0.1, inner=False)
                                      if p_[0] in mv_ or p_[1] in mv_]
                    # A driving ring goes along with what pushes it, a little at a time: looked for near where it
                    # stands only - further off it is "clear" again on the far side of the blade (it went
                    # through the lever's foot into the gear behind it, and the wrong gear was named). Closely
                    # first, then with the play the files do not draw: a foot as wide as its groove jams in
                    # it as soon as it tilts, and the ring stood still half way
                    reach_ = min(60, 12 * stride) if fine_tb else 60
                    for loose_ in ((False, True) if fine_tb else (False,)):
                        for step_ in range(0 if loose_ else 1, reach_ + 1):
                            for sg in (order if step_ else order[:1]):
                                j = j0 + sg * step_
                                if not 0 <= j < len(tb["seq"]):
                                    continue
                                T2 = dict(T); T2.update(laid(tb, j))
                                h2 = blocked(T2, loose_)
                                if not h2:
                                    done_ = True
                                    if step_ or rb in at:
                                        at[rb] = j
                                    if step_:
                                        last[rb] = sg
                                        seen_by[rb].add(other)
                                        moved_any = True
                                    stuck.pop(rb, None)
                                    jam_now.pop(rb, None)
                                    break
                                if step_ == 1 and not loose_ and rb not in stuck:
                                    # what it would run into if it gave way (said when it cannot: the stop is
                                    # then named by the pair that met first, which is not always the reason)
                                    stuck[rb] = (other, sorted({owners[y_ if x_ in tb["parts"] else x_] for x_, y_ in h2
                                                                if not (x_ in mv_ or y_ in mv_)})[:4])
                            if done_:
                                break
                        if done_:
                            break
                    if fine_tb and not done_ and other in mv_:
                        jam_now[rb] = other
                    break
            if not hits or not moved_any:
                break
        if jam_now and i != idx[0]:
            rb_ = next(iter(jam_now))
            ring_jam = (i, rb_, jam_now[rb_])
            break
        jam_now.clear()
        # what was pushed falls back as far as it may, when its own weight pulls it back
        for rb in list(at):
            tb = tables[rb]
            if abs(tb["grav"]) < (0.02 if tb["turn"] else 0.0004):
                continue                                    # (a slide feels its weight as a force: a rod of a gram
                #                                              or two falls back down its hole all the same)
            sg = 1 if tb["grav"] > 0 else -1
            if (at[rb] - tb["zero"]) * sg >= 0 and rb not in carried:
                continue                                    # it is on the side its weight pulls it to already
            for _ in range(6):
                j = at[rb] + sg
                if not 0 <= j < len(tb["seq"]):
                    break
                T2 = pose(i); T2.update(tb["seq"][j][1])
                if clash(T2, tb["parts"], delta=0.25):
                    break
                at[rb] = j
                if j == tb["zero"] and rb not in carried:
                    break
        poses_at[i] = {rb: at[rb] for rb in at}
        for rb, j in at.items():
            log[rb].append((frames[i][0], tables[rb]["seq"][j][0]))
    def cannot(rb):
        # (a ring that has a gear's smooth face before it, a follower under a lid: said even when nothing at all
        # gave way - it was not, and the reply had only the pair that met)
        tb = tables.get(rb)
        if tb is None or not stuck[rb][1]:
            return None
        ks = sorted(tb["parts"])
        return dict(parts=list(dict.fromkeys(owners[k] for k in ks))[:8], n=len(ks), pushed_by=[owners[stuck[rb][0]]],
                    cannot_give_way=(f"pushed, it would have to {'swing' if tb['turn'] else 'slide'} on its joint - "
                                     f"and runs into {', '.join(stuck[rb][1])} as soon as it does: that is what "
                                     f"stops the motion, not the part that pushes"))
    jam_row = None
    if ring_jam is not None:
        ks_ = sorted(tables[ring_jam[1]]["parts"])
        jam_row = dict(parts=[owners[k] for k in ks_][:8], n=len(ks_), pushed_by=[owners[ring_jam[2]]],
                       can_go_no_further="pressed by what pushes it, with nowhere left to go along its joiner: "
                                         "the motion ends here",
                       _ring_stop=(owners[ks_[0]], owners[ring_jam[2]]))
        idx = [x for x in idx if x < ring_jam[0]]
    if not log:
        return (frames[:ring_jam[0]] if ring_jam is not None else frames), \
            [r_ for r_ in (cannot(rb) for rb in stuck) if r_] + ([jam_row] if jam_row else []), set()
    # only the points of the way that were looked at: there each pushed body stands where the contact puts it
    out_frames = []
    for i in idx:
        q, T, V = frames[i]
        T2 = dict(T)
        for rb, j in poses_at[i].items():
            T2.update(laid(tables[rb], j, T))
        out_frames.append((q, T2, V))
    rows, parts_all = [], set()
    for rb, lg in log.items():
        tb = tables[rb]
        vals = [v for _, v in lg]
        conv = (lambda v: round(math.degrees(v), 1)) if tb["turn"] else (lambda v: round(v, 1))
        ks = sorted(tb["parts"])
        parts_all |= set(ks)
        first = next((q for q, v in lg if abs(v) > 1e-9), lg[0][0])
        # how many times it was pushed off and came back to where it stood (a cam with two lobes lifts twice a turn)
        away = [abs(v) > (math.radians(0.5) if tb["turn"] else 0.5) for v in vals]
        times = sum(1 for i_, a_ in enumerate(away) if a_ and (i_ == 0 or not away[i_ - 1]))
        if rb in stuck and stuck[rb][1] and not any(away):
            rows.append(dict(parts=list(dict.fromkeys(owners[k] for k in ks))[:8], n=len(ks),
                             pushed_by=[owners[stuck[rb][0]]],
                             cannot_give_way=(f"pushed, it would have to {'swing' if tb['turn'] else 'slide'} on its joint - "
                                              f"and runs into {', '.join(stuck[rb][1])} as soon as it does: that is what "
                                              f"stops the motion, not the part that pushes")))
            continue
        rows.append(dict(parts=list(dict.fromkeys(owners[k] for k in ks))[:8], n=len(ks),
                         pushed_by=sorted({owners[k] for k in seen_by[rb]})[:4], from_=shown(first),
                         **({"swings": [conv(min(vals)), conv(max(vals))]} if tb["turn"] else
                            {"slides": [conv(min(vals)), conv(max(vals))]}),
                         ends_at=conv(vals[-1]), times=times,
                         **({"falls_back": True} if abs(tb["grav"]) >= (0.02 if tb["turn"] else 0.0004) else
                            {"stays_where_pushed": "a driving ring stays where it is put"} if tb.get("fine") else
                            {"stays_where_pushed": "nothing brings it back: it is balanced on its joint"}),
                         _log=list(lg), _turn=bool(tb["turn"])))
    rows += [r_ for r_ in (cannot(rb) for rb in stuck if rb not in log) if r_]
    if jam_row:
        mine_ = next((r_ for r_ in rows if r_.get("parts") == jam_row["parts"] and "_log" in r_), None)
        if mine_ is not None:                               # (the row of how far it went says it)
            mine_["can_go_no_further"], mine_["_ring_stop"] = jam_row["can_go_no_further"], jam_row["_ring_stop"]
        else:
            rows.append(jam_row)
    return out_frames, rows, parts_all


def _moved(ins, m):
    c = copy.copy(ins)
    c.m = m
    return c


def _moves_with_the_worm_still(g, m_, wa, wb, drv, hold=()) -> bool:
    """Can the driver move while the worm does not turn in its gear?"""
    o_, u_ = np.asarray(m_.oa, float), np.asarray(m_.ua, float)
    g.locks.append(("spin", wa, wb, o_, o_ + u_))
    g._null0 = None
    try:
        V, _ = g.velocity({}, drv, hold)
    except Exception:
        V = None
    finally:
        g.locks.pop()
        g._null0 = None
    return V is not None


def _behind_a_worm(whole, g, a, drv=None, hold=()):
    """The worm mesh that stands between body `a` and the worm's own shaft, if `a` is on its gear's side: the
    mesh's gear is reached from `a` without crossing the mesh, its worm is not.
    drv: the motion asked for. The worm holds it only if it cannot be made with the worm standing still in its
    gear: a steering pinion in a chassis that a worm runs out along a rack is on the rack's side of that worm,
    and turns all the same - nothing it moves asks the worm to turn (an official wheel loader's steering was
    "held by a worm" that only moves its rear body)."""
    for m_, wa, wb in whole.meshes:
        if m_.how != "worm" or wa not in g.col or wb not in g.col:
            continue
        adj = collections.defaultdict(set)
        for r_ in whole.rels:
            adj[r_.a].add(r_.b); adj[r_.b].add(r_.a)
        for m2, x_, y_ in whole.meshes:
            if m2 is not m_:
                adj[x_].add(y_); adj[y_].add(x_)
        seen_, todo_ = {a}, [a]
        while todo_:
            x_ = todo_.pop()
            for y_ in adj[x_]:
                if y_ not in seen_ and y_ in whole.col:
                    seen_.add(y_); todo_.append(y_)
        if wb in seen_ and wa not in seen_:
            if drv is not None and _moves_with_the_worm_still(g, m_, wa, wb, drv, hold):
                continue
            return m_
    return None


def _screw_stuck(mech, owners, sc) -> str | None:
    """Why an actuator's input cannot turn in the model as it stands, when it cannot: another actuator geared to
    it the other way round (two alike on mirror-image gearing: one would go out as the other comes in), or a
    load that cannot move."""
    def turns(g):
        if g is None or sc.a not in g.col:
            return False
        N, _ = g.null0()
        k = g.col[sc.a]
        return N.shape[1] > 0 and float(np.abs(N[k:k + 3]).max()) > 1e-7
    if turns(mech.group_of(sc.a)):
        return None
    gw = mech.whole_of(sc.a)
    if gw is None or sc.a not in gw.col or gw.n > 2400:
        return None

    def without(off):
        gw.screws_off = list(off)
        gw._null0 = None
        try:
            return turns(gw)
        finally:
            gw.screws_off = []
            gw._null0 = None
    if not without([sc]):
        return None                                         # held by something else than its own screw
    for x in gw.screws:
        if x is not sc and without([x]):
            return (f"it is geared to the actuator {owners[x.pc]} so that one would go out as the other comes in "
                    f"(their inputs are turned opposite ways - mirror-image gearing does that - and both have the "
                    f"same thread): put the bevel of one on the other side of its gear, or an idler gear in one drive")
    return ("what its piston pushes cannot move in the model as it stands: both ends of the actuator are held "
            "(drive() what it should move, with through_worm=True, to see what holds it)")


def _screw_turns(g, sc, T, V) -> float:
    """How fast a screw turns in its nut in the motion V (radians per unit of the driver)."""
    from .kinematics import LC, _unit
    (Ra, _), (Rb, _) = g._pose(T, sc.a), g._pose(T, sc.b)
    u = _unit(Ra @ sc.u + Rb @ sc.u)
    w = lambda b: (V[g.col[b]:g.col[b] + 3] / LC) if b in g.col else np.zeros(3)
    return float((w(sc.a) - w(sc.b)) @ u)


def _shafts(g) -> set:
    """The bodies of a group that are shafts: all that joins one to anything else lets it turn or slide on one
    and the same line - an axle in its bearings, a gear on its pin, a clutch ring on its joiner, the input of
    an actuator (a constant-velocity joint to the next shaft is let pass). A crank is none: its pin is on a
    second line. Nor is a beam on two hinges, a turntable with a boom on it, the carrier of a differential."""
    line, no = {}, set()
    for r in g.rels:
        if r.kind == "cv":
            continue
        for b in (r.a, r.b):
            if b not in g.col or b in no:
                continue
            if r.kind not in ("rev", "cyl", "pri") or r.u is None:
                no.add(b)
                continue
            u = np.asarray(r.u, float)
            u = u / max(float(np.linalg.norm(u)), 1e-12)
            p = np.asarray(r.p, float)
            if b not in line:
                line[b] = (p, u)
                continue
            p0, u0 = line[b]
            d = p - p0
            if float(np.linalg.norm(np.cross(u, u0))) > 1e-3 or float(np.linalg.norm(d - (d @ u0) * u0)) > 0.5:
                no.add(b)
    return {b for b in line if b not in no}


def _step_through_screws(g, drv, hold, stp: float) -> float:
    """The step of a turn that works a lead screw, where none was asked for. A linear actuator takes 27 turns
    of its input for its stroke: a degree of the input is a hundredth of a degree of what its piston moves, and
    the stick of an excavator went through its stroke in 1500 steps and 25 seconds. The step is the one that
    takes the fastest link through half a degree, and nothing that slides, or spins as it is carried along
    (the screw in its swinging actuator), further than half an LDU. A link is what turns about a line that
    passes half a stud or more from its middle; a shaft spinning where it stands goes nowhere, however fast.
    No shaft goes more than an eighth of a turn in a step, and the step is never finer than it was.
    (An eighth: a shaft that spins in something that swings - the input in its actuator - is not advanced
    exactly, and what a step is off by goes with its fourth power. At a quarter turn a step the driver's own
    count stood 0.011 degrees off the angle its joint had after the 20 turns of a stroke; at an eighth,
    under a thousandth.)
    (Half a degree, where a hinge driven itself goes a whole one: what the gears and the screw say is added
    up over each step, and an actuator that swings as it works rolls its input on the gear that turns it. At
    a degree a step the piston of a dump truck stood 0.004 LDU from where steps a hundred times finer put
    it, and the knob's angle at the bed's dead point was 271.7 for 271.4; at half a degree both agree.)"""
    from .kinematics import LC
    V, _ = g.velocity({}, drv, hold)
    if V is None or not any(abs(_screw_turns(g, sc, {}, V)) >= 1e-6 for sc in g.screws):
        return stp
    most, spin = float("inf"), 0.0
    for k in g.col.values():
        w_, v_ = V[k:k + 3] / LC, V[k + 3:k + 6]
        w, v = float(np.linalg.norm(w_)), float(np.linalg.norm(v_))
        spin = max(spin, w)
        if v <= 1e-6:
            continue
        across = float(np.linalg.norm(v_ - (v_ @ w_) * w_ / (w * w))) if w > 1e-9 else 0.0
        most = min(most, math.radians(0.5) / w if w > 1e-9 and across >= 10.0 * w else 0.5 / v)
    if spin > 1e-9:
        most = min(most, 0.25 * math.pi / spin)
    return max(stp, most) if math.isfinite(most) else stp


def _screws_in_the_way(g, drv, hold=()):
    """(the actuator that holds a motion, the actuators that go along as rigid links).
    A lead screw is turned from its input and never from its piston, any more than a worm from its gear: an
    actuator holds its load wherever its input leaves it. Of the screws a motion would turn, some are turned by
    their inputs - a crank, a gear train from the driver, a gear rolling on one that is held: with every screw
    let go and the pistons and the driver standing still, such an input cannot spin. An input that still can
    spin has nothing to turn it; its screw could only be pushed round by its piston, which it is not: that
    actuator stays the length it has. If the driver can move with those held rigid, it does (the tilt
    actuator of a loader swings along as the boom is raised, its knob turning idly); if not, the first of them
    is what holds it (the load itself was driven).
    All the screws of the motion are looked at together: one shaft geared to the two lift actuators of a boom
    turns both, and taken one at a time each was "held by the other" - with one piston standing still the boom
    cannot move, so the second screw cannot turn, so the shaft cannot: "locked", for the commonest arrangement
    there is (42009, 42030, 42043, 8043: paired actuators on one input).
    And it is asked again of the motion that is left with those rigid: an excavator's stick, pushed, could not
    turn on the boom - its own actuator a rigid link - and the motion that was left raised the whole arm on
    the boom's actuator instead, which the first motion had not touched: "done: -5 degrees", the boom's piston
    8.7 LDU out and the knob 280 degrees round, from a push on the stick. Asked again, that screw has nothing
    to turn it either, nothing is left, and the stick is held by its actuator."""
    if not g.screws:
        return None, []
    locks0 = list(g.locks)
    rigid, spun0, V = [], [], None
    try:
        for _ in range(len(g.screws) + 1):
            g.locks = locks0 + [("slide", sc.rel) for sc in rigid]
            g._null0 = None
            holder, more, spun, V = _screws_in_the_way_once(g, drv, hold, rigid, V)
            spun0 += [sc for sc in spun if not any(sc is x for x in spun0)]
            if holder is not None:
                # (what holds it: of the screws found idle, the first that a motion asked for would turn)
                return next((sc for sc in rigid + more if any(sc is x for x in spun0)), holder), []
            if not more:
                break
            rigid += more
    finally:
        g.locks = locks0
        g._null0 = None
    return None, rigid


def _screws_in_the_way_once(g, drv, hold, rigid, V):
    """One round of _screws_in_the_way. rigid: the screws found idle so far, their slides held (among g.locks);
    V: the motion that was left with them (None in the first round: the motion as asked).
    (the screw that holds what is left, the screws found idle in this round, those of them the motion turns,
    the motion that is left with these rigid too - or None)."""
    from .kinematics import LC, _unit
    if V is None:
        V, _ = g.velocity({}, drv, hold)
    if V is None:
        return None, [], [], None
    # (the screws the motion turns at its first instant, and those of the actuators it carries along: an
    # actuator that only swings with the boom at first - its input spinning with it, as costs least - is as
    # much a rigid link as one whose input rolls on a gear from the start. Left out, the bucket's actuator of
    # an excavator began to turn on its screw half way up the boom's raise and "came to the end of its
    # travel" there.)
    def goes(b):
        k_ = g.col.get(b)
        return k_ is not None and float(np.abs(V[k_:k_ + 6]).max()) > 1e-9
    left = [sc for sc in g.screws if sc.rel is not None and not any(sc is x for x in rigid)]
    spun = [sc for sc in left if abs(_screw_turns(g, sc, {}, V)) >= 1e-6]
    turning = spun + [sc for sc in left if not any(sc is x for x in spun) and (goes(sc.a) or goes(sc.b))]
    if not turning:
        return None, [], [], None
    # Whether an input can spin is asked of the mechanism - not of what focus() left of it to follow one
    # motion faster. The shafts that stood still in the motion as first found are held there, and the first
    # motion found lets a bystander's input roll on its gear rather than turn the train behind it (less
    # moves that way): with those shafts held, that input "could not spin", its screw counted as driven, and
    # the stick of an excavator stopped after 5 degrees because the bucket's actuator - drawn with its piston
    # in, its knob free - was "at the end of its travel".
    # And it is asked of the shafts alone, every link standing where it is: a boom that sags on a hinge its
    # actuator does not hold (the fault of one design) let the stick's input roll on the gear at the boom's
    # pivot - "it can spin" - and the knob geared to that very input then lifted the whole boom, the stick's
    # actuator a rigid link in it.
    locks0 = list(g.locks)
    eased_ = list(getattr(g, "eased", None) or [])
    g.locks = [lk for lk in g.locks if not any(lk is e for e in eased_)]
    n_ = len(g.locks)
    off_ = list(g.screws_off)
    shafts_ = _shafts(g)
    # (the driver stands still as a body, not as a joint: a boom moved by hand turns on the very shaft that
    # carries the bevels to the stick's actuator - "the boom's hinge does not turn" held that shaft to the
    # boom, the stick's input with it, and the stick's actuator passed for driven: at the end of its travel
    # before the boom had moved.)
    hold2 = list(hold) + [b for b in g.col if b not in shafts_] + [drv["a"]]
    g.screws_off = off_ + turning + rigid
    g.locks.extend(("slide", sc.rel) for sc in turning)
    g._null0 = None
    free = []
    try:
        J, _, G, _ = g.build({})
        N = g._null(np.vstack([J, G, g._hold_rows(hold2), g._held_rows({}, drv)]))
        for sc in turning:
            u = _unit(np.asarray(sc.u, float))
            row = np.zeros(g.n)
            for body, sg in ((sc.a, 1.0), (sc.b, -1.0)):
                if body in g.col:
                    row[g.col[body]:g.col[body] + 3] += sg * u / LC
            if N.shape[1] and float(np.linalg.norm(row @ N)) > 1e-6:
                free.append(sc)
    finally:
        del g.locks[n_:]
        g.screws_off = off_
        g._null0 = None
    if not free:
        g.locks = locks0
        g._null0 = None
        return None, [], [], None
    # with those as rigid links: can the driver move?
    g.locks.extend(("slide", sc.rel) for sc in free)
    g._null0 = None
    try:
        V3, _ = g.velocity({}, drv, hold)
    finally:
        g.locks = locks0
        g._null0 = None
    if V3 is None:
        return next((sc for sc in free if any(sc is x for x in spun)), free[0]), free, spun, None
    return None, free, spun, V3


def _behind_a_screw(g, drv, hold=()):
    """The actuator whose screw a motion would have to turn from the piston's end (see _screws_in_the_way)."""
    return _screws_in_the_way(g, drv, hold)[0]


def _overlap(s, scope, insts, P, x, y, delta=0.25) -> bool:
    """Do parts x and y cut more than half an LDU into each other at pose P? (Real parts are a few tenths of an
    LDU smaller than their drawings: up to there a drawn overlap is two parts touching.)"""
    from .collide import Collider
    col = Collider(lambda ins: scope.flat(ins.part), s.an.cache)
    return col.test(P[x], P[y], s.an._key(scope, insts[x].part), s.an._key(scope, insts[y].part), delta=delta) is not None


def _shift(insts, P, pair) -> float:
    """How far the two parts of a pair have moved against each other between the model as built and the pose
    P: the largest travel of a corner of either part's box, seen from the other."""
    x, y = pair
    rel0 = np.linalg.inv(insts[y].m) @ insts[x].m
    rel1 = np.linalg.inv(P[y].m) @ P[x].m
    c = np.array([[sx, sy, sz, 1.0] for sx in (-20, 20) for sy in (-20, 20) for sz in (-20, 20)])
    return float(np.linalg.norm((c @ rel0.T - c @ rel1.T)[:, :3], axis=1).max())


def _touching(s, mech, insts, pair, within=0.35) -> bool:
    """Are two parts in contact as built (their shrunk meshes within `within` LDU)?"""
    from .collide import Collider
    scope = mech.scope
    col = Collider(lambda ins: scope.flat(ins.part), s.an.cache)
    x, y = pair
    try:
        return col.distance(insts[x], insts[y], s.an._key(scope, insts[x].part), s.an._key(scope, insts[y].part)) <= within
    except Exception:
        return False


def _clearance(s, mech, insts, owners, rep, frames, sub, body_k, posed, shown, near=8.0, most=8) -> dict:
    """How close the moving parts come to the others along a motion: the smallest gap of each pair that comes
    within `near` LDU and is not joined, the closest first, with where on the way it is smallest."""
    from .collide import Collider
    scope = mech.scope
    col = Collider(lambda ins: scope.flat(ins.part), s.an.cache)
    keys = [s.an._key(scope, i.part) for i in insts]
    pk = lambda x, y: (min(x, y), max(x, y))
    joined = {pk(j.a, j.b) for j in rep.joints if j.kind != "align"}
    solid = np.array([i.role in ("part", "chain") for i in insts])
    best = {}
    sides = {}                                   # (moving body, axis) -> {side: (its part, the still part it slides along)}
    n = len(frames) - 1
    for i in sorted(set(int(round(x)) for x in np.linspace(0, n, min(12, n) + 1))):
        P = posed(frames[i][1])
        lo, hi = col.aabbs(P, keys)
        for ka in sub:
            cand = np.where(solid & (lo <= hi[ka] + near).all(1) & (hi >= lo[ka] - near).all(1))[0]
            for kb in cand:
                kb = int(kb)
                if kb == ka or body_k.get(kb) == body_k.get(ka) or pk(ka, kb) in joined or owners[ka] == owners[kb]:
                    continue
                if kb in sub and kb < ka:
                    continue
                d = col.distance(P[ka], P[kb], keys[ka], keys[kb])
                if d < near and (pk(ka, kb) not in best or d < best[pk(ka, kb)][0]):
                    best[pk(ka, kb)] = (d, frames[i][0])
                if d <= 0.25 and kb not in sub and i > 0:
                    # a still part it slides along: on which side of the moving part it lies (the axis on which
                    # their boxes just meet)
                    ov = np.minimum(hi[ka], hi[kb]) - np.maximum(lo[ka], lo[kb])
                    ax_ = int(np.argmin(ov))
                    if ov[ax_] < 1.0:
                        sg_ = 1 if (lo[kb][ax_] + hi[kb][ax_]) > (lo[ka][ax_] + hi[ka][ax_]) else -1
                        sides.setdefault((body_k.get(ka), ax_), {}).setdefault(
                            sg_, (owners[ka].split(".")[0], owners[kb].split(".")[0], (lo[ka] + hi[ka]) / 2))
    # (meshes are shrunk 0.1 LDU each: 0.2 is two faces sliding on each other, as neighbours on one pin do)
    touch = sum(1 for d, _ in best.values() if d <= 0.25)
    rows = [dict(a=owners[x], b=owners[y], gap_ldu=round(d - 0.2, 1), at=shown(q))
            for (x, y), (d, q) in sorted(best.items(), key=lambda kv: kv[1][0]) if d > 0.25][:most]
    # which pairs slide on each other: by top-level part (a cabin against a spoke is one line, not nine), those
    # between two bodies that move differently first - that is where there is rubbing
    rub = collections.Counter()
    for (x, y), (d, _) in best.items():
        if d <= 0.25:
            rub[tuple(sorted((owners[x].split(".")[0], owners[y].split(".")[0])))] += 1
    # what moves between two still parts with no room on either side: drawn, it slides; built, it rubs or binds
    def swept_far(b_, v_):
        # a shaft's bush or gear turning against the face of its bearing is how shafts are held: what counts is
        # a part that slides, or that swings past the still faces well out from its axis (a deck between towers)
        T_ = frames[-1][1].get(b_)
        if T_ is None:
            return False
        R_, t_ = T_
        ang = math.acos(max(-1.0, min(1.0, (float(np.trace(R_)) - 1) / 2)))
        if ang < math.radians(1.0):
            return True
        w = np.array([R_[2, 1] - R_[1, 2], R_[0, 2] - R_[2, 0], R_[1, 0] - R_[0, 1]])
        if float(np.linalg.norm(w)) < 1e-9:
            return True
        u = w / float(np.linalg.norm(w))
        p0 = np.linalg.lstsq(np.eye(3) - R_, t_, rcond=None)[0]
        arm = lambda c: float(np.linalg.norm((c - p0) - u * float((c - p0) @ u)))
        return max(arm(v_[1][2]), arm(v_[-1][2])) > 30.0
    tight = [dict(moving=[v_[1][0], v_[-1][0]] if v_[1][0] != v_[-1][0] else [v_[1][0]], between=[v_[-1][1], v_[1][1]],
                  across="xyz"[ax_]) for (b_, ax_), v_ in sides.items() if 1 in v_ and -1 in v_ and swept_far(b_, v_)][:6]
    return dict(closest=rows, sliding_face_to_face=touch,
                **({"sliding_pairs": [dict(a=a_, b=b_, faces=n_) for (a_, b_), n_ in rub.most_common(12)]} if rub else {}),
                **({"no_play_between": dict(
                    rows=tight, what="these move between two still parts with no room on either side (face on face "
                                     "both ways across the axis named): in the drawing they slide, built from real "
                                     "parts they rub and may bind - leave half a plate on one side, or make the "
                                     "moving part a stud narrower")} if tight else {}),
                note=f"the smallest gaps under {near:g} LDU between a moving part and another it is not joined to, "
                     f"looked at twelve points of the motion")


def _ids_of(owners, group) -> list:
    g = {group} if isinstance(group, str) else set(group)
    return [k for k, o in enumerate(owners) if o in g or o.split(".")[0] in g]


def gap_between(s, insts, owners, scope, a, b, P=None) -> float | None:
    """The free space between two parts or two groups of parts: the smallest distance between their surfaces
    (LDU; 0 when they touch or overlap). P: the instances at another pose."""
    from .collide import Collider
    col = Collider(lambda ins: scope.flat(ins.part), s.an.cache)
    P = insts if P is None else P
    ka, kb = _ids_of(owners, a), _ids_of(owners, b)
    if not ka or not kb:
        return None
    best = np.inf
    for x in ka[:40]:
        for y in kb[:40]:
            if x == y:
                continue
            d = col.distance(P[x], P[y], s.an._key(scope, insts[x].part), s.an._key(scope, insts[y].part))
            best = min(best, d)
    # (meshes are shrunk 0.1 LDU each)
    return None if not np.isfinite(best) else round(max(0.0, float(best) - 0.2), 1)


def _point_of(s, insts, owners, ref, model=None):
    """A connector named "p31:c7" as (instance index, its place in that part's own frame)."""
    rid = ref.rsplit(":", 1)[0]
    at = np.asarray(s.conn_row(ref.replace(":c", ":"), model)["at"], float)
    k = next((k for k, o in enumerate(owners) if o == rid), None)
    if k is None:
        raise KeyError(f"no part {rid!r}")
    return k, np.linalg.solve(insts[k].m[:3, :3], at - insts[k].m[:3, 3])


def _watch(s, mech, insts, owners, frames, posed, shown, pairs, most=13) -> list:
    """The gap between chosen pairs of parts along a motion: at its start, at its end, and where it is least
    and most on the way (looked at `most` points). A pair of connectors ("p31:c7", "p34:c7") is followed as
    the distance between those two points instead - the tips of two jaws."""
    n = len(frames) - 1
    idx = sorted(set(int(round(x)) for x in np.linspace(0, n, min(most - 1, n) + 1))) if n > 0 else [0]
    poses = {i: posed(frames[i][1]) for i in idx}
    out = []
    ground_y = [None]

    def up(y):
        """Studs above the ground: the lowest point of the model as it stands (y is down)."""
        if ground_y[0] is None:
            from .collide import Collider
            col = Collider(lambda ins: mech.scope.flat(ins.part), s.an.cache)
            hi_ = col.aabbs(insts, [s.an._key(mech.scope, i_.part) for i_ in insts])[1]
            hi_ = hi_[np.isfinite(hi_).all(1)]
            ground_y[0] = float(hi_[:, 1].max()) if len(hi_) else 0.0
        return round((ground_y[0] - float(y)) / 20.0, 2)

    def one(ref):
        """One part, or one connector of a part, followed: where it is at the start and at the end, and how
        high it comes on the way. (The tip of a loader's bucket at full lift, a crane's hook: worked out by
        hand from the saved file, pose by pose, where a brief gives the height to reach.)"""
        if ":" in ref:
            k, loc = _point_of(s, insts, owners, ref)
            pts = [(shown(frames[i][0]), poses[i][k].m[:3, :3] @ loc + poses[i][k].m[:3, 3]) for i in idx]
            row = dict(point=ref, measured="the connector's centre")
            tops = [(q, float(pt[1])) for q, pt in pts]
        else:
            ks = _ids_of(owners, ref)
            if not ks:
                raise KeyError(f"no part {ref!r}")
            from .collide import Collider
            col = Collider(lambda ins: mech.scope.flat(ins.part), s.an.cache)
            keys = [s.an._key(mech.scope, insts[k_].part) for k_ in ks]
            boxes = []
            for i in idx:
                lo_, hi_ = col.aabbs([poses[i][k_] for k_ in ks], keys)
                ok_ = np.isfinite(lo_).all(1)
                boxes.append((lo_[ok_].min(0), hi_[ok_].max(0)))
            k = ks[0]
            pts = [(shown(frames[i][0]), poses[i][k].m[:3, 3]) for i in idx]
            row = dict(part=ref, measured="the part's own origin (`at`) and the box it takes up; heights are of its top",
                       box_at_start=[_r(boxes[0][0], 1), _r(boxes[0][1], 1)], box_at_end=[_r(boxes[-1][0], 1), _r(boxes[-1][1], 1)],
                       lowest_point_studs_above_the_ground=dict(start=up(boxes[0][1][1]), end=up(boxes[-1][1][1])))
            tops = [(shown(frames[i][0]), float(bx[0][1])) for i, bx in zip(idx, boxes)]
        hi_q, hi_y = min(tops, key=lambda v: v[1])
        lo_q, lo_y = max(tops, key=lambda v: v[1])
        far = max(pts, key=lambda v: float(np.linalg.norm(v[1] - pts[0][1])))
        row.update(at_start=_r(pts[0][1], 1), at_end=_r(pts[-1][1], 1),
                   moved_ldu=round(float(np.linalg.norm(pts[-1][1] - pts[0][1])), 1),
                   furthest_from_start=dict(ldu=round(float(np.linalg.norm(far[1] - pts[0][1])), 1), at=far[0]),
                   studs_above_the_ground=dict(start=up(tops[0][1]), end=up(tops[-1][1]),
                                               most=dict(studs=up(hi_y), at=hi_q), least=dict(studs=up(lo_y), at=lo_q)))
        return row
    for pr in pairs or []:
        if isinstance(pr, str) or (isinstance(pr, (list, tuple)) and len(pr) == 1 and isinstance(pr[0], str)):
            ref = pr if isinstance(pr, str) else pr[0]
            try:
                out.append(one(ref))
            except (KeyError, IndexError, ValueError) as e:
                out.append(dict(watched=ref, error=str(e.args[0] if e.args else e)))
            continue
        try:
            a, b = pr
        except Exception:
            out.append(dict(pair=pr, error="watched: a pair [a, b] - two part ids, two lists of ids, or two "
                                           "connectors - or one part id or connector by itself (where it goes)"))
            continue
        if isinstance(a, str) and isinstance(b, str) and ":" in a and ":" in b:
            try:
                (ka, la), (kb, lb) = _point_of(s, insts, owners, a), _point_of(s, insts, owners, b)
            except (KeyError, IndexError, ValueError) as e:
                out.append(dict(a=a, b=b, error=str(e)))
                continue
            vals = []
            for i in idx:
                P = poses[i]
                pa = P[ka].m[:3, :3] @ la + P[ka].m[:3, 3]
                pb = P[kb].m[:3, :3] @ lb + P[kb].m[:3, 3]
                vals.append((shown(frames[i][0]), round(float(np.linalg.norm(pa - pb)), 1)))
            lo = min(vals, key=lambda v: v[1])
            hi = max(vals, key=lambda v: v[1])
            st = lambda g: dict(ldu=g, studs=round(g / 20, 2))
            out.append(dict(a=a, b=b, measured="between the two connectors' centres",
                            distance_at_start=st(vals[0][1]), distance_at_end=st(vals[-1][1]),
                            least=dict(**st(lo[1]), at=lo[0]), most=dict(**st(hi[1]), at=hi[0])))
            continue
        vals = [(shown(frames[i][0]), gap_between(s, insts, owners, mech.scope, a, b, poses[i])) for i in idx]
        if vals[0][1] is None:
            out.append(dict(a=a, b=b, error="no such part"))
            continue
        lo = min(vals, key=lambda v: v[1])
        hi = max(vals, key=lambda v: v[1])
        st = lambda g: dict(ldu=g, studs=round(g / 20, 2))
        row = dict(a=a, b=b, gap_at_start=st(vals[0][1]), gap_at_end=st(vals[-1][1]),
                   least=dict(**st(lo[1]), at=lo[0]), most=dict(**st(hi[1]), at=hi[0]))
        inner = [x for x in (a, b) if isinstance(x, str) and "." in x]
        if inner:
            # one part of a placed submodel was named (a figure's head): the whole of it may come nearer
            row["note"] = (f"{inner[0]} is one part of the placed submodel {inner[0].split('.')[0]}: watch "
                           f"'{inner[0].split('.')[0]}' for the nearest of all its parts (a figure's helmet, not its head)")
        out.append(row)
    return out


def _why_locked(g, drv, hold=()):
    """Which single joint or mesh, taken away, would let the driver move."""
    out = []
    if g.n > 600:
        return out
    J, _, G, _ = g.build({})
    H = g._hold_rows(hold)
    d = g.driver_row({}, drv)
    free = lambda A: float(np.linalg.norm(g._null(A).T @ d)) > 1e-7
    pos = 0
    spans = []
    for r, nrow in zip(g.rels, g.rel_rows()):
        spans.append((pos, pos + nrow, r))
        pos += nrow
    for i, (m, a, b) in enumerate(g.meshes):
        if free(np.vstack([J, np.delete(G, i, axis=0), H])):
            out.append(("mesh", m))
    for lo, hi, r in spans:
        if r is drv.get("rel"):
            continue
        if free(np.vstack([np.delete(J, np.s_[lo:hi], axis=0), G, H])):
            out.append(("joint", r))
        if len(out) >= 6:
            break
    return out


def _mat(T):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = T[0], T[1]
    return M


def speeds(s, part, model=None) -> dict:
    """Turning speed of every body per turn of `part` (the model as built): {a part of the body: speed}."""
    mech, insts, owners, rep, mname = build(s, model)
    k = _index(owners, part)
    a = mech.body_of(k) if k is not None else None
    g = mech.group_of(a) if a is not None else None
    if g is None:
        return {}
    cands = [d for d in g.drivers() if a in (d["a"], d["b"]) and d["mode"] == "turn"]
    if not cands:
        return {}
    drv = dict(cands[0], a=a, b=cands[0]["b"] if cands[0]["a"] == a else cands[0]["a"])
    V, _ = g.velocity({}, drv)
    if V is None:
        return {}
    out = {}
    for b, tw in g.twists({}, V).items():
        d = describe_twist(*tw)
        if d[0] in ("turns", "screws"):
            out[owners[min(mech.body_parts[b])]] = round(d[3], 4)
    return out


def sheet(s, insts, scope, poses, labels, path, moving=None, lat=30.0, lon=45.0, size=(520, 400)) -> str:
    """One picture of a motion: the model at several poses side by side, the moving parts in full colour."""
    from PIL import Image, ImageDraw
    from .render import View
    from .session import _renderer
    pts = []
    for P in poses:
        for ins in P:
            f = scope.flat(ins.part)
            if f is not None and len(f.tris):
                lo, hi = f.bbox()
                c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                pts.append(c @ ins.m[:3, :3].T + ins.m[:3, 3])
    pts = np.vstack(pts)
    box = np.array([[x, y, z] for x in (pts[:, 0].min(), pts[:, 0].max()) for y in (pts[:, 1].min(), pts[:, 1].max())
                    for z in (pts[:, 2].min(), pts[:, 2].max())])
    imgs = [_renderer(s).render(P, scope, None, size=size, view=View(lat, lon), bbox=box,
                                highlight=moving, others="dim", ambient=0.6, glass=True) for P in poses]
    cols = 2 if len(imgs) > 2 else len(imgs)
    rows = (len(imgs) + cols - 1) // cols
    w, h = imgs[0].width, imgs[0].height + 20
    out = Image.new("RGB", (cols * w + 6 * (cols - 1), rows * h + 6 * (rows - 1)), "white")
    dr = ImageDraw.Draw(out)
    for k, (im, lab) in enumerate(zip(imgs, labels)):
        x, y = (k % cols) * (w + 6), (k // cols) * (h + 6)
        out.paste(im.convert("RGB"), (x, y + 20))
        dr.text((x + 6, y + 4), lab, fill=(0, 0, 0))
    out.save(path)
    return str(path)


def film(s, insts, scope, poses, path, moving=None, lat=30.0, lon=45.0, size=(560, 420), ms=70) -> str:
    """An animated GIF of a motion, for a person to watch (the moving parts in full colour)."""
    from .render import View
    from .session import _renderer
    pts = []
    for P in poses[:: max(1, len(poses) // 6)]:
        for ins in P:
            f = scope.flat(ins.part)
            if f is not None and len(f.tris):
                lo, hi = f.bbox()
                c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                pts.append(c @ ins.m[:3, :3].T + ins.m[:3, 3])
    pts = np.vstack(pts)
    box = np.array([[x, y, z] for x in (pts[:, 0].min(), pts[:, 0].max()) for y in (pts[:, 1].min(), pts[:, 1].max())
                    for z in (pts[:, 2].min(), pts[:, 2].max())])
    imgs = [_renderer(s).render(P, scope, None, size=size, view=View(lat, lon), bbox=box, highlight=moving,
                                others="dim", ambient=0.6, glass=True).convert("P", palette=1) for P in poses]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=ms, loop=0)
    return str(path)


def drive(s, part, by=360.0, about=None, slide=False, hold=None, ground=None, model=None, step=None,
          stop_at_contact=True, collisions=True, apply=False, samples=24, picture=None, lat=30.0, lon=45.0,
          clearance=False, animation=None, push=False, through_worm=False, label0=0.0, watch=None,
          budget=90.0, axis=None, hang=True, picture_at=None, probe=None, settle_most=90, rolling=False,
          slide_parts=()) -> dict:
    """Turn (or slide) the body `part` belongs to and follow everything that moves with it. budget: seconds
    after which it stops where it has got to and says so (a reply that comes late is a reply lost).
    rolling: the wheels that stand on the table are tied to it - the model pushed along (_road_meshes).
    settle_most: how many frames of a long sweep the costly settling looks at - what hangs, what slides on
    a string (each a contact search); the frames are thinned to that many (90: a reply; more for drawing).
    probe: a function handed the frames of the motion as it was followed, for a look of its own
    (stop_places()). slide_parts: parts that slide on two or more parallel shafts at once, a body of their own
    (build()): a part asked to slide that is one piece with its frame by such shafts alone is driven so."""
    import time as _time
    t_start = _time.time()
    try:
        mech, insts, owners, rep, mname = build(s, model, ground, rolling=rolling, slide_parts=slide_parts)
    except ValueError as e_:
        if not rolling:
            raise
        return dict(error=str(e_))
    # the time is for following the motion. Working out what the model's joints are comes first and is kept
    # for the session; on 2,600 parts it takes a minute and more, and counted against the budget it left the
    # first drive of a session nothing - "0.0 degrees done, the 90 seconds ran out" for every function of 42009
    t_built = _time.time() - t_start
    t_end = max(t_start + float(budget), _time.time() + 0.5 * float(budget)) if budget else None
    scope = mech.scope
    k = _index(owners, part)
    if k is None:
        raise KeyError(f"no part {part!r}")
    if not about or (_index(owners, about) is not None and owners[_index(owners, about)] == owners[k]):
        # an actuator that is one part in the file: turning "it" (against itself) is turning its input,
        # sliding it its piston
        k2 = next(((sc.pb if slide else sc.pa) for sc in mech.screws if owners[sc.pa] == owners[k] == owners[sc.pb]), None)
        if k2 is not None:
            k, about = k2, None
    if mech.is_pin(k):
        host = mech.body_of(k)
        return dict(error=f"{part} is a pin or axle that only turns in its holes: turning it moves nothing. Drive a "
                          f"part that is fixed on it, or one of the parts it joins.",
                    rides_in=[owners[x] for x in mech.body_parts.get(host, [])[:6]])
    a = mech.body_of(k)
    if a is None:
        return dict(error=f"{part} is not joined to anything that could guide it")
    # (a part that hangs on one pin with faces in its way both ways is one piece with what it hangs on: say so
    # where that is why it cannot be moved by itself)
    held_ = next((h for h in getattr(mech, "held_by_faces", ()) if k in h["parts"]), None)
    held_note = {} if held_ is None else dict(held_by_faces=dict(
        hangs_on=held_["hangs_on"], against=held_["against"], in_the_way=held_["in_the_way"]))
    held_text = "" if held_ is None else (
        f"{part} hangs on {held_['hangs_on']} by one pin or axle and cannot swing on it: the parts in its way "
        f"(in_the_way: one list for each way round) stop it at once. It turns about that line only as "
        f"{held_['against']} does")
    if a in mech.grounds:
        if k in mech.motors and not slide:
            # a motor built into the frame: "drive the motor" is its output turning - the one axle in its hole
            outs = []
            for r_ in mech.rels:
                if r_.kind == "rev" and k in (r_.pa, r_.pb):
                    o_ = r_.pb if r_.pa == k else r_.pa
                    if mech.body_of(o_) != a and o_ not in outs:
                        outs.append(o_)
            if len(outs) == 1:
                d_ = drive(s, owners[outs[0]], by=by, about=about, slide=slide, hold=hold, ground=ground, model=model,
                           step=step, stop_at_contact=stop_at_contact, collisions=collisions, apply=apply,
                           samples=samples, picture=picture, lat=lat, lon=lon, clearance=clearance,
                           animation=animation, push=push, through_worm=through_worm, label0=label0, watch=watch,
                           budget=budget, axis=axis, hang=hang, picture_at=picture_at, probe=probe,
                           settle_most=settle_most, rolling=rolling)
                if isinstance(d_, dict):
                    d_ = dict(motor=f"{part} is a motor fixed in the frame: what is turned is the axle in its "
                                    f"output, {owners[outs[0]]}", **d_)
                return d_
        # (what makes it one piece with the frame, where that may well be a slip: two lines at once, an axle in
        # a cross hole - a carousel's crank, its handle's pin down in the plate under it; round 33)
        hb_ = _why_rigid(mech, owners, k)
        par_ = ""
        if slide and hb_ and hb_.get("joins"):
            # (held on lines that all run one way - two axles through a block, in round holes of the frame: an
            # outrigger that slides out. Along them it would slide; a slide on two shafts at once is not
            # simulated, and the mobile crane's designer checked its outriggers' two ends as built; round 33)
            us_ = [np.asarray(l_["about"], float) for l_ in hb_["joins"][0]["lines"] if "about" in l_]
            if len(us_) >= 2 and all(float(np.linalg.norm(np.cross(us_[0], u_))) < 1e-3 for u_ in us_[1:]):
                if not slide_parts:
                    # it slides along them: a body of its own, to where a shaft would come out of its hole
                    # (round 34; "not simulated - build it at both ends of its travel and check each" before)
                    shafts_ = _on_parallel_shafts(s, model, ground, part)
                    if shafts_ is not None:
                        d2_ = drive(s, part, by=by, about=about, slide=slide, hold=hold, ground=ground, model=model,
                                    step=step, stop_at_contact=stop_at_contact, collisions=collisions, apply=apply,
                                    samples=samples, picture=picture, lat=lat, lon=lon, clearance=clearance,
                                    animation=animation, push=push, through_worm=through_worm, label0=label0,
                                    watch=watch, budget=budget, axis=axis, hang=hang, picture_at=picture_at,
                                    probe=probe, settle_most=settle_most, slide_parts=(part,))
                        if isinstance(d2_, dict):
                            return dict(on_parallel_shafts=shafts_, **d2_)
                        return d2_
                par_ = (f" Its lines run the same way, {[round(float(v), 3) for v in us_[0]]}: along them it would "
                        f"slide, but taken so it is still held to the frame by more than these shafts.")
        gk_ = _index(owners, ground) if ground else None
        if gk_ is not None and mech.body_of(gk_) == a:
            # (the ground given is what it is one piece with: "pass ground=" again was no answer - a mobile
            # crane's outrigger block, driven with ground= a wheel holder and then an axle of the chassis, was
            # told to pass ground= each time; round 33. What holds it to that ground is said, whatever it is)
            return dict(error=f"{part} is one rigid body with the ground given, {ground} ({len(mech.all_parts(a))} "
                              f"parts): nothing lets it move against it. `held_by`: what holds it to the frame - a "
                              f"part that should slide or turn needs a joint that lets it (round holes, an axle "
                              f"not fixed at both ends)." + par_,
                        **({"held_by": hb_} if hb_ else {}))
        if hb_ and not ("joins" in hb_ or any(h_["joint"] == "axle" for h_ in hb_.get("fixed_by", ()))):
            hb_ = None
        return dict(error=f"{part} is part of the frame (its assembly's largest rigid body, {len(mech.all_parts(a))} "
                          f"parts): it is what everything else moves against. If it is the frame that should "
                          f"move, pass ground=<a part that stays still>." +
                          (" (A motor: drive the axle in its output.)" if k in mech.motors else "") + par_,
                    **({"held_by": hb_} if hb_ else {}))
    g = mech.group_of(a)
    rigid = g is None
    strained = []                               # (the joints that come off where it binds: below)
    if rigid and slide and a in getattr(mech, "before_held", {}):
        # play along a shaft's holes, in a model where what stands between faces was held too (_settle): the
        # shaft stands in no group since - asked for by name it is moved in the one it was in
        g, rigid = mech.before_held[a], False
    if rigid:
        g = mech.whole_of(a)            # rigid with the frame by the numbers: still say what holds it
        if g is not None and a in getattr(g, "idle", ()):
            # (not "held rigid": a shaft with nothing but bushes on it turns - and that is all it does)
            with_ = [owners[x] for x in mech.all_parts(a) if owners[x] != part][:6]
            return dict(error=f"{part} only spins about its own line" +
                              (f", with {', '.join(with_)} fixed to it" if with_ else "") +
                              ": nothing holds it, and turning it moves nothing else - slim as a bush all round, it "
                              "does not even show that it turned. mechanism() leaves such spins out "
                              "(idle_spins_ignored). Drive a part that is geared or linked to something.",
                        spins_idle=True)
    if g is None:
        return dict(error=held_text or f"{part} has no joint that lets it turn or slide", **held_note)
    mode = "slide" if slide else "turn"
    cands = [d for d in g.drivers() if a in (d["a"], d["b"])]
    other = lambda d: d["b"] if d["a"] == a else d["a"]
    pool = [d for d in cands if d["mode"] == mode]
    if about is not None:
        kb = _index(owners, about)
        if kb is None:
            raise KeyError(f"no part {about!r}")
        if mech.is_pin(kb):
            o = insts[kb].m[:3, 3]
            dist = lambda d: float(np.linalg.norm((o - d["p"]) - d["u"] * float((o - d["p"]) @ d["u"])))
            pool = [d for d in pool if dist(d) <= 2.5]
        else:
            # (the pieces of a part LDraw gives as one assembly have the one id: a shock absorber's piston
            # slides "about" its own cylinder - mechanism() names that motion so, and it was answered "p38 has
            # no joint that lets it slide against p38")
            bbs = {mech.body_of(x) for x, o in enumerate(owners) if o == owners[kb]} - {a, None}
            pool = [d for d in pool if other(d) in (bbs or {mech.body_of(kb)})]
    else:
        # (asked to slide, with no word against what: a piston's stroke in its cylinder before play along a
        # shaft - the rod of 42043's boom cylinder "slid" along the pin at its far end, and the crane slewed)
        pool.sort(key=lambda d: (not (mode == "slide" and getattr(d.get("rel"), "lim", None) is not None),
                                 other(d) not in mech.grounds))
    if axis is not None:
        # a ball joint turns about any axis through its centre: the one asked for
        u_ax = np.asarray(axis, float).reshape(-1)
        if u_ax.shape != (3,) or float(np.linalg.norm(u_ax)) < 1e-9:
            return dict(error="axis: three numbers, the direction of the axis to turn about ([0, 1, 0]: the upright)")
        balls = [d for d in pool if d.get("ball")]
        if not balls:
            return dict(error=f"{part} sits on no ball joint" + (f" with {about}" if about else "") + ": axis= chooses the "
                              f"axis a ball joint is turned about; every other joint turns about its own",
                        its_joints=[dict(about=o, mode=m_) for o, m_ in
                                    sorted({(_drive_id(mech, owners, dict(d, a=a, b=other(d)))[1], d["mode"]) for d in cands})[:8]])
        pool = [dict(balls[0], u=u_ax / float(np.linalg.norm(u_ax)))]
    if not pool:
        opts = sorted({(_drive_id(mech, owners, dict(d, a=a, b=other(d)))[1], d["mode"]) for d in cands})
        return dict(error=f"{part} has no joint that lets it {mode}" + (f" against {about}" if about else ""),
                    its_joints=[dict(about=o, mode=m_) for o, m_ in opts[:8]])
    drv = dict(pool[0], a=a, b=other(pool[0]))
    hold_b = []
    for h in hold or []:
        kh = _index(owners, h)
        bh = mech.body_of(kh) if kh is not None else None
        if bh is None:
            raise KeyError(f"no part {h!r} to hold")
        if bh == a:
            return dict(error=f"{h} is on the body being driven")
        hold_b.append(bh)
    amount = math.radians(by) if mode == "turn" else float(by)
    stp = math.radians(step) if (step and mode == "turn") else (step or (math.radians(1.0) if mode == "turn" else 0.5))
    if abs(amount) / stp > 1500:
        stp = abs(amount) / 1500
    whole = mech.whole_of(a) or g
    part_id, against = _drive_id(mech, owners, drv)
    unit = "degrees" if mode == "turn" else "ldu"
    shown = lambda q: round(math.degrees(q), 1) if mode == "turn" else round(q, 2)
    head = dict(part=part, against=against, mode=mode, axis=_r(drv["u"], 3), through=_r(drv["p"], 1))
    if mode == "turn":
        # which way round a positive `by` is, for someone looking at the model (the right-hand rule about
        # `axis`, said as a hand on a crank needs it)
        try:
            u_ = np.asarray(drv["u"], float)
            i_ = int(np.argmax(np.abs(u_)))
            if abs(u_[i_]) > 0.85:
                pos_ = u_[i_] > 0
                side_ = {"-y": "above", "+y": "below"}.get(("-" if pos_ else "+") + "xyz"[i_],
                                                           "the " + ("-" if pos_ else "+") + "xyz"[i_] + " side")
                head["positive_is"] = (f"clockwise seen from {side_} (looking along {'+' if pos_ else '-'}{'xyz'[i_]}); "
                                       f"a negative `by` the other way round")
        except Exception:
            pass
    if drv.get("bends"):
        head["on_a_ball"] = ("a constant-velocity joint: it bends about any axis across its shaft (axis=[x, y, z] "
                             "chooses another); its spin goes over to the other shaft")
    elif drv.get("ball"):
        head["on_a_ball"] = "it turns about any axis through the ball's centre: axis=[x, y, z] chooses another"
    if against == part_id:
        r_ = drv["rel"]
        pa_, pb_ = (r_.pa, r_.pb) if mech.body_of(r_.pa) == drv["a"] else (r_.pb, r_.pa)
        if pa_ != pb_:
            # (two pieces of one part LDraw gives whole - a turntable 3680c01's top on its base, a shock
            # absorber's piston in its cylinder: the one id, and it was said "nothing holds this shaft")
            nm_ = lambda k_: str(insts[k_].part).replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".dat")
            head["note"] = (f"{against} is one part in pieces: its {nm_(pa_)} "
                            f"{'turns' if mode == 'turn' else 'slides'} on its {nm_(pb_)}")
        else:
            head["against"] = None
            head["note"] = "nothing holds this shaft: it is taken to turn in place"
    hangers = []
    tethers, geoms = {}, []
    if rigid:
        frames, why = [], "rigid"
    else:
        if axis is not None and drv.get("ball") and not drv.get("bends"):
            # about the axis asked for, and no other. A ball joint leaves the two turns across that axis free,
            # and the least motion with "one degree about x" in it may be mostly a twist about the part's own
            # length: a gear lever leaned 28 degrees into its lane and then driven about x spun on its ball -
            # its foot went a quarter LDU where the lever's swing takes it three, and "9 degrees" of that
            # jammed it in its ring's groove. Held to the one axis - unless that locks it (a link between
            # two balls goes where its other end lets it)
            try:
                u0_ = np.asarray(drv["u"], float) / float(np.linalg.norm(drv["u"]))
                e1_ = np.cross(u0_, [1.0, 0.0, 0.0] if abs(u0_[0]) < 0.9 else [0.0, 1.0, 0.0])
                e1_ = e1_ / float(np.linalg.norm(e1_))
                e2_ = np.cross(u0_, e1_)
                p_ = np.asarray(drv["p"], float)
                g2_ = g.sub(set(g.col))
                g2_.locks = list(g2_.locks) + [("spin", a, drv["b"], p_, p_ + e1_), ("spin", a, drv["b"], p_, p_ + e2_)]
                g2_._null0 = None
                if g2_.velocity({}, drv, hold_b)[0] is not None:
                    g = g2_
            except Exception:
                pass
        g_kept = g
        g = g.focus(drv, hold_b)
        if g.held and not any(drv.get("rel") is r_ for r_ in g.held):
            # held only by a spring - or by the air in a cylinder: it is moved against that, since it was asked
            # for. (A wishbone on its shock absorber answered "held rigid" unless the shock's own piston was
            # the part driven; what a designer asks is how far the wheel goes up and down.) Looked at here and
            # a little way on each way: a strut drawn in line with its arm's pivot lets the arm go for an
            # instant and locks it a degree on
            h_ = math.radians(2.0) if mode == "turn" else 0.5

            def goes_(gx):
                V_ = gx.velocity({}, drv, hold_b)[0]
                if V_ is None:
                    return [None, None]
                got_ = []
                for sg_ in (1.0, -1.0):
                    T_, err_ = gx.project(gx.advance({}, V_, sg_ * h_), drv, hold_b)
                    got_.append(T_ if err_ <= 0.3 and gx.velocity(T_, drv, hold_b)[0] is not None else None)
                return got_
            p0_ = goes_(g)
            if None in p0_:
                g2 = g_kept.sub(set(g_kept.col))
                held0 = list(g2.held)
                g2.held = []
                p2_ = goes_(g2)

                def slid_(r_, T_):
                    Ra_, ta_ = g2._pose(T_, r_.a)
                    Rb_, tb_ = g2._pose(T_, r_.b)
                    return abs(float(((Ra_ @ r_.p + ta_) - (Rb_ @ r_.p + tb_)) @ (Rb_ @ r_.u)))
                moved_ = [r_ for r_ in held0 if any(T_ is not None and slid_(r_, T_) > 1e-3 for T_ in p2_)]
                if moved_ and sum(T_ is not None for T_ in p2_) > sum(T_ is not None for T_ in p0_):
                    g2.let_go = moved_
                    g2.held = [r_ for r_ in held0 if not any(r_ is m_ for m_ in moved_)]
                    if None not in goes_(g2) or sum(T_ is not None for T_ in goes_(g2)) > sum(T_ is not None for T_ in p0_):
                        g = g2.focus(drv, hold_b)
                        head["against_springs"] = dict(
                            what="a spring (a shock absorber) or the air in a cylinder holds this where it stands: "
                                 "it is moved here against that, because it was asked for. The travel ends where "
                                 "the piston is fully in or fully out (`limit`)",
                            pistons=[dict(piston=owners[r_.pa], cylinder=owners[r_.pb]) for r_ in moved_[:6]])
        if mode == "slide" and drv.get("rel") is not None and any(lk[0] == "slide" and lk[1] is drv["rel"] for lk in g.locks):
            # a shaft's slide along its holes is held still as play while other things are driven - but asked
            # for by name it is what is to be moved: a follower lifted by hand to see how far it goes (mechanism()
            # called it "free toward ...", and this answered "locked")
            if g is g_kept:
                g = g_kept.sub(set(g_kept.col))             # (a group of its own: the kept mechanism keeps its lock)
            locks_ = list(g.locks)
            g.locks = [lk for lk in g.locks if not (lk[0] == "slide" and lk[1] is drv["rel"])]
            g._null0 = None
            if _slides_as_held(mech, g, drv, hold_b):
                # (what stands between faces is not let go because a hand asks: the reply says what holds it)
                g.locks = locks_
                g._null0 = None
            else:
                g = g.focus(drv, hold_b) if g.velocity({}, drv, hold_b)[0] is not None else g
                head["note"] = ("this is play along a shaft's holes (mechanism() lists it under can_slide_out or "
                                "end_play): moved here because it was asked for")
                if getattr(drv["rel"], "made", "") == "ring":
                    head["note"] = ("a driving ring on its joiner: it goes half a stud either way from the middle, "
                                    "into the gear on that side (mechanism()'s driving_rings). Built, a changeover "
                                    "catch moves it - drive that with push=True; here the ring is slid by hand")
        # a worm drives its gear, never the other way: with the worm on the far side of its mesh from the
        # driver, the driver is held - that is what a worm is put in for
        back = _behind_a_worm(whole, g, a, drv, hold_b)
        if back is not None and not through_worm:
            return dict(driver=head, asked=by, done=0.0, unit=unit, reached=False,
                        locked=f"a worm holds it: {part} is on the {'rack' if back.nb_dir is not None else 'gear'}'s "
                               f"side of the worm {owners[back.a]} (its {'rack' if back.nb_dir is not None else 'gear'}: "
                               f"{owners[back.b]}), and a worm cannot be turned from its "
                               f"{'rack' if back.nb_dir is not None else 'gear'}. It stays wherever the "
                               f"worm's shaft leaves it - load, weight and all.",
                        held_by_worm=dict(worm=owners[back.a], gear=owners[back.b]),
                        hint=f"drive('{owners[back.a]}') moves it; through_worm=True shows where it would go if the "
                             f"worm could be turned back")
        # what hangs is carried by its joint while the motion is solved (its weight, not its inertia, says
        # where it swings to: that is looked at along the sweep, below)
        geoms = _string_geoms(s, mech, insts, owners, model)
        hangers = _hangers(mech, g, drv, hold_b) if hang else []    # (hang=False: what hangs stays as drawn)
        if hangers and g is g_kept:
            # (a group of its own: held here for this drive only - left on the kept mechanism, the holds were
            # still there for the next question, and a hook once carried could not be driven itself)
            g = g_kept.sub(set(g_kept.col))
        for h_, _, r_, _ in hangers:
            g.locks.append(("turn", r_))
            for r2_ in getattr(mech, "hang_with", {}).get(h_, ((), ()))[1]:
                g.locks.append(("turn", r2_))
        g._null0 = None
        # strings: which of them hold something that hangs (a deck on its hinge in another assembly than the
        # winch's is added to what hangs here: the string is what moves it)
        tethers = _tethers(mech, g, hangers, hold_b, geoms) if hang else {}
        screw, rigid_sc = _screws_in_the_way(g, drv, hold_b)
        if rigid_sc and not through_worm:
            # actuators nothing turns the input of: each a rigid link in this motion
            if g is g_kept:
                g = g_kept.sub(set(g_kept.col))
            g.locks.extend(("slide", sc_.rel) for sc_ in rigid_sc)
            g._null0 = None
            if getattr(g, "eased", None):
                # (their inputs turn idly along now, and the shafts behind them: what focus() held as not
                # needed is let go, and what this motion moves is looked at once more)
                g._ease()
                g = g.focus(drv, hold_b)
            head["actuators_held_by_their_screws"] = dict(
                what="nothing turns the input of these in this motion, and a lead screw is not pushed round by "
                     "its piston: each stays the length it has and goes along as a rigid link (its input, left "
                     "free, turns idly with it). hold=[the knob] keeps the knob still instead: the input then "
                     "rolls on its gear and the screw turns a little",
                actuators=[dict(input=owners[sc_.pa], piston=owners[sc_.pb], body=owners[sc_.pc]) for sc_ in rigid_sc[:6]])
        if screw is not None and not through_worm:
            return dict(driver=head, asked=by, done=0.0, unit=unit, reached=False,
                        locked=f"an actuator's screw holds it: {part} " +
                               ("is the piston" if _index(owners, part) == screw.pb else
                                f"is moved by the piston {owners[screw.pb]}") +
                               f" of a linear actuator, and a lead screw cannot be turned by pushing on its nut. It "
                               f"stays wherever the actuator's input {owners[screw.pa]} leaves it - load, weight and all.",
                        held_by_actuator=dict(input=owners[screw.pa], piston=owners[screw.pb], body=owners[screw.pc]),
                        hint=f"drive the actuator's input (the part on its axle, or the crank geared to it): "
                             f"{abs(screw.lead):g} LDU of piston per turn; through_worm=True shows where it would go if "
                             f"the screw could be pushed back")
        if not step and mode == "turn" and g.screws:
            stp = _step_through_screws(g, drv, hold_b, stp)
        # the way is followed first and looked at for contacts after: where both are asked, following has
        # three fifths of the time and no more. (All of it went into following: twenty-five turns of an
        # actuator's input were followed in thirty seconds, eight frames of them looked at - "0.99 turns, the
        # time ran out", for an arm that had gone nearly all its way.)
        t_follow = t_end if t_end is None or not collisions else min(t_end, _time.time() + 0.6 * max(0.0, t_end - _time.time()))
        frames, why = g.sweep(drv, amount, stp, hold_b, deadline=t_follow)
        if why == "bind" and len(frames) > 1:
            # Which joints come off where it binds: the pose one step further on, pulled back onto its joints
            # as far as it goes. ("Its parts would have to stretch" named no part: of a bulldozer's blade,
            # whose lift ends after 17 of 100 LDU, the answer was that it ends - and the joints that came off
            # were the eyes of its two actuators on the blade's pins and the bearings the actuators swing
            # in, tilted: the file draws both actuators a degree out of the plane they swing in.)
            try:
                _, T_, V_ = frames[-1]
                if not np.abs(V_).any():
                    V_ = frames[-2][2]
                # (a little way on: a 64th of a step, a 16th, a quarter - the first that takes the joints two
                # thousandths of an LDU off. A whole step past a dead point is a pose that has turned over,
                # its joints 98 LDU apart; and joints that have crept off are off already where it stops.)
                Tn_ = None
                for part_ in (64.0, 16.0, 4.0):
                    Tx_, ex_ = g.project(g.advance(T_, V_, math.copysign(abs(stp) / part_, amount)), drv, hold_b)
                    if ex_ > 0.3:
                        break
                    Tn_ = Tx_
                    if ex_ >= 2e-3:
                        break
                here_ = {id(r_): m_ for m_, r_ in g.off_by(T_)}
                seen_ = set()
                for m_, r_ in (g.off_by(Tn_) if Tn_ is not None else ()):
                    pair_ = (min(r_.pa, r_.pb), max(r_.pa, r_.pb))
                    if len(strained) >= 4 or m_ < 1e-3:
                        break
                    if r_.pa == r_.pb or pair_ in seen_:
                        continue
                    seen_.add(pair_)
                    strained.append(dict(
                        joint=[owners[r_.pa], owners[r_.pb]],
                        kind={"rev": "turning", "cyl": "turning and sliding", "ball": "ball", "pri": "sliding",
                              "cv": "constant-velocity"}.get(r_.kind, r_.kind),
                        off_by=round(m_, 3), at_the_stop=round(here_.get(id(r_), 0.0), 3)))
            except Exception:
                strained = []
    worms_in = [m_ for m_, wa, wb in whole.meshes if m_.how == "worm" and wa in g.col and wb in g.col] if not rigid else []
    screws_in = [sc for sc in g.screws
                 if any(abs(_screw_turns(g, sc, T_, V_)) > 1e-6 for _, T_, V_ in frames[:: max(1, len(frames) // 8)])] \
        if not rigid and frames else []
    if not frames:
        out = dict(driver=head, asked=by, done=0.0, unit=unit,
                   locked=f"{part} cannot {mode}: it is held rigid" if why == "rigid"
                   else f"{part} cannot {mode} here, though other things in its assembly can")
        if held_note:
            # (the faces round it hold it on its pin: said first - no joint or gear is what stops it)
            out["locked"] = held_text
            out.update(held_note)
            return out
        hs_ = next((h for h in getattr(mech, "held_slides", ())
                    if k in (h["parts"] if mode == "slide" else h["turns"])), None)
        if hs_ is not None:
            # (what would slide as one and stands between faces: said so - no joint or gear is what stops it)
            ag_ = [f"{owners[a_]} against {owners[b_]}" for a_, b_ in hs_["against"]]
            out["locked"] = (f"{part} would {mode} only as {len(hs_['parts'])} parts slid as one along "
                             f"{_r(hs_['along'], 2)} - which their joints alone allow: axles in round holes are all "
                             f"that joins them to the rest - and those stand against the rest at once, both ways "
                             f"({', '.join(ag_)}): held between faces (mechanism()'s held_between_faces)")
            out["held_between_faces"] = dict(n=len(hs_["parts"]), along=_r(hs_["along"], 3),
                                             stands_against=[[owners[a_], owners[b_]] for a_, b_ in hs_["against"]])
            head.pop("note", None)          # (not "play ... moved here because it was asked for": it was not)
            return out
        blockers = []
        for kind, x in _why_locked(whole, drv, hold_b):
            if kind == "mesh":
                blockers.append(dict(gear_mesh=[owners[x.a], owners[x.b]], teeth=[x.na, x.nb]))
            elif x.pa != x.pb:              # (not the bearings taken for granted on unheld shafts)
                blockers.append(dict(joint=[owners[x.pa], owners[x.pb]],
                                     kind={"rev": "turning", "cyl": "turning and sliding", "ball": "ball",
                                           "pri": "sliding", "cv": "constant-velocity"}[x.kind]))
        if blockers:
            out["would_move_without"] = blockers
            out["hint"] = ("each of these alone holds it: a gear train that cannot turn has a ratio conflict or a "
                           "gear fixed to the frame; a joint that holds it makes a rigid triangle or a second axis")
        return out
    # what collides or comes apart on the way
    body_k = {kk: mech.body_of(kk) for kk in mech.parts}
    moving = set()
    for q, T, V in frames:
        for b, kcol in g.col.items():
            if float(np.abs(V[kcol:kcol + 6]).max()) > 1e-9:
                moving.add(b)
    sub = {kk for kk in mech.parts if body_k.get(kk) in moving}

    def posed(T):
        P = []
        for kk, ins in enumerate(insts):
            b = body_k.get(kk)
            if b in T:
                c = copy.copy(ins)
                c.m = _mat(T[b]) @ ins.m
                P.append(c)
            else:
                P.append(ins)
        return P

    pk = lambda x, y: (min(x, y), max(x, y))
    base_coll = {pk(c.a, c.b) for c in rep.collisions if c.kind == "collision"}
    # "tight" as built: an overlap check() passes as a file's tolerance - two parts stacked on one axle and
    # drawn up to an LDU into each other, a gear beside a connector that stands a twentieth of a stud off the
    # grid. A pose later the same pair may read as a collision (the gear has turned, and what touches is no
    # longer all inside the stretch of axle the two share): no news while it is no deeper than it is drawn.
    # (Counted, the blade of 42131 lifted 1.1 LDU of its 100: "p358 meets p400", 0.9 LDU deep as drawn)
    base_tight = {pk(c.a, c.b) for c in rep.collisions if c.kind == "tight"}
    drawn_deep = {}

    def no_deeper_than_drawn(c):
        key = pk(c.a, c.b)
        if key not in base_tight:
            return False
        if not drawn_deep:
            drawn_deep[None] = 0.0
            try:
                r0 = s.an.check(insts, scope, depth=True, subset=sub)
                drawn_deep.update({pk(c0.a, c0.b): float(getattr(c0, "depth", 0.0) or 0.0) for c0 in r0.collisions})
            except Exception:
                pass
        return float(getattr(c, "depth", 0.0) or 0.0) <= drawn_deep.get(key, 0.0) + 1e-9

    def kind_(k_):
        try:
            return s.an.kind_of(insts[k_], scope).kind
        except Exception:
            return None
    # (a tyre sits on its rim. "tyre" between a tyre and the ball or the bearing inside the wheel only says the
    # two belong together - the mechanism leaves it out, and so does this: 8880's steering "came apart" at the
    # grooved ball in each front hub, 2 LDU from the kingpin's line, as the wheel steered round it)
    base_join = {pk(j.a, j.b) for j in rep.joints if j.kind not in ("align", "gear") and joint_moves(j)
                 and body_k.get(j.a) != body_k.get(j.b) and (j.a in sub or j.b in sub)
                 and not (j.kind == "tyre" and "rim" not in (kind_(j.a), kind_(j.b)))}
    seen = {}
    # a CV joint drawn with its ball out of the middle of its cup: how its lugs stand in the cup's slots is not
    # what the drawing shows, and their meshes say nothing of how far it bends (42110's steering "stopped" 58
    # degrees of its pinion round, the driver against its own hub; built, the knuckle meets the frame at 78)
    cv_posed = {pk(r_.pa, r_.pb) for r_ in mech.rels if r_.kind == "cv" and r_.made == "cv"}
    # Pieces joined to nothing - the assemblies of the model other than the one driven and the one it is looked
    # at against (each has a frame of its own: mech.grounds). A small one is no stop: built, it is either held
    # by a joint the file does not show (a bush drawn with no axle through it, a plate a hair off its studs, a
    # part whose connectors are not known) and goes with what it sits in, or it lies loose and is pushed out of
    # the way. Taken for a wall, a bush ended the tipping of 42043's bed after 0.8 degrees of 59. What is met
    # is listed (`through_loose_parts`) with where on the way, in case one of them is a stop after all. A large
    # piece - a tram on its rails, a trailer - stands where it stands and stops what runs into it as before,
    # and so does what hangs on a string.
    # Two gears in mesh: where their teeth run into each other on the way is how the file draws them - tooth on
    # tooth, half a tooth out - and that does not change as they turn: each goes round at its ratio and the
    # phase between them stays what it was. Built, one of the two sits a fraction of a tooth round. Not a stop
    # therefore, as long as the two shafts stand to each other as they were built (a gear that swings or slides
    # into another does meet it): the 20-tooth bevels on either side of a differential's ring - one of the two
    # is always tooth on tooth as drawn - stopped 42043's whole driveline after 3 degrees. Said in the reply
    # (`teeth_drawn_into_each_other`), with what puts the drawing right.
    mesh_ax, meshed_at = {}, {}
    for m_ in getattr(mech, "meshes", None) or ():
        if m_.kind in ("gear", "worm") and m_.ua is not None and m_.ub is not None:
            w_ = np.asarray(m_.ob, float) - np.asarray(m_.oa, float)
            mesh_ax[pk(m_.a, m_.b)] = (m_, float(m_.ua @ m_.ub), float(w_ @ m_.ua), float(w_ @ m_.ub),
                                       float(np.linalg.norm(w_)))

    def still_in_mesh(p_, T):
        row_ = mesh_ax.get(p_)
        if row_ is None:
            return False
        m_, c0_, sa0_, sb0_, d0_ = row_
        Ra_, ta_ = T.get(body_k.get(m_.a), (np.eye(3), np.zeros(3)))
        Rb_, tb_ = T.get(body_k.get(m_.b), (np.eye(3), np.zeros(3)))
        ua_, ub_ = Ra_ @ m_.ua, Rb_ @ m_.ub
        w_ = (Rb_ @ np.asarray(m_.ob, float) + tb_) - (Ra_ @ np.asarray(m_.oa, float) + ta_)
        return abs(float(ua_ @ ub_) - c0_) < 2e-3 and abs(float(w_ @ ua_) - sa0_) < 0.5 and \
            abs(float(w_ @ ub_) - sb0_) < 0.5 and abs(float(np.linalg.norm(w_)) - d0_) < 0.5
    loose_piece, loose_at = {}, {}
    small_ = _small_pieces(mech, owners)
    try:
        mine_ = {mech.ground_of.get(b_, -1) for b_ in g.col} | {mech.ground}
        mine_ |= {mech.ground_of.get(G_["load"]["body"], -1) for _, G_, _ in geoms if G_ is not None}
        size_ = collections.Counter(mech.ground_of.get(b_, -1) for b_ in body_k.values())
        for k_, b_ in body_k.items():
            g0_ = mech.ground_of.get(b_, -1)
            if g0_ != -1 and g0_ not in mine_:
                loose_piece[k_] = size_[g0_]                # (how many parts the assembly it is of has)
    except Exception:
        loose_piece = {}

    near_ = {}

    def frame_check(T):
        """check() of the model in pose T, as look() asks it: what moves (sub) against everything. Only the parts
        that move and those standing within reach of where they are in that pose are given to it - every answer
        it has for a pair with a moving part is that pair's own, or a third part's joined to both, and those
        stand there too (a door of a 3,000-part house swung through 12 frames: the whole house checked 12 times,
        a quarter of a review - round 31). The answers come back under the model's own indices."""
        P_ = posed(T)
        n_ = len(P_)
        try:
            if "col" not in near_:
                from .collide import Collider
                flat_ = (lambda ins: scope.flat(ins.part)) if scope is not None else (lambda ins: s.an.lib.flat(ins.part))
                near_["col"] = Collider(flat_, s.an.cache, per_pose=False)
                near_["keys"] = [s.an._key(scope, i_.part) for i_ in insts]
                lo0_, hi0_ = near_["col"].aabbs(insts, near_["keys"])
                near_["lo"], near_["hi"] = np.array(lo0_, float), np.array(hi0_, float)
                near_["part"] = np.array([i_.role in ("part", "chain") for i_ in insts], bool)
            keys_ = near_["keys"]
            go_ = set(sub) | {kk for kk in range(n_) if P_[kk] is not insts[kk]}
            go_l = sorted(go_)
            if not go_l or len(go_l) > 0.5 * n_:
                raise LookupError
            lo_, hi_ = near_["col"].aabbs([P_[kk] for kk in go_l], [keys_[kk] for kk in go_l])
            lo_, hi_ = np.asarray(lo_, float), np.asarray(hi_, float)
            ok_ = near_["part"][go_l] & np.isfinite(lo_).all(1) & np.isfinite(hi_).all(1)
            if not ok_.any():
                raise LookupError
            reach_ = 20.0
            u_lo, u_hi = lo_[ok_].min(0) - reach_, hi_[ok_].max(0) + reach_
            stay_ = near_["part"].copy()
            stay_[go_l] = False
            # (a part with no mesh has no box: it is given, whatever it is)
            stay_ &= ((near_["lo"] <= u_hi).all(1) & (near_["hi"] >= u_lo).all(1)) | ~np.isfinite(near_["lo"]).all(1)
            sel_ = sorted(go_ | set(np.nonzero(stay_)[0].tolist()))
            if len(sel_) > 0.6 * n_:
                raise LookupError
        except LookupError:
            return s.an.check(P_, scope, depth=True, subset=sub, per_pose=False)
        at_ = {kk: x_ for x_, kk in enumerate(sel_)}
        r_ = s.an.check([P_[kk] for kk in sel_], scope, depth=True, subset={at_[kk] for kk in sub}, per_pose=False)
        from .analysis import Joint as _J
        js_ = []
        for j_ in r_.joints:
            c_ = object.__new__(_J)
            c_.__dict__.update(j_.__dict__)
            c_.a, c_.b = sel_[j_.a], sel_[j_.b]
            js_.append(c_)
        for c_ in r_.collisions:
            c_.a, c_.b = sel_[c_.a], sel_[c_.b]
        r_.joints = js_
        return r_

    def look(i):
        if i not in seen:
            r2 = frame_check(frames[i][1])
            new = sorted({pk(c.a, c.b) for c in r2.collisions if c.kind == "collision" and pk(c.a, c.b) not in base_coll
                          and body_k.get(c.a) != body_k.get(c.b) and owners[c.a] != owners[c.b]
                          and pk(c.a, c.b) not in cv_posed and not no_deeper_than_drawn(c)})
            if loose_piece:
                loose_at[i] = [p_ for p_ in new if any(k_ not in sub and k_ in loose_piece and body_k.get(k_) in small_
                                                       for k_ in p_)]
                new = [p_ for p_ in new if p_ not in loose_at[i]]
            if mesh_ax and new:
                teeth_ = [p_ for p_ in new if still_in_mesh(p_, frames[i][1])]
                for p_ in teeth_:
                    if p_ not in meshed_at or abs(frames[i][0]) < abs(meshed_at[p_]):
                        meshed_at[p_] = frames[i][0]
                new = [p_ for p_ in new if p_ not in teeth_]
            have = {pk(j.a, j.b) for j in r2.joints if j.kind not in ("align", "gear") and joint_moves(j)}
            seen[i] = (new, sorted(base_join - have))
        return seen[i]

    hung, hung_bodies, hang_state = [], set(), None
    string_recs = []
    if not rigid and geoms and len(frames) > 1:
        try:
            string_recs = _tether_ready(tethers, geoms, frames, g, mech, hold_b)   # (on the whole sweep: each drum's turn)
        except Exception:
            tethers = {}
    if not rigid and hangers and len(frames) > 1:
        frames, hang_state, more, hung_bodies = _hang(s, mech, insts, owners, rep, g, frames, body_k, hangers, shown,
                                                      most=settle_most, deadline=t_end, tethers=tethers)
        sub = sub | more
    # what hangs on a string: plumb under the last thing the string runs over, as far down as there is string
    string_rows, string_stop = (lambda done_=None: []), None
    if string_recs:
        try:
            from . import strings as _strings
            tied_ = {t_["name"] for ts_ in tethers.values() for t_ in ts_} if hang_state is not None else set()
            frames, free_rows_, more, string_stop = _strings.follow(
                s, mech, insts, owners, frames, shown, model, recs=string_recs, tethered=tied_,
                clasher=lambda: _clasher(s, mech, insts, owners, rep, body_k), most=settle_most)
            sub = sub | more
            if string_stop is None and hang_state is not None and hang_state.get("string_stop"):
                string_stop = (len(frames) - 1, hang_state["string_stop"])
            string_rows = lambda done_=None: free_rows_(done_) + (
                _strings.tether_rows(tethers, hang_state, string_recs, shown, done_, owners) if tied_ else [])
        except Exception as e_:
            err_ = [dict(error=f"the strings were not followed: {e_!r}"[:200])]
            string_rows = lambda done_=None: err_
    pushed = []
    ring_stop = None
    pushing_ = bool(push)                               # (`push` is the weight's turning effect further down)
    if push and sub and len(frames) > 1:
        frames, pushed, more = _push(s, mech, insts, owners, rep, g, frames, body_k, shown)
        sub = sub | more
        for r_ in pushed:
            rs_ = r_.pop("_ring_stop", None)
            if rs_ is not None and ring_stop is None and frames:
                ring_stop = (frames[-1][0], rs_)
    stopped = None
    hits, apart = {}, {}
    # a pinion that comes to the end of its rack's teeth: the mesh is over there (a 1 x 7 rack has teeth over
    # its middle 50 LDU only - a steering was followed 27 LDU past them, to where the rack met a plate)
    run_off = None
    if not rigid and len(frames) > 1:
        try:
            for rr_ in _rack_runs(mech, insts, owners, scope, g):
                wa_, wb_ = rr_["wa"], rr_["wb"]
                # (a pinion drawn past the last tooth already may come back onto the rack: only going
                # further out ends there)
                hi_, lo_ = max(rr_["hi"] + 0.5, rr_["s0"] + 0.25), min(rr_["lo"] - 0.5, rr_["s0"] - 0.25)
                for i_, (q_, T_, _) in enumerate(frames):
                    Ra_, ta_ = T_.get(wa_, (np.eye(3), np.zeros(3)))
                    Rb_, tb_ = T_.get(wb_, (np.eye(3), np.zeros(3)))
                    s_ = float(((Ra_ @ rr_["oa"] + ta_) - (Rb_ @ rr_["c0"] + tb_)) @ (Rb_ @ rr_["d0"]))
                    if (s_ > hi_ or s_ < lo_) and i_ > 0:
                        if run_off is None or i_ < run_off[0]:
                            what_ = (f"the rack {rr_['racks'][0]}" if len(rr_["racks"]) == 1 else
                                     f"the racks {', '.join(rr_['racks'])} laid end to end")
                            run_off = (i_, f"the pinion {rr_['pinion']} is at the end of the teeth of {what_} "
                                           f"({rr_['hi'] - rr_['lo'] - 7.9:.0f} LDU of them): past here it "
                                           f"runs off and turns free - a longer rack, or a stop before this")
                        break
        except Exception:
            run_off = None
        if run_off is not None:
            frames = frames[:run_off[0]]
            run_off = (frames[-1][0], run_off[1])            # (where the way ends for it: the driver's value)
    followed = None                 # (how far the way was followed, where less of it was looked at: below)
    if collisions and sub and len(frames) > 1:
        n = len(frames) - 1
        idx = sorted(set([min(n, int(round(x))) for x in np.linspace(0, n, min(samples, n) + 1)][1:]))
        prev = 0
        try:
            guard = _sweep_guard(s, mech, insts, body_k, frames, sub, lambda: _clasher(s, mech, insts, owners, rep, body_k))
        except Exception:
            guard = None

        def looks():
            """The frames to look at, in order: the 24 of the whole way, and before each of them those between
            at which a part that goes fast is into something (found by the quick test, and looked at properly)."""
            at, unseen = 0, set()
            for i_ in idx:
                if guard is not None:
                    try:
                        for f_, hit_ in guard(at, i_):
                            if t_end is not None and _time.time() > t_end:
                                break
                            if set(hit_) <= unseen:
                                continue
                            if look(f_)[0]:
                                yield f_
                                at = f_
                            else:
                                unseen |= set(hit_)         # (what the full look does not count: not asked again)
                    except Exception:
                        pass
                yield i_
                at = i_
        for i in looks():
            if t_end is not None and _time.time() > t_end and i != idx[0]:
                # out of time: what was looked at stands, the rest of the way is cut off - and said: how far
                # the mechanism was followed, and how that ended (a way of 4.6 turns followed and cut to its
                # first pose read "0.19 turns, nothing stopped the motion itself")
                followed = (frames[-1][0], why)
                frames = frames[:prev + 1]
                why = "time"
                break
            new, lost = look(i)
            for p in lost:
                apart.setdefault(p, frames[i][0])
            if new and stop_at_contact:
                lo, hi = prev, i                     # clear at lo, colliding at hi
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if look(mid)[0]:
                        hi = mid
                    else:
                        lo = mid
                blk = look(hi)[0]
                # the last pose without a collision may still have the two that meet well inside each other (how
                # deep an overlap is, is judged along one direction): back to where they are in by half an LDU
                # at most, which for real parts is touching
                try:
                    x_, y_ = blk[0]
                    # (not for a tyre: rubber gives - check() takes a tyre pressed less than an LDU into
                    # something for fine, and so does a drive that ends there. Stepped back to half an LDU, a
                    # steering at full bump "stopped" at 64 degrees on a tyre against an arch, where a turn of
                    # 65 was reached and check() at 65 listed nothing: the arches were raised a stud for it)
                    soft_ = "tyre" in (s.an.kind_of(insts[x_], scope).kind, s.an.kind_of(insts[y_], scope).kind)
                    if not soft_ and not _overlap(s, scope, insts, posed(frames[0][1]), x_, y_):
                        j_ = lo
                        while j_ > max(0, lo - 60) and _overlap(s, scope, insts, posed(frames[j_][1]), x_, y_):
                            j_ -= 1
                        lo = j_
                except Exception:
                    pass
                stopped = dict(at=shown(frames[lo][0]), by=[dict(a=owners[x], b=owners[y]) for x, y in blk[:6]])
                big_ = sorted({k_ for p_ in blk[:6] for k_ in p_ if k_ in loose_piece and k_ not in sub})
                if big_ and mech.ground_of.get(body_k.get(big_[0]), -1) in getattr(mech, "on_flex", {}):
                    stopped["a_piece_on_a_flexible_axle"] = (
                        f"{', '.join(sorted({owners[k_] for k_ in big_})[:3])}: on the end of a flexible axle (or "
                        f"hose) and joined to nothing else. It is taken to stay where it is drawn - what the "
                        f"flexible part is fixed to holds it there - and stops what meets it")
                elif big_:
                    stopped["a_piece_joined_to_nothing"] = (
                        f"{', '.join(sorted({owners[k_] for k_ in big_})[:3])}: of an assembly of "
                        f"{loose_piece[big_[0]]} parts that no joint ties to what is driven here. It stands "
                        f"where it is drawn and stops what meets it; if it belongs to what moves, join it")
                if not push:
                    # met: a shaft that slides between its stops (a piston on its cam) - built, it gives way
                    fol_ = next((f_ for f_ in getattr(mech, "followers", ()) for x, y in blk[:6]
                                 if x in f_["parts"] or y in f_["parts"]), None)
                    if fol_ is not None:
                        stopped["gives_way"] = (
                            f"{owners[fol_['parts'][0]]} slides in its holes ({fol_['hi'] - fol_['lo']:.0f} LDU "
                            f"between its stops): built, it is pushed along and falls back by its weight. "
                            f"push=True follows it (`pushed`)")
                try:
                    from . import shifting as _sh
                    for x, y in blk[:6]:
                        st_ = {_sh.stem(insts[x]), _sh.stem(insts[y])}
                        if st_ & set(_sh.RINGS) and st_ & (_sh.CATCHES | _sh.LEVERS):
                            # a selector shaft driven until its catch meets the ring it is there to push
                            ring_ = owners[x] if _sh.stem(insts[x]) in _sh.RINGS else owners[y]
                            what_ = "the gear lever" if st_ & _sh.LEVERS else "a changeover catch"
                            if _index(owners, part) in (x, y) and _sh.stem(insts[_index(owners, part)]) in _sh.RINGS:
                                break                           # (the ring itself slid by hand, against its catch)
                            if push:
                                wrong_ = [owners[x_["first"]] for st2_ in getattr(mech, "selectors", [])
                                          if owners[st2_["ring"]] == ring_ for x_ in st2_["sides"].values() if x_["wrong_way"]]
                                stopped["shifts"] = (f"{what_} against its driving ring {ring_}, which can go no "
                                                     f"further: `shifted` says where the ring stands now" +
                                                     (f". ({', '.join(wrong_)} is drawn with its smooth face to the "
                                                      f"ring: as drawn the ring cannot go into it - turn the gear round)"
                                                      if wrong_ else ""))
                            else:
                                stopped["shifts"] = (f"{what_} against its driving ring {ring_}: built, this is "
                                                     f"where the ring is pushed along its shaft into a gear. "
                                                     f"push=True pushes it and says the gear it goes into (`shifted`; "
                                                     f"with apply=True the ring is left there); gear_ratios() goes "
                                                     f"through every position of every ring")
                            break
                except Exception:
                    pass
                if 0 < lo <= max(8, len(frames) // 50) and _touching(s, mech, insts, blk[0]) and \
                        _shift(insts, posed(frames[lo][1]), blk[0]) <= 1.0:
                    # it lay against that part from the start (a deck on its ledge): what little it moved was
                    # the slack the overlap test allows, not travel
                    lo = 0
                    stopped.update(at=shown(0.0), note="it rests against it already: this way it does not move")
                frames = frames[:lo + 1]
                apart = {p: q for p, q in apart.items() if abs(q) <= abs(frames[-1][0]) + 1e-9}
                break
            for p in new:
                hits.setdefault(p, [frames[i][0], frames[i][0]])[1] = frames[i][0]
            prev = i
    done = frames[-1][0]
    if len(frames) > 1 and a in frames[1][1]:
        # which way a positive `by` takes it: where the body's middle goes first (a leg swung "forward" is +
        # or - by which side of the model is the front: said, not left to be found by trying)
        try:
            R1_, t1_ = frames[1][1][a]
            c_ = np.asarray(mech.c0[a], float)
            d_ = (R1_ @ c_ + t1_ - c_) * (1.0 if frames[1][0] > 0 else -1.0)
            if float(np.linalg.norm(d_)) > 1e-3 * max(1.0, abs(frames[1][0])):
                d_ = d_ / float(np.linalg.norm(d_))
                names_ = [("up" if d_[1] < 0 else "down") if i_ == 1 else ("+" if d_[i_] > 0 else "-") + "xz"[i_ // 2]
                          for i_ in np.argsort(-np.abs(d_)) if abs(d_[i_]) > 0.35]
                head["positive_takes_it"] = " and ".join(names_) + " at first (its middle; a negative `by` the other way)"
        except Exception:
            pass
    if hang_state is not None:
        hung = _hang_rows(s, mech, insts, owners, hang_state, body_k, shown, done)
    summ = track(frames, g)
    for h_ in hung_bodies:
        summ.pop(h_, None)                                  # told in `hangs`: where their weight leaves them
    rows = _rows(s, mech, insts, owners, g, summ, mode, first=part, frames=frames)
    if run_off is not None and stopped is None and abs(done - run_off[0]) < 1e-9:
        stopped = dict(at=shown(frames[-1][0]), why=run_off[1])
    at_ring_ = ring_stop is not None and abs(done - ring_stop[0]) < 1e-9
    if not at_ring_:
        for r_ in pushed:                                   # (something else ended the motion before that)
            r_.pop("can_go_no_further", None)
    if at_ring_ and stopped is None:
        from . import shifting as _sh
        k_ = _index(owners, ring_stop[1][1])
        st_ = _sh.stem(insts[k_]) if k_ is not None else ""
        what_ = "the gear lever" if st_ in _sh.LEVERS else "a changeover catch" if st_ in _sh.CATCHES else ring_stop[1][1]
        wrong_ = [owners[x_["first"]] for st2_ in getattr(mech, "selectors", [])
                  if owners[st2_["ring"]] == ring_stop[1][0] for x_ in st2_["sides"].values() if x_["wrong_way"]]
        stopped = dict(at=shown(frames[-1][0]), by=[dict(a=ring_stop[1][0], b=ring_stop[1][1])],
                       shifts=(f"{what_} against its driving ring {ring_stop[1][0]}, which can go no further: "
                               f"`shifted` says where the ring stands now" +
                               (f". ({', '.join(wrong_)} is drawn with its smooth face to the ring: as drawn the "
                                f"ring cannot go into it - turn the gear round)" if wrong_ else "")))
    # steering: which way the wheels go for which way the hand turns - said in the words of someone looking
    # at the model, not left to be put together from two sign conventions (a car was found to steer the
    # wrong way round only by working the numbers through)
    steering = None
    try:
        if mode == "turn" and len(frames) > 1 and abs(done) > 1e-9:
            wheelish = lambda w_: "tyre" in w_ or "tire" in w_ or ("wheel" in w_ and "steering wheel" not in w_)
            hubs_ = [r_ for r_ in rows if r_.get("about") and abs(r_["about"][1]) > 0.9
                     and 0.5 <= abs(r_.get("turned", 0.0)) < 90.0 and wheelish(r_["what"].lower())]
            if len(hubs_) >= 2:
                b_of = lambda r_: mech.body_of(_index(owners, r_["parts"][0]))
                hub_b = {b_of(r_) for r_ in hubs_}
                # whose turn "the hand's" is: the end of the train as counted from the wheels (the steering
                # wheel on its column, a knob on the roof) - not whichever shaft between was named to drive
                # it, which may go either way round
                adj = collections.defaultdict(set)
                work = collections.defaultdict(list)          # body -> the points at which it works on others
                for m_, wa_, wb_ in g.meshes:
                    adj[wa_].add(wb_); adj[wb_].add(wa_)
                    work[wa_].append(np.asarray(m_.oa, float)); work[wb_].append(np.asarray(m_.ob, float))
                for r_ in g.rels:
                    if r_.a in g.col and r_.b in g.col:
                        adj[r_.a].add(r_.b); adj[r_.b].add(r_.a)
                        work[r_.a].append(np.asarray(r_.p, float)); work[r_.b].append(np.asarray(r_.p, float))
                dist = {b_: 0 for b_ in hub_b}
                todo = collections.deque(hub_b)
                while todo:
                    x_ = todo.popleft()
                    for y_ in adj[x_]:
                        if y_ not in dist:
                            dist[y_] = dist[x_] + 1
                            todo.append(y_)
                turning = {}
                for r_ in rows:
                    # ("swings": turning unevenly against the driver - a steering wheel, when it is an arm
                    # of the linkage that was driven)
                    if r_.get("does") in ("turns", "swings") and r_.get("about") and abs(r_.get("turned", 0.0)) > 0.5:
                        turning[b_of(r_)] = r_
                # (what carries a wheel - a knuckle, a steering arm - is no hand's part, even at the end of the row)
                by_hub = {y_ for x_ in hub_b for y_ in adj[x_]}
                ends = [b_ for b_ in turning if b_ not in hub_b and b_ not in by_hub and b_ in dist and len(adj[b_]) == 1]
                hand_b = a if a in ends else (max(ends, key=lambda b_: dist[b_]) if ends else
                                              (a if a in turning and a not in hub_b and a not in by_hub else None))
                if hand_b is not None and all(
                        np.allclose(np.asarray(r_["about"], float) * float(r_["turned"]),
                                    np.asarray(turning[hand_b]["about"], float) * float(turning[hand_b]["turned"]),
                                    atol=0.1) for r_ in hubs_):
                    # the wheels turn as the "hand" does, about the same axis by as much: they are carried round
                    # with it, no steering - a coupling link swung, and the loco behind it swung round on its
                    # ball, wheels and all (a station's train, round 31: "the wheels turn against the hand")
                    hand_b = None
                if hand_b is not None:
                    r_h = turning[hand_b]
                    u_h, t_h = np.asarray(r_h["about"], float), float(r_h["turned"])
                    W_ = np.mean(work[hand_b], axis=0) if work[hand_b] else np.asarray(drv["p"], float)
                    # the end a hand holds it at: the one in the open (a steering wheel above the dashboard,
                    # with its gear just under it and the rest of the column below) - failing that, the part
                    # of it furthest along its axis from where it works on the rest
                    open_side, open_k = _open_end(s, mech, insts, scope, hand_b, W_, u_h)
                    far_ = None
                    for k_ in mech.all_parts(hand_b):
                        c_ = insts[k_].m[:3, 3]
                        f_ = scope.flat(insts[k_].part)
                        if f_ is not None and len(f_.tris):
                            lo_p, hi_p = f_.bbox()
                            c_ = insts[k_].m[:3, :3] @ ((np.asarray(lo_p, float) + np.asarray(hi_p, float)) / 2) + insts[k_].m[:3, 3]
                        d_ = float((c_ - W_) @ u_h)
                        if far_ is None or abs(d_) > abs(far_[0]):
                            far_ = (d_, k_)
                    side_ = far_[0]
                    if abs(side_) < 4.0:
                        all_c = np.array([i_.m[:3, 3] for i_ in insts])
                        side_ = float((W_ - all_c.mean(0)) @ u_h)
                    if open_side:
                        side_, far_ = float(open_side), (float(open_side), open_k)
                    hand_cw = t_h * (1.0 if side_ >= 0 else -1.0) < 0     # clockwise for someone looking at that end
                    # seen from above (up is -y): a turn of +t about the row's axis is clockwise if the axis points down
                    wheel_cw = [(r_["turned"] * r_["about"][1]) > 0 for r_ in hubs_]
                    if all(wheel_cw) or not any(wheel_cw):
                        same = wheel_cw[0] == hand_cw
                        hand_id = owners[far_[1]]
                        steering = dict(
                            hand=f"{hand_id} turned {'clockwise' if hand_cw else 'counter-clockwise'} (seen from the end "
                                 f"a hand holds it at) by {abs(round(t_h, 1))} degrees",
                            **({"driven_here_through": part,
                                "note": f"{hand_id} is the end of the train - what a hand turns; {part} is on a "
                                        f"shaft between"} if mech.body_of(k) != hand_b else {}),
                            wheels=[r_["parts"][0] for r_ in hubs_][:4],
                            wheels_turn=f"{'clockwise' if wheel_cw[0] else 'counter-clockwise'} seen from above, by "
                                        f"{', '.join(str(abs(round(r_['turned'], 1))) for r_ in hubs_[:4])} degrees",
                            says="the wheels follow the hand: a car steered at the front goes the way its wheel is turned"
                                 if same else
                                 "the wheels turn against the hand: steered at the front, the car goes left when the wheel "
                                 "is turned right - one gear pair more (or less) between wheel and rack turns it round")
    except Exception:
        steering = None
    # a fan among what turns: which way its blades send the air, turned this way (read off the blades' shape)
    blows = []
    try:
        if mode == "turn" and len(frames) > 1 and abs(done) > 1e-9:
            for r_ in rows:
                if r_.get("does") != "turns" or not r_.get("about") or abs(r_.get("turned", 0.0)) < 1.0:
                    continue
                b_ = mech.body_of(_index(owners, r_["parts"][0]))
                u_ = np.asarray(r_["about"], float)
                P_ = next((np.asarray(x_.p, float) for x_ in g.rels if b_ in (x_.a, x_.b) and x_.u is not None
                           and abs(abs(float(np.asarray(x_.u, float) @ u_)) - 1.0) < 1e-2), None)
                if P_ is not None:
                    blows += _blows(s, mech, insts, owners, scope, b_, P_, u_, float(r_["turned"]))
    except Exception:
        blows = []
    trans = _transmission(mech, g, frames, summ, owners, a, shown)
    # gravity along the way: what it takes to drive it, and where it would come to rest if let go
    grav = None
    push = np.array([g.gravity(T_, V_, mech.weights) for _, T_, V_ in frames])
    # what a string carries weighs on its drum: a load on a hook, a deck held up by its chain - their weight
    # comes back to the driver through the string (the hand on a winch holds the load, or a worm does)
    strung = {b_ for rec_ in string_recs if rec_.get("G") and rec_["G"]["load"]["free_piece"]
              for b_ in rec_["G"]["load"]["bodies"]} | \
             {b_ for rec_ in string_recs if rec_.get("slider") for b_ in rec_["slider"]["bodies"]}
    if hang_state is not None:
        for h_ in tethers:
            strung |= {h_} | set(hang_state.get("with_", {}).get(h_, []))
    strung = sorted(b_ for b_ in strung if b_ not in g.col)
    if strung and len(frames) > 2:
        try:
            qs_ = np.array([f[0] for f in frames])
            Y_ = np.array([sum(m_ * float(((T_[b_][0] @ com_ + T_[b_][1]) if b_ in T_ else com_)[1])
                               for b_ in strung for m_, com_ in (mech.weights.get(b_) or [])) for _, T_, _ in frames])
            push = push + np.gradient(Y_, qs_) * 1e-3 * 9.81 * 0.4
        except Exception:
            pass
    if len(frames) > 1 and float(np.abs(push).max()) >= 0.02:
        qs = np.array([f[0] for f in frames])
        sgn = 1.0 if qs[-1] >= 0 else -1.0
        work = np.concatenate([[0.0], np.cumsum((push[1:] + push[:-1]) / 2 * np.diff(qs))])     # done by gravity
        against = -sgn * push                                   # what the hand must give, along the way driven
        i_max, i_rest = int(np.argmax(against)), int(np.argmax(work))
        u_ = "nmm" if mode == "turn" else "n"
        grav = {f"at_start_{u_}": round(float(push[0]), 3),
                f"most_against_{u_}": round(float(max(against[i_max], 0.0)), 3), "most_against_at": shown(qs[i_max]),
                "let_go": ("it stays: gravity pushes it neither way here" if abs(push[0]) < 0.02 else
                           f"it stays: the worm {owners[worms_in[0].a]} holds it wherever it is left (a worm cannot "
                           f"be turned from its gear, whatever the weight on it)" if worms_in else
                           f"it stays: the screw of the actuator {owners[screws_in[0].pc]} holds it wherever it is left "
                           f"(a lead screw cannot be pushed back by its load)" if screws_in else
                           (f"its weight turns it {'on' if sgn * push[0] > 0 else 'back'} with {abs(float(push[0])):.2f} "
                            f"{'N*mm' if mode == 'turn' else 'N'} here, {float(np.abs(push).max()):.2f} at the most on the way; "
                            f"it sits in a friction joint, which holds a pose against a few N*mm (no measured grip is "
                            f"known here: the smaller the figure, the surer it stays). Without that hold it would run "
                            f"{'on' if sgn * push[0] > 0 else 'back'}" +
                            (f" and settle near {shown(qs[i_rest])}" if 0 < i_rest < len(qs) - 1 else "")) if drv["rel"].fric else
                           f"it would run {'on' if sgn * push[0] > 0 else 'back'} under its own weight" +
                           (f" and settle near {shown(qs[i_rest])}" if 0 < i_rest < len(qs) - 1 else "") +
                           (" - unless friction holds it (a friction pin, tight axles)"))}
        if mode == "turn" and not worms_in and not screws_in and not drv["rel"].fric:
            # how much that is, for someone who has to judge whether a plain shaft's friction will hold it:
            # as a weight on a lever of one stud (no measured friction is known here)
            top_ = float(np.abs(push).max())
            grav["as_much_as"] = (f"{top_ / (9.81e-3 * 8.0):.1f} g hung one stud out from the shaft, at the most (a 2 x 4 "
                                  f"brick weighs 2.3 g) - the smaller, the surer a plain shaft's own friction holds it; "
                                  f"a worm, or a friction pin on the way, makes it certain")
        if not worms_in and not screws_in and len(qs) > 2:
            # ... and let go where the motion ended (a lid swung right open: does it stay open?)
            grav[f"at_end_{u_}"] = round(float(push[-1]), 3)
            grav["let_go_at_the_end"] = (
                "it stays: gravity pushes it neither way there" if abs(push[-1]) < 0.02 else
                f"its weight turns it with {abs(float(push[-1])):.2f} {'N*mm' if mode == 'turn' else 'N'} there: for the "
                f"friction joint it sits in to hold" if drv["rel"].fric else
                "it stays: its weight holds it against what stopped it" if sgn * push[-1] > 0 and stopped else
                "it would run on under its own weight" if sgn * push[-1] > 0 else
                "it would run back under its own weight - unless friction holds it (a friction pin, a click hinge)")
    # the outcome first, the bodies after: a reply cut short still says how far it got and what stopped it
    out = dict(driver=head, asked=by, done=shown(done), unit=unit)
    out["reached"] = abs(done - amount) < 1e-6 * max(1.0, abs(amount))
    if getattr(mech, "road", None):
        out["rolling"] = mech.road
    tail = dict(moves=rows, still=len(mech.parts) - sum(r_["n"] for r_ in rows))
    srows = string_rows(done)
    if srows and len(frames) > 1:
        # does a string come to pass through a part on the way? (looked at in a dozen poses)
        try:
            from . import strings as _strings
            pick_ = sorted(set(int(round(x)) for x in np.linspace(0, len(frames) - 1, min(len(frames), 12))))
            hits_ = _strings.runs_into(s, mech, insts, owners,
                                       [(shown(frames[i_][0]), frames[i_][1], posed(frames[i_][1])) for i_ in pick_], model)
            for row_ in srows:
                if hits_.get(row_.get("name")):
                    row_["runs_into"] = [dict(part=pid_, from_=at_) for pid_, at_ in hits_[row_["name"]]][:6]
        except Exception:
            pass
    if srows:
        out["strings"] = srows
    if stopped:
        out["stopped"] = stopped
    elif string_stop is not None and len(frames) - 1 == string_stop[0] and not out["reached"]:
        out["stopped"] = dict(at=shown(done), why=string_stop[1])
    elif isinstance(why, tuple) and getattr(why[1], "rails", False):
        out["stopped"] = dict(at=shown(done), why=f"the end of its travel on its shafts: {owners[why[1].pa]} would "
                                                  f"come out of {owners[why[1].pb]}'s hole further on - "
                                                  f"{getattr(why[1], 'rail_in', 10.0):g} LDU of it is left in "
                                                  f"({why[1].lim[1] - why[1].lim[0]:.0f} LDU from end to end)")
    elif isinstance(why, tuple):
        out["stopped"] = dict(at=shown(done), why=f"{owners[why[1].pa]} is at the end of its travel "
                                                  f"({why[1].lim[1] - why[1].lim[0]:.0f} LDU from end to end)")
    elif why == "time":
        out["stopped"] = dict(at=shown(done), time_ran_out=True,
                              why=f"the {budget:g} seconds allowed for one call ran out here: nothing "
                                  f"stopped the motion itself. Ask for less of it at a time, drive the "
                                  f"slow end of a gear train instead of the fast one, or pass a "
                                  f"larger budget" + (
                                  f" (reading the model's joints took {t_built:.0f} s of this call: that is kept, "
                                  f"the next call in this session starts at once)" if t_built > 10 else ""))
        if followed is not None and abs(followed[0]) > abs(done) + 1e-9:
            end_ = followed[1]
            out["stopped"]["followed_to"] = shown(followed[0])
            out["stopped"]["why"] = (
                f"the {budget:g} seconds allowed for one call ran out while the way was looked at for contacts: "
                f"up to here nothing is met. The mechanism itself was followed further, to "
                f"{shown(followed[0]):g} {unit} (`followed_to`)" + (
                    ", where it cannot go on: its parts would have to stretch" if end_ == "bind" else
                    f", where {owners[end_[1].pa]} is at the end of its travel" if isinstance(end_, tuple) else
                    "" if end_ == "time" else
                    ", all that was asked" if end_ == "" else f" ({end_})") +
                " - whether anything is met between here and there was not looked at. Ask for less of it at a "
                "time, or pass a larger budget")
        # (said beside `done` and `reached` as well: read there, a way cut off by the clock was taken for a
        # mechanism that stops - a designer's drives "made 6 to 15 degrees", the clock's word inside `stopped`)
        items_ = list(out.items())
        out.clear()
        for k_, v_ in items_:
            out[k_] = v_
            if k_ == "reached":
                out["time_ran_out"] = True
    elif why:
        out["stopped"] = dict(at=shown(done), why={"bind": "the linkage cannot go further: its parts would have to stretch",
                                                    "locked": "a dead point: from here the driver cannot push it on",
                                                    "rigid": "it locks up here"}.get(why, why))
        if why == "bind" and strained:
            out["stopped"]["would_stretch"] = strained
            out["stopped"]["would_stretch_says"] = (
                "the joints that come off most a little way further on (LDU; a tilt of the two parts' lines "
                "counts as what it is at two studs from the joint), with what each is off by where the motion "
                "stops: the loop that is out of reach goes through them")
    if hits:
        out["collisions"] = [dict(a=owners[x], b=owners[y], between=[shown(q0), shown(q1)])
                             for (x, y), (q0, q1) in sorted(hits.items(), key=lambda kv: abs(kv[1][0]))[:12]]
    if apart:
        out["came_apart"] = [dict(a=owners[x], b=owners[y], at=shown(q)) for (x, y), q in
                             sorted(apart.items(), key=lambda kv: abs(kv[1]))[:12]]
    meshed_at = {p_: q_ for p_, q_ in meshed_at.items() if abs(q_) <= abs(done) + 1e-9}
    if meshed_at:
        out["teeth_drawn_into_each_other"] = dict(
            what="gears in mesh whose teeth run into each other on the way as the file draws them (tooth on "
                 "tooth, or part of a tooth out). That is the drawing, not a stop: built, one of the two sits a "
                 "fraction of a tooth round, and the drive goes through. mesh_teeth() turns the model's gears "
                 "to where real ones sit",
            n=len(meshed_at),
            pairs=[dict(a=owners[x], b=owners[y], from_about=shown(q_))
                   for (x, y), q_ in sorted(meshed_at.items(), key=lambda kv: abs(kv[1]))[:8]])
    try:
        met_ = {}
        for i_ in sorted(loose_at):
            if i_ < len(frames):
                for p_ in loose_at[i_]:
                    met_.setdefault(p_, frames[i_][0])
        if met_:
            rows_ = []
            for (x, y), q in sorted(met_.items(), key=lambda kv: abs(kv[1])):
                lk_, mk_ = (x, y) if (x in loose_piece and x not in sub) else (y, x)
                rows_.append(dict(part=owners[lk_], what=s.an.title_of(insts[lk_], scope).lstrip("~=_ "), met_by=owners[mk_],
                                  from_about=shown(q), **({"piece_of": loose_piece[lk_]} if loose_piece[lk_] > 1 else {})))
            out["through_loose_parts"] = dict(
                what="parts that no joint ties to the rest of the model (check() lists them as loose) and that "
                     "the motion runs into. A small loose piece is not taken for a stop: built, it either sits "
                     "in something by a joint the file does not show and goes with it, or it lies loose and is "
                     "pushed aside. `from_about`: where on the way each is first met (to the nearest sample) - "
                     "if one of them is a stop in the real model, the motion ends there. Join them, or remove them",
                n=len(rows_), parts=rows_[:8])
    except Exception:
        pass
    if grav:
        if strung:
            names_ = sorted({rec_["name"] for rec_ in string_recs if rec_.get("G")})
            grav["counts_what_hangs_on"] = names_
            if not str(grav.get("let_go", "")).startswith("it stays"):
                grav["through_the_string"] = ("the weight of what the string carries comes back to this driver: a "
                                              "hand (or a worm, a ratchet, friction) has to hold it, or the load "
                                              "runs the drum back")
        out["gravity"] = grav
    if pushed:
        # (what was pushed, as far as the motion got: followed over the whole way asked for, a ring was said
        # to end 9.8 LDU along when the lever had been stopped by its gate with the ring at 6)
        q_end_ = abs(float(frames[-1][0])) if frames else 0.0
        kept_ = []
        for row_ in pushed:
            lg_, turn_ = row_.pop("_log", None), row_.pop("_turn", False)
            if lg_ is None:
                kept_.append(row_)
                continue
            vals_ = [float(v_) for q_, v_ in lg_ if abs(float(q_)) <= q_end_ + 1e-9]
            if not any(abs(v_) > (math.radians(0.5) if turn_ else 0.2) for v_ in vals_):
                continue
            conv_ = (lambda v: round(math.degrees(v), 1)) if turn_ else (lambda v: round(v, 1))
            row_["swings" if turn_ else "slides"] = [conv_(min(vals_)), conv_(max(vals_))]
            row_["ends_at"] = conv_(vals_[-1])
            kept_.append(row_)
        pushed = kept_
    if pushed:
        out["pushed"] = pushed
    if hung:
        out["hangs"] = hung
    if hang_state is not None and hang_state.get("cut_short") is not None:
        out["hangs_note"] = (f"the time allowed ran out while what hangs was being let hang: past {shown(hang_state['cut_short'])} "
                             f"it is carried along at the angle it had there (a larger budget follows it all the way)")
    if steering:
        out["steering"] = steering
    if blows:
        out["blows"] = blows[:6]
    try:
        # a differential in what was driven, with none of its three members held: what is shown is the two
        # sides going alike - one of the ways they can share it
        if not rigid and len(frames) > 1 and g_kept.dof() >= 2:
            went = {b_ for b_, c_ in g.col.items() if any(float(np.abs(f_[2][c_:c_ + 6]).max()) > 1e-9 for f_ in frames[:3])}
            thru = []
            for d_ in _differentials(s, mech, insts, owners, g_kept):
                C_, S1_, S2_ = d_["_bodies"]
                if not ({C_, S1_, S2_} <= went) or {C_, S1_, S2_} & set(hold_b):
                    continue
                thru.append(dict(carrier=d_["carrier"], between=d_["between"],
                                 shown="the two sides turning alike - what they do while neither is held back more "
                                       "than the other",
                                 otherwise=f"hold=['{d_['between'][1]}'] shows {d_['between'][0]} taking all of it; "
                                           f"with the carrier held: {d_['with_the_carrier_held']}"))
            if thru:
                out["through_a_differential"] = thru
    except Exception:
        pass
    try:
        # how near the end of its teeth a rack is run: on the last tooth there is no margin left
        racks_ = []
        for rr_ in (_rack_runs(mech, insts, owners, scope, g) if (not rigid and len(frames) > 1) else []):
            wa_, wb_ = rr_["wa"], rr_["wb"]
            left_ = float("inf")
            for q_, T_, _ in frames[:: max(1, len(frames) // 60)] + [frames[-1]]:
                Ra_, ta_ = T_.get(wa_, (np.eye(3), np.zeros(3)))
                Rb_, tb_ = T_.get(wb_, (np.eye(3), np.zeros(3)))
                s_ = float(((Ra_ @ rr_["oa"] + ta_) - (Rb_ @ rr_["c0"] + tb_)) @ (Rb_ @ rr_["d0"]))
                left_ = min(left_, rr_["hi"] - s_, s_ - rr_["lo"])
            if left_ < 8.0:
                racks_.append(dict(rack=rr_["racks"][0], pinion=rr_["pinion"], teeth_left_ldu=round(max(left_, 0.0), 1),
                                   **({"racks_in_line": rr_["racks"]} if len(rr_["racks"]) > 1 else {}),
                                   what=f"here the pinion comes within {max(left_, 0.0):.1f} LDU of the end of the "
                                        f"rack's teeth (a tooth is 7.9): {'on its last tooth' if left_ < 4 else 'near its last tooth'}"
                                        f" - a stop a little earlier, or a longer rack"))
        if racks_:
            out["rack_ends"] = racks_
    except Exception:
        pass
    if trans:
        out["transmission"] = trans
    if clearance and sub and len(frames) > 1:
        out["clearance"] = _clearance(s, mech, insts, owners, rep, frames, sub, body_k, posed, shown)
    if watch and frames:
        out["watched"] = _watch(s, mech, insts, owners, frames, posed, shown, watch)
    # does it still stand on the way? The centre of mass against the footprint of the parts on the ground that
    # do not move (an arm swung out, a load run to the end of a jib)
    try:
        from .physics import _inside_hull
        feet = []
        ymax = -1e18
        cand = []
        # (what hangs on a string is no foot, and a piece of its own only by its string: the model is one)
        on_string_ = {k_ for rec_ in string_recs if rec_.get("G") and rec_["G"]["load"]["free_piece"]
                      for k_ in rec_["G"]["load"]["parts"]}
        hung_pieces_ = len({mech.ground_of.get(body_k.get(k_), body_k.get(k_)) for k_ in on_string_})
        for kk, ins in enumerate(insts):
            f_ = scope.flat(ins.part) if ins.role in ("part", "chain") else None
            if f_ is None or not len(f_.tris) or body_k.get(kk) in moving or kk in on_string_:
                continue
            lo_, hi_ = f_.bbox()
            cs_ = np.array([[x, y, z] for x in (lo_[0], hi_[0]) for y in (lo_[1], hi_[1]) for z in (lo_[2], hi_[2])])
            yb = float((cs_ @ ins.m[:3, :3].T + ins.m[:3, 3])[:, 1].max())
            cand.append((yb, kk))
            ymax = max(ymax, yb)
        for yb, kk in cand:
            if yb >= ymax - 1.5:
                P_ = scope.flat(insts[kk].part).tris.reshape(-1, 3) @ insts[kk].m[:3, :3].T + insts[kk].m[:3, 3]
                feet.append(P_[P_[:, 1] >= ymax - 1.0][:, [0, 2]])
        F_ = np.vstack(feet) if feet else np.zeros((0, 2))
        if len(F_) >= 3 and len(mech.grounds) <= 1 + hung_pieces_:
            tot = sum(m_ for ws in mech.weights.values() for m_, _ in ws)
            # each body's mass and first moment, summed once: a body's parts move as one, so where its mass is
            # in a frame is R @ (sum m c) + (sum m) t (a garden's gate swung through 2,556 frames: a loop over its
            # 1,200 parts in each took 3.4 s of its review - round 31)
            agg_ = {b_: (sum(m_ for m_, _ in ws), sum((m_ * np.asarray(c_, float) for m_, c_ in ws), np.zeros(3)))
                    for b_, ws in mech.weights.items()}

            def com(T_):
                acc = np.zeros(3)
                for b_, (W_, S_) in agg_.items():
                    R_, t_ = T_.get(b_, (np.eye(3), np.zeros(3)))
                    acc += R_ @ S_ + W_ * np.asarray(t_, float)
                return acc / max(tot, 1e-9)
            if _inside_hull(F_, com(frames[0][1])[[0, 2]])[0]:
                least = None
                for q_, T_, _ in frames[1:]:
                    inside, margin = _inside_hull(F_, com(T_)[[0, 2]])
                    if not inside:
                        out["tips_over"] = dict(at=shown(q_), why="from here the model's centre of mass is outside "
                                                "the footprint of the parts it stands on: it falls over")
                        break
                    if least is None or margin < least[0]:
                        least = (float(margin), q_)
                else:
                    if least is not None and len(frames) > 1:
                        # it stands all the way: by how much at the end, and where it comes nearest to tipping
                        # (the same margin physics() gives for the model as built)
                        end_ = float(_inside_hull(F_, com(frames[-1][1])[[0, 2]])[1])
                        out["stands"] = dict(all_the_way=True, tip_margin_at_the_end_ldu=round(end_, 1),
                                             least_tip_margin_ldu=round(least[0], 1), least_at=shown(least[1]))
    except Exception:
        pass
    # The table. What the model stands on lies under the lowest part that does not move here; a moving part that
    # goes lower than that goes through the table - a crank whose handle swings under the wheels cannot be
    # turned where the model stands. (Two designers found it by arithmetic, one by a render; no check said it.)
    try:
        still_low = -1e18
        for kk, ins in enumerate(insts):
            f_ = scope.flat(ins.part) if ins.role in ("part", "chain") else None
            if f_ is None or not len(f_.tris):
                continue
            lo_, hi_ = f_.bbox()
            cs_ = np.array([[x, y, z] for x in (lo_[0], hi_[0]) for y in (lo_[1], hi_[1]) for z in (lo_[2], hi_[2])])
            if not any(body_k.get(kk) in T_ for _, T_, _ in frames[1:2]) and body_k.get(kk) not in moving:
                still_low = max(still_low, float((cs_ @ ins.m[:3, :3].T + ins.m[:3, 3])[:, 1].max()))
        if still_low > -1e17 and len(frames) > 1 and len(mech.grounds) <= 1:
            clouds, boxes = {}, {}

            def low_of(kk, M):
                if kk not in boxes:
                    f_ = scope.flat(insts[kk].part) if insts[kk].role in ("part", "chain") else None
                    if f_ is None or not len(f_.tris):
                        boxes[kk] = clouds[kk] = None
                    else:
                        lo_, hi_ = f_.bbox()
                        boxes[kk] = np.array([[x, y, z] for x in (lo_[0], hi_[0]) for y in (lo_[1], hi_[1]) for z in (lo_[2], hi_[2])])
                        P_ = np.unique(np.round(f_.tris.reshape(-1, 3), 2), axis=0)
                        clouds[kk] = P_[:: len(P_) // 1500 + 1]
                if boxes[kk] is None:
                    return -1e18
                if float((boxes[kk] @ M[1, :3]).max()) + float(M[1, 3]) < still_low - 21.0:
                    return -1e18                                # (its box stays well above: no need to look closer)
                return float((clouds[kk] @ M[1, :3]).max()) + float(M[1, 3])
            lows = collections.defaultdict(list)                # part -> [(its lowest point, where on the way)]
            for q_, T_, _ in frames[:: max(1, len(frames) // 48)] + [frames[-1]]:
                for kk in mech.parts:
                    b_ = body_k.get(kk)
                    if b_ not in T_:
                        continue
                    lows[kk].append((low_of(kk, _mat(T_[b_]) @ insts[kk].m), q_))
            # a moving part whose lowest point stays where it is (a wheel that turns, a roller) is something the
            # model stands on, not something that dips: it is floor like the still parts
            dips = {}
            for kk, ls in lows.items():
                ys_ = [y for y, _ in ls if y > -1e17]
                if not ys_:
                    continue
                if max(ys_) - min(ys_) < 0.5:
                    still_low = max(still_low, max(ys_))
                else:
                    dips[kk] = max(ls)
            worst = max(((y, q, kk) for kk, (y, q) in dips.items()), default=None)
            if worst is not None and worst[0] > -1e17:
                below = worst[0] - still_low
                if below > 1.0:
                    out["table"] = dict(goes_below_by_ldu=round(below, 1), part=owners[worst[2]], at=shown(worst[1]),
                                        what=("a moving part goes lower than what the model stands on: on a table it "
                                              "cannot move there (a hand cannot turn a crank that sweeps under the "
                                              "wheels) - raise its axle, shorten the arm, or stand the model on feet"))
                elif below > -20.5:                                  # (within a stud of the table: said)
                    out["table"] = dict(clears_by_ldu=round(-below, 1), part=owners[worst[2]], at=shown(worst[1]),
                                        what="the least a moving part has above what the model stands on (fingers on "
                                             "a handle want a stud or more)")
    except Exception:
        if __import__('os').environ.get('BRICKCAD_DEBUG'):
            __import__('traceback').print_exc()
    if through_worm and not rigid and _behind_a_screw(g, drv, hold_b) is not None:
        back = _behind_a_screw(g, drv, hold_b)
        out["warning"] = (f"this pushes the piston {owners[back.pb]} of an actuator back against its screw, which a "
                          f"real one does not allow: the motion shown is where it would go, not something a hand can do")
    if screws_in:
        def act_row(sc):
            # How far the nut has gone along its screw is read off the last pose, and the turns from that: the
            # screw's rate added up along the frames is no measure where the actuator swings fastest - a dump
            # truck's bed coming down onto its dead point was "3.8", "3.9" and "4.1 LDU" for one and the same
            # end, by how the last step happened to be cut
            went = 0.0
            if len(frames) > 1:
                from .kinematics import _unit as _unit_
                (Ra_, ta_), (Rb_, tb_) = g._pose(frames[-1][1], sc.a), g._pose(frames[-1][1], sc.b)
                went = float(((Rb_ @ sc.p + tb_) - (Ra_ @ sc.p + ta_)) @ _unit_(Ra_ @ sc.u + Rb_ @ sc.u))
            turns_ = -went / sc.lead if sc.lead else 0.0     # (the nut against the screw, the way out)
            return dict(input=owners[sc.pa], piston=owners[sc.pb], ldu_per_turn=abs(sc.lead),
                        input_turned_turns=round(abs(turns_), 2), piston_went_ldu=round(went, 1),
                        **({"piston_out_ldu": [round(sc.out[0], 1), round(sc.out[0] + went, 1)],
                            "of_stroke_ldu": round(sc.out[1], 1)} if sc.out is not None else {}))
        out["through_actuator"] = dict(act_row(screws_in[0]), note="self-locking: the load stays where the input leaves it")
        if len(screws_in) > 1:
            # (the second of a pair on one input; one whose input rolls on a gear that is held)
            out["through_actuator"]["also"] = [act_row(sc) for sc in screws_in[1:6]]
    if through_worm and not rigid and _behind_a_worm(whole, g, a, drv, hold_b) is not None:
        back = _behind_a_worm(whole, g, a, drv, hold_b)
        out["warning"] = (f"this turns the worm {owners[back.a]} from its gear {owners[back.b]}, which a real worm does "
                          f"not allow: the motion shown is where it would go, not something a hand can do")
    if not collisions:
        out["note"] = "collisions along the way were not checked"
    out.update(tail)
    if probe is not None:
        try:
            probe(frames=frames, posed=posed, sub=sub, shown=shown, body_k=body_k, mech=mech, insts=insts, owners=owners,
                  g=g, drv=drv, hold=hold_b)
        except Exception:
            pass

    def drawn(T):
        # the model at pose T with its strings as they then run
        P = posed(T)
        try:
            from . import strings as _strings
            if getattr(s.models[mname], "strings", None):
                P = P + _strings.segments(s, mech, insts, owners, T, model)
            if getattr(s.models[mname], "belts", None):
                P = P + belt_rods(s, mech, insts, T)
        except Exception:
            pass
        return P
    if animation and len(frames) > 1:
        pick_ = list(range(0, len(frames), max(1, len(frames) // 36)))
        out["animation"] = film(s, insts, scope, [drawn(frames[i][1]) for i in pick_], animation, moving=sub,
                                lat=lat, lon=lon)
    if picture and len(frames) > 1:
        n = len(frames) - 1
        pick = sorted({0, n // 3, (2 * n) // 3, n}) if n >= 3 else [0, n]
        if picture_at:
            # the poses asked for (a cam's peak at 180 degrees is none of start, thirds and end)
            qs_ = np.array([shown(f_[0]) for f_ in frames])
            pick = sorted({int(np.argmin(np.abs(qs_ - float(v)))) for v in list(picture_at)[:8]})
        out["picture"] = sheet(s, insts, scope, [drawn(frames[i][1]) for i in pick],
                               [f"{round(shown(frames[i][0]) + label0, 1)} {'deg' if mode == 'turn' else 'LDU'}" for i in pick],
                               picture, moving=sub, lat=lat, lon=lon)
    shifted_ = []
    try:
        from . import shifting as _sh
        Tend_ = frames[-1][1] if frames else {}
        for st_ in getattr(mech, "selectors", []):
            if st_.get("carrier") is None:
                continue
            pose_ = Tend_.get(body_k.get(st_["ring"]))
            if pose_ is None:
                continue
            # (along its shaft, wherever the motion has taken the shaft: 42056's turns as its selector is turned)
            Rc_, tc_ = Tend_.get(body_k.get(st_["carrier"]), (np.eye(3), np.zeros(3)))
            Rc_, tc_ = np.asarray(Rc_, float), np.asarray(tc_, float)
            if not np.allclose(np.asarray(pose_[0], float), Rc_, atol=1e-6):
                continue                                # (it has turned on its shaft: not a ring that was slid)
            x_ = float((Rc_.T @ (np.asarray(pose_[1], float) - tc_)) @ st_["axis"])
            if abs(x_) < 0.05:
                continue
            # a ring clicks in at the middle and half a stud to either side: pushed to within a quarter of that
            # of a notch, the notch takes it the rest of the way (the blade of a catch lifts out of the groove
            # a little before the ring is home)
            a_ = st_["off"] + x_
            notch_ = min((-_sh.TRAVEL, 0.0, _sh.TRAVEL), key=lambda n_: abs(a_ - n_))
            # (the ridges of the newer joiner make the notches; on the old smooth one a ring stays where it is put)
            ridged_ = _sh.stem(insts[st_["carrier"]]) in _sh.NOTCHED or \
                "ridge" in str(s.an.title_of(insts[st_["carrier"]], mech.scope)).lower()
            snaps_ = ridged_ and abs(a_ - notch_) <= _sh.NOTCH and \
                st_["travel"][0] - 1e-6 <= notch_ - st_["off"] <= st_["travel"][1] + 1e-6
            xs_ = notch_ - st_["off"] if snaps_ else x_
            sd_, deep_ = _sh.stands_after(st_, xs_)
            was_ = st_.get("engaged")
            gear_ = lambda sd: owners[st_["sides"][sd]["gear"] if st_["sides"][sd]["gear"] is not None else st_["sides"][sd]["first"]]
            row_ = dict(ring=owners[st_["ring"]], pushed_ldu=round(x_, 1), stands_ldu=round(xs_, 1),
                        was="in the middle" if was_ is None else f"in {gear_(was_)}",
                        now=(f"in {gear_(sd_)}: that gear now turns with the ring's shaft (its teeth {deep_:g} LDU in "
                             f"the gear's clutch)" if sd_ else
                             "in the middle: it holds no gear" if snaps_ else
                             # (pushed out of its gear on a smooth joiner: left where pushed, near the middle)
                             f"out of {gear_(was_)}, near the middle: it holds no gear"
                             if was_ is not None and abs(st_["off"] + xs_) <= _sh.NOTCH else
                             "short of a gear: its teeth are not in a clutch yet" +
                             (", and no notch holds it there" if ridged_ else "") + " - push it further, or back"))
            if sd_:
                row_["holds"] = gear_(sd_)
            if snaps_ and abs(xs_) + 0.05 < abs(x_):
                row_["springs_back"] = (f"pushed {abs(x_):.1f} LDU, not over the ridge between two notches: it goes "
                                        f"back into the notch it came from")
            elif snaps_ and abs(xs_ - x_) > 0.05:
                row_["its_notch_took_it"] = f"{abs(xs_ - x_):.1f} LDU further than it was pushed"
            if not apply:
                row_["not_moved_in_the_drawing"] = "apply=True leaves the ring there (and the lever where it was driven to)"
            shifted_.append((row_, body_k.get(st_["ring"]), Rc_ @ st_["axis"] * (xs_ - x_)))
    except Exception:
        shifted_ = []
    if shifted_:
        out["shifted"] = [r_ for r_, _, _ in shifted_]
    if pushing_:
        try:
            idle_ = _catches_that_pushed_nothing(mech, insts, owners, frames, body_k, out.get("pushed") or [])
        except Exception:
            idle_ = []
        if idle_:
            out["catches_that_pushed_nothing"] = idle_
    elif getattr(mech, "selectors", None) and len(frames) > 1:
        # A catch turned without push=True goes through its ring as through air, and the reply held the
        # lever's own turning. (The designer of a car's body on a chassis with a gearbox drove the gear lever
        # so, saw its travel, and wrote that brickcad "does not simulate the shift fork pushing the ring" -
        # the lever went unchecked but for its travel. The same call with push=True puts the ring into a gear.)
        try:
            idle_ = [r_ for r_ in _catches_that_pushed_nothing(mech, insts, owners, frames, body_k, [])
                     if "in the groove" in r_.get("says", "")]
        except Exception:
            idle_ = []
        if idle_:
            out["nothing_was_pushed"] = dict(
                what="this drive turned a changeover catch that stands in the groove of a driving ring, and without "
                     "push=True nothing is pushed: the ring is where it was. The same drive with push=True pushes "
                     "the ring and says the gear it goes into (`shifted`; with apply=True the ring is left there)",
                catches=[dict(catch=r_["catch"], ring=r_["nearest_ring"], turned_deg=r_["turned_deg"]) for r_ in idle_])
    if apply and len(frames) > 1:
        Tend_ = dict(frames[-1][1])
        for _, rb_, t_ in shifted_:
            # (taken home by its notch: that much further along its shaft, turned as the shaft has turned it)
            Tend_[rb_] = (np.asarray(Tend_[rb_][0], float), np.asarray(Tend_[rb_][1], float) + np.asarray(t_, float))
        res = pose(s, mech, insts, owners, mname, Tend_)
        out.update(res)
        if res.get("applied") is False:
            # said first: a ladder raised inside a truck's submodel was "reached", and the pictures after it
            # showed the ladder down - nothing had said the model was left as it was
            out = dict(warning=f"apply=True, but the model was NOT changed: {res.get('why', '')}", **out)
        if shifted_ and res.get("applied") is False:
            for row_, _, _ in shifted_:
                row_["not_moved_in_the_drawing"] = "the pose was not applied: see `why`"
        elif shifted_:
            # the rings stand where they were pushed: what shift() had noted of them is past
            try:
                mdl_ = s.model(model)
                s._poses(mdl_)
                for row_, _, _ in shifted_:
                    getattr(mdl_, "shifts", {}).pop(row_["ring"], None)
                s._mech_cache = s._mech_cache_road = s._mech_cache_slide = s._parts_cache = None
            except Exception:
                pass
    if apply and why == "time":
        # said where it cannot be missed: the model was left part of the way, and a pose kept or a picture made
        # after this is of that (a "raised" pose saved with the boom down)
        out["warning"] = (f"only {shown(done)} of the {by:g} {unit} asked were done before the {budget:g} seconds "
                          f"allowed ran out: the model was left THERE, not at the pose asked for. Call again for the "
                          f"rest (by={round(by - shown(done), 1)}), or with a larger budget=")
    return out


def _seat_input(s, mname, ref) -> float:
    """An actuator's input, in the model as a part of its own now: turned about its hole so that its cross takes
    the axle that is in it. (As one part the input's turn did not show and the axle could stand at any angle;
    taken apart, the two were "an axle turned 20 degrees from the cross", and the model no longer checked.)
    Returns the degrees it was turned."""
    insts, owners = s._instances_of(mname)
    scope = s.doc().scope
    if ref.id not in owners:
        return 0.0
    k = owners.index(ref.id)
    o = insts[k].m[:3, 3]
    near = [kk for kk, ins in enumerate(insts) if kk != k and ins.role == "part" and
            float(np.linalg.norm(ins.m[:3, 3] - o)) < 120.0]

    def turned(M):
        a = copy.copy(insts[k])
        a.m = M
        rep = s.an.check([a] + [insts[kk] for kk in near], scope, depth=False)
        js = [j for j in rep.joints if 0 in (j.a, j.b) and j.spin > 0.5]
        return max(js, key=lambda j: j.spin) if js else None
    j = turned(insts[k].m)
    if j is None:
        return 0.0
    u = np.asarray(j.axis, float) / max(float(np.linalg.norm(j.axis)), 1e-9)
    p = np.asarray(j.point, float)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    for ang in (j.spin, -j.spin):
        a_ = math.radians(ang)
        R = np.eye(3) + math.sin(a_) * K + (1 - math.cos(a_)) * (K @ K)
        M = np.eye(4)
        M[:3, :3] = R
        M[:3, 3] = p - R @ p
        M = M @ insts[k].m
        if turned(M) is None:
            ref.m = M
            s._doc_cache = None
            return float(ang)
    return 0.0


def pose(s, mech, insts, owners, mname, T) -> dict:
    """Write a solved pose into the model: every placed part or submodel takes its body's motion.
    In a session that keeps its pose beside the model (Session._stand) the pose goes there and the model's
    lines stay as they are: what a file cannot say - a universal joint bent, an actuator part of the way
    out, the parts of a placed submodel each gone its own way - is kept as it is."""
    body_k = {kk: mech.body_of(kk) for kk in mech.parts}
    st_ = getattr(s, "_stand", None)
    if st_ is not None and st_[0] == mname:
        new, moved = [], 0
        for kk, ins in enumerate(insts):
            b = body_k.get(kk)
            M = _mat(T[b]) if b in T else None
            if M is not None and not np.allclose(M, np.eye(4), atol=1e-9):
                moved += 1
                new.append(M @ np.asarray(ins.m, float))
            else:
                new.append(np.asarray(ins.m, float))
        s._stand = (mname, new)
        s._mech_cache = s._mech_cache_road = s._mech_cache_slide = s._parts_cache = None
        return dict(applied=True, moved=moved, kept="beside the model: its lines are as they were")
    by_ref = collections.defaultdict(list)
    for kk, o in enumerate(owners):
        by_ref[o.split(".")[0]].append(kk)
    plan, split, bent, apart, whole = [], [], [], [], []
    for r in s.models[mname].refs:
        Ms = [_mat(T[body_k[kk]]) if body_k.get(kk) in T else np.eye(4) for kk in by_ref.get(r.id, [])]
        if not Ms:
            continue
        if any(not np.allclose(M, Ms[0], atol=1e-6) for M in Ms[1:]):
            if r.name not in s.models:
                asm = _assembly(s.lib, r.name)
                if asm and asm.get("tops") and asm.get("screws"):
                    # only its input turned, the piston where it was to within half an LDU (teeth seated by
                    # part of a turn): it stays the one part - a turn of the input does not show, and a model
                    # is not to come back from mesh_teeth() with three parts where it had one
                    kinds_ = _actuator_kinds(s.lib)
                    tops_ = asm["tops"]
                    kb_ = next((k0 for n_, _, _, k0 in tops_ if n_.lower() in {b for b, _ in kinds_}), None)
                    kp_ = next((k0 for n_, _, _, k0 in tops_ if n_.lower() in {p for _, p in kinds_}), None)
                    if kb_ is not None and kp_ is not None and kb_ < len(Ms) and kp_ < len(Ms) and \
                            np.allclose(Ms[kb_][:3, :3], Ms[kp_][:3, :3], atol=1e-4) and \
                            float(np.linalg.norm(Ms[kb_][:3, 3] - Ms[kp_][:3, 3])) < 0.5:
                        whole.append(r.id)
                        if not np.allclose(Ms[kb_], np.eye(4), atol=1e-9):
                            plan.append((r, Ms[kb_]))
                        continue
                    # an actuator drawn out: its body, input and piston are parts in their own right - they go
                    # into the model as such, each where the pose has it
                    apart.append((r, [(n_, c_, M_, Ms[k0]) for n_, c_, M_, k0 in asm["tops"]]))
                    continue
                # a part LDraw gives as one assembly (a universal joint) bent: the file has only the one part,
                # so it goes with its first piece and is drawn as it was made
                bent.append(r.id)
                if not np.allclose(Ms[0], np.eye(4), atol=1e-9):
                    plan.append((r, Ms[0]))
                continue
            split.append(r.id)
        elif not np.allclose(Ms[0], np.eye(4), atol=1e-9):
            plan.append((r, Ms[0]))
    inner = []                     # (a part of a submodel that stands once, its pose in that submodel's frame)
    if split:
        # a submodel that stands once in the whole file takes the pose in its own lines: a door driven open in
        # its bay is posed in the scene - what it meets there met - and no other copy moves (round 34: a fire
        # station's two bays were one submodel placed twice, and "reached" left both doors shut)
        still_ = []
        for rid_ in split:
            r = next(x for x in s.models[mname].refs if x.id == rid_)
            sub_ = s._model_name(r.name)
            once_ = sub_ in s.models and sum(1 for m_ in s.models.values() for x in m_.refs
                                             if s._model_name(x.name) == sub_) == 1
            W = np.asarray(r.m, float)
            groups_, ok_ = {}, once_
            for kk in (by_ref.get(rid_, []) if ok_ else []):
                path_ = str(owners[kk]).split(".")
                M = _mat(T[body_k[kk]]) if body_k.get(kk) in T else np.eye(4)
                if len(path_) < 2:
                    ok_ = False
                    break
                if path_[1] in groups_ and not np.allclose(groups_[path_[1]], M, atol=1e-6):
                    ok_ = False      # (a submodel inside it, its own parts gone different ways)
                    break
                groups_.setdefault(path_[1], M)
            mine_ = []
            if ok_:
                Wi = np.linalg.inv(W)
                for c_, M in groups_.items():
                    cref_ = next((x for x in s.models[sub_].refs if x.id == c_), None)
                    if cref_ is None:
                        ok_ = False
                        break
                    if not np.allclose(M, np.eye(4), atol=1e-9):
                        mine_.append((cref_, Wi @ M @ W, sub_))
            if ok_:
                inner += mine_
            else:
                still_.append(rid_)
        split = still_
    if split:
        # (the way that keeps the submodel first: a tram stop's designer opened its tram's doors by driving them in
        # tram.ldr itself, after the advice here had been to take the tram apart - round 30)
        names_ = sorted({str(r.name) for r in s.models[mname].refs if r.id in split})
        return dict(applied=False, why=f"parts inside the placed submodel(s) {split[:5]} move differently from each "
                                       f"other, and {', '.join(names_[:3])} stands more than once: own_copy("
                                       f"{split[0]!r}) first gives that placement a submodel of its own (its parts "
                                       f"keep their ids) - then the same drive with apply=True poses it alone, in the "
                                       f"scene; or drive the part in its own model - drive(id, by, "
                                       f"model={names_[0]!r}, apply=True) moves it in every copy - or "
                                       f"flatten_submodel(id) first")
    s._snapshot()
    for r, M in plan:
        r.m = M @ np.asarray(r.m, float)
    for cref_, M, _ in inner:
        cref_.m = M @ np.asarray(cref_.m, float)
    taken_apart = {}
    mdl_ = s.models[mname]
    s._poses(mdl_)                                           # (its record of what was taken apart, read with the poses)
    for r, pieces in apart:
        base = np.asarray(r.m, float)
        ids = []
        # taken apart before, and put back as one part by a pose kept so: the pieces take the ids they had, so
        # that the poses kept with it drawn out still name them
        was = mdl_.apart.get(r.id)
        reuse = was["pieces"] if was and len(was["pieces"]) == len(pieces) and \
            not (set(was["pieces"]) & {x.id for x in mdl_.refs}) else None
        for i_, (n_, c_, M_, Mb) in enumerate(pieces):
            if reuse:
                from .session import Ref
                mdl_.refs.append(Ref(reuse[i_], n_, s._color(r.color if c_ == 16 else c_), Mb @ base @ M_, r.step))
                ids.append(reuse[i_])
            else:
                ids.append(s._add_raw(n_, r.color if c_ == 16 else c_, Mb @ base @ M_, mname, r.step))
        mdl_.refs.remove(r)
        mdl_.apart[r.id] = dict(name=r.name, color=r.color, step=r.step, pieces=list(ids))
        taken_apart[r.id] = ids
    if taken_apart:
        s._doc_cache = None
        kinds_ = _actuator_kinds(s.lib)
        named = {b for b, _ in kinds_} | {p for _, p in kinds_}
        for ids in taken_apart.values():
            for pid in ids:
                ref = next((x for x in mdl_.refs if x.id == pid), None)
                if ref is not None and ref.name.lower() not in named:
                    _seat_input(s, mname, ref)
    s._doc_cache = None
    return dict(applied=True, moved=len(plan) + len(apart) + len(inner),
                **({"posed_inside": dict(submodels=sorted({n_ for _, _, n_ in inner}), parts=len(inner),
                                         why="each stands once in the file: the pose is written in its own lines")}
                   if inner else {}),
                **({"taken_apart": dict(parts=taken_apart,
                                        why="an actuator that was one part in the file now stands part of the way "
                                            "out: it is in the model as its body, input and piston, under these "
                                            "new ids (the old id is gone; one undo brings it back)")} if taken_apart else {}),
                **({"input_turned_inside": dict(parts=whole[:8], why="the input of a one-part actuator turned by part "
                                                "of a turn: the part stays as it is (its input's turn does not show)")}
                   if whole else {}),
                **({"drawn_as_made": dict(parts=bent[:8], why="one-part assemblies that bend or extend in this pose: "
                                          "the model file keeps them as the single part, undeformed")} if bent else {}))


def stop_places_both(s, part, stop="3004", by=360.0, about=None, onto=None, near=None, within=None, color=None,
                     want=None, limit=12, model=None) -> dict:
    """One part that ends a motion both ways (a plate under a steering rack that the two arms meet in turn):
    the seats that stop_places() finds for +by and for -by alike, each with the two points it stops at."""
    kw = dict(about=about, onto=onto, near=near, within=within, color=color, model=model)
    w = abs(float(want)) if want is not None else None
    pos = stop_places(s, part, stop, abs(float(by)), want=w, limit=10 ** 6, merge=False, **kw)
    neg = stop_places(s, part, stop, -abs(float(by)), want=-w if w is not None else None, limit=10 ** 6, merge=False, **kw)
    if "error" in pos or "error" in neg:
        return pos if "error" in pos else neg
    key = lambda r: (tuple(r["at"]), tuple(r["rot"]))
    A, B = {key(r): r for r in pos.get("places", [])}, {key(r): r for r in neg.get("places", [])}
    rows = [dict(at=A[k_]["at"], rot=A[k_]["rot"], joins=A[k_]["joins"],
                 stops_it_at=[B[k_]["stops_it_at"], A[k_]["stops_it_at"]], met_by=[B[k_]["met_by"], A[k_]["met_by"]])
            for k_ in A if k_ in B]
    rows.sort(key=lambda r: (abs(r["stops_it_at"][1] - w) + abs(r["stops_it_at"][0] + w)) if w is not None
              else abs(r["stops_it_at"][1]) + abs(r["stops_it_at"][0]))
    seen_, uniq = {}, []
    for r in rows:
        k_ = (round(r["stops_it_at"][0]), round(r["stops_it_at"][1]), tuple(r["met_by"]), tuple(r["joins"]))
        if k_ in seen_:
            seen_[k_]["as_many_more_seats_beside_it"] = seen_[k_].get("as_many_more_seats_beside_it", 0) + 1
        else:
            seen_[k_] = r
            uniq.append(r)
    out = dict(driver=pos.get("driver"), unit=pos.get("unit"), goes_now=[neg.get("goes_now"), pos.get("goes_now")],
               stop=stop, places=uniq[:limit], one_way_only=len(set(A) ^ set(B)),
               what="seats at which this one part ends the motion both ways: `stops_it_at` [the negative way, the "
                    "positive way]")
    if not uniq:
        out["none"] = (f"no one seat of {stop} ends the motion both ways ({len(A)} end it the positive way, {len(B)} "
                       f"the negative): a longer part, or a stop for each way (both_ways=False)")
    else:
        out["how"] = "add_part(stop, at=row.at, rot=row.rot) puts the part exactly there; travel() then shows both ends"
    return out


def stop_places(s, part, stop="3004", by=360.0, about=None, onto=None, near=None, within=None, color=None,
                want=None, limit=12, model=None, merge=True) -> dict:
    """Where a part put on the model would end a motion, and at what point of it: the motion is followed as far
    as it goes now, the seats the stop part has on what stands still near the path of what moves are tried one
    by one, and each that comes into the way is listed with the point at which it is met. Nothing is placed."""
    from .collide import Collider
    keep = {}
    d = drive(s, part, by, about=about, model=model, probe=lambda **kw: keep.update(kw))
    if "frames" not in keep or len(keep["frames"]) < 2:
        return dict(error=d.get("error") or d.get("locked") or "this motion goes nowhere: nothing to stop",
                    **({"driver": d["driver"]} if "driver" in d else {}))
    frames, posed, sub, shown = keep["frames"], keep["posed"], sorted(keep["sub"]), keep["shown"]
    body_k, mech, insts, owners = keep["body_k"], keep["mech"], keep["insts"], keep["owners"]
    scope = mech.scope
    n = len(frames) - 1
    idx = sorted(set(int(round(x)) for x in np.linspace(0, n, min(n, 48) + 1)))
    P_cache, B_cache = {}, {}

    def corners(ins):
        f = scope.flat(ins.part)
        if f is None or not len(f.tris):
            return None
        lo, hi = f.bbox()
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        return c @ ins.m[:3, :3].T + ins.m[:3, 3]

    def at_frame(i):
        if i not in P_cache:
            P = posed(frames[i][1])
            P_cache[i] = P
            B_cache[i] = {}
            for k in sub:
                c = corners(P[k])
                if c is not None:
                    B_cache[i][k] = (c.min(0), c.max(0))
        return P_cache[i], B_cache[i]
    # the room what moves sweeps through: where to look for seats when none are named
    los, his = [], []
    for i in idx[:: max(1, len(idx) // 12)] + [idx[-1]]:
        _, B = at_frame(i)
        for lo, hi in B.values():
            los.append(lo); his.append(hi)
    if not los:
        return dict(error="nothing with a shape moves here")
    lo_all, hi_all = np.min(los, axis=0), np.max(his, axis=0)
    if near is None and not onto:
        near = [float(v) for v in (lo_all + hi_all) / 2]
        within = float(within) if within else float(np.linalg.norm(hi_all - lo_all)) / 2 + 30.0
    moving_ids = {owners[k].split(".")[0] for k in sub}
    col = Collider(lambda ins: scope.flat(ins.part), s.an.cache)
    key = lambda ins: s.an._key(scope, ins.part)
    try:
        rows, tried = _stop_rows(s, stop, onto, near, within, color, model, moving_ids, scope, col, key, corners,
                                 at_frame, idx, frames, shown, owners, insts, body_k)
    except Exception as e:
        return dict(error=f"no seats for {stop}: {e!r}"[:200])
    unit = d.get("unit")
    order = (lambda r: abs(r["stops_it_at"] - float(want))) if want is not None else (lambda r: abs(r["stops_it_at"]))
    rows.sort(key=order)
    # seats side by side that end it at the same point (a row of studs under one edge) are one answer
    seen_, uniq = {}, []
    for r in (rows if merge else []):
        k_ = (round(r["stops_it_at"] / max(1.0, abs(float(by)) / 400.0)), r["met_by"], tuple(r["joins"]))
        if k_ in seen_:
            seen_[k_]["as_many_more_seats_beside_it"] = seen_[k_].get("as_many_more_seats_beside_it", 0) + 1
        else:
            seen_[k_] = r
            uniq.append(r)
    rows = uniq if merge else rows
    out = dict(driver=d.get("driver"), unit=unit, goes_now=d.get("done"),
               **({"stopped_now_by": d["stopped"]} if d.get("stopped") else {}),
               stop=stop, seats_tried=tried, places=rows[:limit])
    if len(rows) > limit:
        out["more"] = len(rows) - limit
    if not rows:
        # nothing with the part named: would a longer one of its kind reach? (a door that swung 9 degrees past
        # shut: no seat of a 2-long pin came into its way - "none", and the stop was built by hand; an axle 4
        # with a stop, in a hole beside it, ends it at 0)
        longer = []
        if merge:
            import time as _time
            t_end = _time.time() + LONGER_STOPS_TIME
            for alt in _longer_stops(s, scope, stop):
                if _time.time() > t_end or longer:
                    break                       # (the first that reaches: each try is a seat search of its own)
                try:
                    r2, _ = _stop_rows(s, alt, onto, near, within, color, model, moving_ids, scope, col, key, corners,
                                       at_frame, idx, frames, shown, owners, insts, body_k)
                except Exception:
                    continue
                if r2:
                    r2.sort(key=order)
                    longer.append(dict(stop=alt, what=_part_title(s, scope, alt), places=len(r2), nearest=r2[0]))
        if longer:
            out["a_longer_part_would"] = longer[0]
        out["none"] = (f"no seat of {stop} on what stands still near the path comes into the way of what moves "
                       f"({tried} tried): " + (
                           "`a_longer_part_would` - a part of its kind that does reach, with its seat nearest what "
                           "was asked (stop_places(stop=<that part>) lists them all)" if longer else
                           "name the parts to put it on (onto=), look further (near=, within=), or take a longer part"))
    else:
        out["how"] = ("add_part(stop, at=row.at, rot=row.rot) puts the part exactly there; travel() then shows the "
                      "new end. `stops_it_at` is in the driver's units, counted from how the model stands now")
    return out


# a changeover catch's blade is in a ring's groove with its cross hole this far from the ring's axis, over the
# ring's middle (6641 and 51149: the hole is c0, 20 LDU from the part's origin - the lever end - toward the blade)
CATCH_REACH = {"6641": 40.0, "51149": 40.0}
CATCH_TURNED = 1.5          # degrees a catch has to have turned for it to be said that it pushed nothing


def _catches_that_pushed_nothing(mech, insts, owners, frames, body_k, pushed) -> list:
    """A drive that was to push (a shift): the changeover catches it moved that pushed no driving ring, and how
    each stands to the nearest ring. An excavator's builder had put two catches with their cross holes 60 LDU
    from the rings' axes (the skill gave 60 for the part's origin): the lever turned them, no ring moved, and
    the reply held only the lever's own turning - the shift was taken for made."""
    from . import shifting as _sh
    if len(frames) < 2:
        return []
    Tend = frames[-1][1]
    busy = {p_ for row in pushed for p_ in row.get("pushed_by", [])}
    rings = [st for st in getattr(mech, "selectors", []) if st.get("ring") is not None]
    out = []
    for k, ins in enumerate(insts):
        name = _sh.stem(ins)
        if name not in _sh.CATCHES and name not in _sh.LEVERS:
            continue
        R, t = Tend.get(body_k.get(k), (np.eye(3), np.zeros(3)))
        R, t = np.asarray(R, float), np.asarray(t, float)
        if np.allclose(R, np.eye(3), atol=1e-4) and np.allclose(t, 0.0, atol=1e-3):
            continue                                    # (it did not move)
        if owners[k] in busy or owners[k].split(".")[0] in busy:
            continue
        turned = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))))
        if turned < CATCH_TURNED:
            continue                                    # (hardly moved: 42110's second catch, 0.9 degrees along with a drum)
        row = dict(catch=owners[k], turned_deg=round(turned, 1))
        hole = ins.m[:3, :3] @ np.array([0.0, 0.0, -20.0]) + ins.m[:3, 3] if name in CATCH_REACH else ins.m[:3, 3]
        best = None
        for st in rings:
            ax, p0 = np.asarray(st["axis"], float), insts[st["ring"]].m[:3, 3]
            along = float((hole - p0) @ ax)
            off = float(np.linalg.norm((hole - p0) - ax * along))
            if best is None or off + abs(along) < best[0]:
                best = (off + abs(along), st, off, along)
        if best is None:
            row["says"] = "it turned and pushed nothing: there is no driving ring near it"
        elif name in CATCH_REACH:
            _, st, off, along = best
            want = CATCH_REACH[name]
            row.update(nearest_ring=owners[st["ring"]], cross_hole_from_the_rings_axis=round(off, 1),
                       along_the_shaft_from_the_rings_middle=round(along, 1))
            if abs(off - want) <= 2.0 and abs(along) <= 4.0:
                row["says"] = (f"its blade is in the groove of {owners[st['ring']]} (with some play): turned "
                               f"further this way it pushes the ring")
            else:
                row["says"] = (f"it turned and pushed no ring: its blade is not in a ring's groove. It is with the "
                               f"catch's cross hole (c0) {want:g} LDU from the ring's axis and over the ring's "
                               f"middle - the part's origin, the lever end, is then {want + 20:g} from the axis; "
                               f"here the hole is {off:.1f} LDU from the axis of {owners[st['ring']]} and "
                               f"{abs(along):.1f} LDU along the shaft from its middle")
        else:
            _, st, off, along = best
            row.update(nearest_ring=owners[st["ring"]])
            row["says"] = (f"it turned and pushed no ring (the nearest, {owners[st['ring']]}, is {off:.1f} LDU from "
                           f"it across its shaft and {abs(along):.1f} along)")
        out.append(row)
    return out


LONGER_STOPS_TIME = 20.0        # seconds within which another, longer part is tried where the stop named reaches nothing
_LONGER_SHAFTS = ("11214", "87083")         # an axle pin 3 long (its pin end grips the hole), an axle 4 with a stop
_LONGER_BRICKS = ("3010", "3245c")          # a brick 1 x 4, a brick 1 x 2 x 2


def _part_title(s, scope, part) -> str:
    try:
        return s.an.title_of(s._item(s._part_name(part), 4)[0], scope).lstrip("~=_ ")
    except Exception:
        return ""


def _longer_stops(s, scope, stop) -> list:
    """Parts of the stop's own kind - what goes in a hole, or what stands on studs - that are longer than it,
    in the order they are tried."""
    def longest(p):
        f = scope.flat(s._part_name(p))
        lo, hi = f.bbox()
        return float(np.max(hi - lo))
    try:
        whats = {str(c["what"]) for c in s.connectors(stop)}
        own = longest(stop)
    except Exception:
        return []
    if whats & {"pin", "axle", "pin + axle"}:
        fam = _LONGER_SHAFTS
    elif any(w.startswith("stud") for w in whats):
        fam = _LONGER_BRICKS
    else:
        return []
    out = []
    for p in fam:
        try:
            if p != str(stop).replace(".dat", "") and longest(p) > own + 1.0:
                out.append(p)
        except Exception:
            continue
    return out


def _stop_rows(s, stop, onto, near, within, color, model, moving_ids, scope, col, key, corners, at_frame, idx,
               frames, shown, owners, insts, body_k):
    """stop_places(): the seats of one part that come into the way of the motion followed -> (rows, seats tried)."""
    import copy as _copy
    ss = s.seats(stop, onto=onto or None, near=near, within=within if near else None, color=color,
                 model=model, limit=300)
    item = s._item(s._part_name(stop), s._color(color if color is not None else 4))
    rows, tried = [], 0
    for st in ss:
        if {str(j["to"]).split(".")[0] for j in st.joints} & moving_ids:
            continue                                        # (joined to what moves: it would go with it)
        placed = []
        for ins in item:
            c = _copy.copy(ins)
            c.m = st.m @ ins.m
            cc = corners(c)
            if cc is not None:
                placed.append((c, cc.min(0) - 1.0, cc.max(0) + 1.0))
        if not placed:
            continue
        tried += 1

        # by a drive's own measure: met where the two are 0.9 LDU into each other, and the motion then ends
        # where they are in by half an LDU at most. (A third of an LDU was taken for meeting: a stop the door
        # only brushed past was listed "stops it at 0" - put there, the door went its 9 degrees as before - and
        # one that did stop it was listed two degrees early)
        def hits(i, delta=0.45):
            P, B = at_frame(i)
            for c, lo, hi in placed:
                for k, (blo, bhi) in B.items():
                    if (blo > hi).any() or (bhi < lo).any():
                        continue
                    if col.test(c, P[k], key(c), key(insts[k]), delta=delta) is not None:
                        return k
            return None
        if hits(0, 0.25) is not None:
            continue                                        # (in its way as it stands: no seat for a stop)
        first, prev = None, 0
        for i in idx[1:]:
            h = hits(i)
            if h is not None:
                first = (prev, i, h)
                break
            prev = i
        if first is None:
            continue
        lo_i, hi_i, h = first
        while hi_i - lo_i > 1:
            mid = (lo_i + hi_i) // 2
            hm = hits(mid)
            if hm is not None:
                hi_i, h = mid, hm
            else:
                lo_i = mid
        try:
            soft = s.an.kind_of(insts[h], scope).kind == "tyre"     # (rubber gives: a drive ends on it where it is met)
        except Exception:
            soft = False
        while not soft and lo_i > 0 and hits(lo_i, 0.25) is not None:
            lo_i -= 1
        q, T = frames[lo_i][0], frames[lo_i][1]
        row = dict(at=[round(float(v), 2) for v in st.m[:3, 3]], rot=[round(float(v), 4) + 0.0 for v in st.m[:3, :3].reshape(-1)],
                   joins=sorted({str(j["to"]) for j in st.joints}), stops_it_at=shown(q), met_by=owners[h])
        b = body_k.get(h)
        if b in T:
            R = T[b][0]
            row["by_then_it_has_turned_deg"] = round(math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1) / 2)))), 1)
        rows.append(row)
    return rows, tried


def _roller_hint(p, u, tie, tip) -> str:
    """Where a string has wound a part in as far as it can follow - a drawbridge stopped short of upright (the
    castle's: 77-80 degrees, and no word of why): it turns no further than where its end points at the last thing
    the string runs over. A roller straight over the hinge, or further back, lets it come upright."""
    up = np.array([0.0, -1.0, 0.0])
    flat = lambda v: v - u * float(v @ u)
    r_t, r_g, r_u = flat(tie - p), flat(tip - p), flat(up)
    nt, ng, nu = (float(np.linalg.norm(x)) for x in (r_t, r_g, r_u))
    if nu < 0.5 or ng < 1.0 or nt < 1.0:
        return ""
    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(r_g @ r_u) / (ng * nu)))))
    if ang < 3.0:
        return ""
    over = p + r_u / nu * (nt + 40.0)
    rd = lambda v: [round(float(x), 1) for x in v]
    return (f" - it turns no further than where its end points at the last thing the string runs over (at "
            f"{rd(tip)}), {ang:.0f} degrees short of standing straight up from its hinge: a roller straight over "
            f"the hinge - at {rd(over)}, past where its end comes upright - or further back lets the string pull "
            f"it upright")
