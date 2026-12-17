"""Where the next gear can go. Given a toothed part already in the model and the gear (or worm) to add, look
along every free hole and free shaft nearby for the places where the new one would be in mesh with it - by the
same test that finds the meshes of a finished model - and say for each whether it has room there. This is the
step of laying out a gear train that otherwise has to be worked out from pitch radii by hand."""
from __future__ import annotations

import copy
from fractions import Fraction

import math

import numpy as np

from . import motion
from .gears import _cross_fit, _crossing, _pair, _unit


def _onto(a, b):
    """The smallest rotation taking unit vector a onto unit vector b."""
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        p = _unit(np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0]))
        return 2 * np.outer(p, p) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _crossed_need(A, gb, lines, with_id) -> tuple:
    """What a mesh at right angles with the placed gear wants, found by trial with the mesh test itself: where
    a shaft square to the placed gear's has to cross its axis, and how far along that shaft the new gear's centre
    then sits. And for each free line that does cross its axis squarely, but in the wrong place: what would bring
    the placed gear into mesh with a gear on that line (a single bevel put on its shaft facing away from the
    shaft it should drive is the usual case: it has to be turned round). Returns (needs, nearly)."""
    u, ga = A["u"], A["g"]
    w = _unit(np.cross(u, [1.0, 0, 0] if abs(u[0]) < 0.9 else [0, 1.0, 0]))
    r1 = lambda v: [round(float(x), 1) + 0.0 for x in v]
    g1 = lambda x: round(float(x), 1) + 0.0
    sides = lambda g: (float(g.face),) if g.face else (1.0, -1.0)
    needs, wants = [], []
    for ra in ga.rings:
        for rb in gb.rings:
            # a clean mesh: each gear the other's pitch radius from the crossing, measured to its pitch plane
            tb = sorted({abs(_cross_fit(gb, rb, ra.r_pitch, sd * 1000.0)[4]) for sd in sides(gb)})
            ok = []
            for sd in sides(ga):
                s_star = _cross_fit(ga, ra, rb.r_pitch, sd * 1000.0)[4]
                X = A["o"] + u * s_star
                if any(_pair(A, dict(k=-1, g=gb, o=X - w * fl * _cross_fit(gb, rb, ra.r_pitch, sb * 1000.0)[4], u=w * fl))[0]
                       is not None for fl in (1.0, -1.0) for sb in sides(gb)):
                    ok.append(s_star)
                    wants.append((ra, rb, s_star, tb[0]))
            if ok:
                needs.append(dict(teeth=[ra.n, rb.n], axles_at_right_angles=dict(
                    cross_its_axis_at=r1(A["o"] + u * ok[0]) if len(ok) == 1 else [r1(A["o"] + u * s_) for s_ in ok],
                    which_is=(f"{g1(abs(ok[0]))} LDU from its centre" +
                              (", on the side its teeth face" if ga.face else ", either side" if len(ok) > 1 else "")),
                    new_gear_centre_from_the_crossing=g1(tb[0]) if len(tb) == 1 else [g1(t_) for t_ in tb])))
    nearly = []
    for ln in lines:
        if not wants or abs(float(ln["u"] @ u)) > 0.05:
            continue
        d = ln["p"] - A["o"]
        if abs(float(d @ _unit(np.cross(u, ln["u"])))) > 3.5:
            continue                                        # it passes the placed gear's axis by
        _, X, _ = _crossing(A["o"], u, ln["p"], ln["u"])
        s_line = float((X - A["o"]) @ u)
        best = None
        for ra, rb, s_star, tb in wants:
            # as it faces: slide it until the line crosses where its teeth want it; turned round (a one-faced
            # gear only: turning a gear that is the same both ways changes nothing) the other side comes to it
            for turned, mv in ((False, s_line - s_star),) + (((True, s_line + s_star),) if ga.face else ()):
                key = (abs(mv) + (2.0 if turned else 0.0), turned)             # the least to do
                if best is None or key < best[0]:
                    best = (key, turned, mv, ra, rb, tb)
        if best is None:
            continue
        _, turned, mv, ra, rb, tb = best
        how = []
        if turned:
            how.append(f"turn {with_id} round on its shaft (its teeth face away from this line: seats() lists it the "
                       f"other way round)")
        if abs(mv) > 0.6:
            how.append(f"{'and ' if how else ''}slide {with_id} {g1(abs(mv))} LDU along "
                       f"{[round(float(x), 3) + 0.0 for x in (u if mv > 0 else -u)]}")
        if not how:
            continue                                        # (it is in place for this line: something else was in the way)
        nearly.append(dict(on=[r_["id"] for r_ in ln["on"][:4]], crosses_its_axis_at=r1(X),
                           to_mesh_on_it=" ".join(how), its_centre_then=r1(A["o"] + u * mv), teeth=[ra.n, rb.n],
                           new_gear_centre_then=f"{g1(tb)} LDU from that crossing along the line"))
    return needs, nearly


def _rack_places(s, name, new, gb, A, ka, insts, owners, scope, with_id) -> dict:
    """The four ways a rack can lie against a placed gear: its pitch line the gear's pitch radius from the
    gear's axle, running square to it, on one of the four sides - with what is in the way of each."""
    from .collide import Collider
    col = Collider(lambda ins: scope.flat(ins.part), s.an.cache)
    keys = [s.an._key(scope, i.part) for i in insts]
    lo, hi = col.aabbs(insts, keys)
    solid = np.array([i.role in ("part", "chain") for i in insts])
    kb = s.an._key(scope, new.part)
    blo, bhi = scope.flat(new.part).bbox()
    corners = np.array([[x, y, z] for x in (blo[0], bhi[0]) for y in (blo[1], bhi[1]) for z in (blo[2], bhi[2])])
    u = A["u"]
    # the two world directions most square to the axle (a gear on a studded model: up/down and sideways)
    ax = sorted(np.eye(3), key=lambda e: abs(float(e @ u)))[:2]
    e1 = _unit(ax[0] - u * float(ax[0] @ u))
    e2 = _unit(np.cross(u, e1))
    P0 = np.column_stack([_unit(gb.axis), _unit(gb.normal), np.cross(_unit(gb.axis), _unit(gb.normal))])
    rows = []
    for ring in A["g"].rings:
        for n in (e1, -e1, e2, -e2):
            d = _unit(np.cross(u, n))
            R = np.column_stack([d, -n, np.cross(d, -n)]) @ P0.T
            c = A["o"] + u * ((ring.s0 + ring.s1) / 2) + n * ring.r_pitch
            m = np.eye(4)
            m[:3, :3] = R
            m[:3, 3] = c - R @ gb.center
            ins = copy.copy(new)
            ins.m = m
            B = dict(k=-1, g=gb, o=c, u=d, n=-n)
            mesh, near = _pair(A, B)
            if mesh is None:
                continue
            cw = corners @ m[:3, :3].T + m[:3, 3]
            bl = []
            for k in np.where(solid & (lo <= cw.max(0)).all(1) & (hi >= cw.min(0)).all(1))[0]:
                k = int(k)
                if k != ka and col.test(ins, insts[k], kb, keys[k], delta=0.45) is not None and owners[k].split(".")[0] not in bl:
                    bl.append(owners[k].split(".")[0])
            side = "below the gear" if n[1] > 0.9 else "above the gear" if n[1] < -0.9 else \
                f"on the gear's {'+' if n[int(np.argmax(np.abs(n)))] > 0 else '-'}{'xyz'[int(np.argmax(np.abs(n)))]} side"
            rows.append(dict(side=side, teeth_of_gear=ring.n,
                             at=[round(float(v), 2) + 0.0 for v in m[:3, 3]], rot=[round(float(v), 6) + 0.0 for v in R.ravel()],
                             runs_along=[round(float(v), 3) + 0.0 for v in d],
                             moves=f"{round(2 * np.pi * ring.r_pitch, 2)} LDU per turn of {with_id}",
                             **({"no_room": dict(collides_with=bl[:6])} if bl else {"room": True})))
    rows.sort(key=lambda r: "no_room" in r)
    return dict(new=name[:-4] if name.lower().endswith(".dat") else name, meshing_with=with_id, places=rows,
                how=("add_part(rack, at=..., rot=...) puts it there; it may sit anywhere along `runs_along` and still "
                     "mesh. A rack that should move needs a carrier that slides (an axle through round holes, a "
                     "beam between two guides) and nothing fixed in its way"))


def gear_places(s, gear: str, with_id: str, model=None, limit: int = 12, step: float = 10.0, reach: float = 100.0) -> dict:
    mech, insts, owners, rep, mname = motion.build(s, model)
    scope, gears = mech.scope, mech.gears
    ks = [k for k, o in enumerate(owners) if o == with_id or o.split(".")[0] == with_id]
    ka = next((k for k in ks if gears.of(insts[k], scope) is not None), None)
    if not ks:
        raise KeyError(f"no part {with_id!r}")
    if ka is None:
        return dict(error=f"{with_id} is not a gear, a worm or a rack the gear tables know")
    ga = gears.of(insts[ka], scope)
    name = s._part_name(gear)
    new = s._item(name, 16)[0]
    gb = gears.of(new, scope)
    if gb is None:
        return dict(error=f"{gear} is not a gear or a worm the gear tables know")
    RA, tA = insts[ka].m[:3, :3], insts[ka].m[:3, 3]
    A = dict(k=ka, g=ga, o=RA @ ga.center + tA, u=_unit(RA @ ga.axis))
    if gb.kind == "rack":
        if ga.kind != "gear":
            return dict(error="a rack meshes with a gear: name a placed gear")
        return _rack_places(s, name, new, gb, A, ka, insts, owners, scope, with_id)
    if ga.kind == "rack":
        A["n"] = _unit(RA @ ga.normal)
    r_a = max((max(abs(r.s0), abs(r.s1)) + r.r_tip for r in ga.rings), default=ga.half + 8.0) if ga.kind != "rack" else ga.half + 8.0
    r_b = max(max(abs(r.s0), abs(r.s1)) + r.r_tip for r in gb.rings)
    rows = s.open_connectors([float(v) for v in A["o"]], within=r_a + r_b + 30.0, model=model)
    # lines: free holes and free shafts, those on one line taken together
    lines = []
    for r in rows:
        if r["what"] not in ("pin hole", "axle hole", "axle", "pin + axle"):
            continue
        if r["id"].split(":")[0].split(".")[0] == with_id.split(".")[0]:
            continue
        u = _unit(np.asarray(r["axis"], float))
        p = np.asarray(r["at"], float)
        foot = p - u * (p @ u)
        for ln in lines:
            if abs(abs(float(ln["u"] @ u)) - 1) < 1e-3 and np.linalg.norm(ln["foot"] - foot) < 0.6:
                ln["on"].append(r)
                break
        else:
            lines.append(dict(u=u, foot=foot, p=p, on=[r]))
    from .collide import Collider
    col = Collider(lambda ins: scope.flat(ins.part), s.an.cache)
    keys = [s.an._key(scope, i.part) for i in insts]
    lo, hi = col.aabbs(insts, keys)
    solid = np.array([i.role in ("part", "chain") for i in insts])
    kb = s.an._key(scope, new.part)
    f_new = scope.flat(new.part)
    blo, bhi = f_new.bbox()
    corners = np.array([[x, y, z] for x in (blo[0], bhi[0]) for y in (blo[1], bhi[1]) for z in (blo[2], bhi[2])])

    def trial(c, ub):
        R = _onto(_unit(gb.axis), ub)
        m = np.eye(4)
        m[:3, :3] = R
        m[:3, 3] = c - R @ gb.center
        ins = copy.copy(new)
        ins.m = m
        return ins

    def blockers(ins, skip):
        cw = corners @ ins.m[:3, :3].T + ins.m[:3, 3]
        a0, a1 = cw.min(0), cw.max(0)
        out = []
        for k in np.where(solid & (lo <= a1).all(1) & (hi >= a0).all(1))[0]:
            k = int(k)
            if k == ka or owners[k].split(".")[0] in skip:
                continue
            if col.test(ins, insts[k], kb, keys[k], delta=0.45) is not None:
                o = owners[k].split(".")[0]
                if o not in out:
                    out.append(o)
        return out

    found = []
    for ln in lines:
        u = ln["u"]
        p0 = ln["p"] + u * float((A["o"] - ln["p"]) @ u)
        if np.linalg.norm(p0 - A["o"]) > r_a + r_b + 10.0:
            continue
        flips = (1.0, -1.0) if len(gb.rings) > 1 or any(abs(r.s0 + r.s1) > 1.0 for r in gb.rings) else (1.0,)
        if ga.kind == "gear" and gb.kind == "gear" and abs(float(u @ A["u"])) < 0.05 and \
                abs(float((ln["p"] - A["o"]) @ _unit(np.cross(A["u"], u)))) <= 3.5:
            # the two axles cross: the new gear's place on this line is worked out, not looked for on a lattice (a
            # clean mesh has each gear the other's pitch radius from the crossing - 17 LDU for two 12-tooth bevels,
            # which a search in steps of half a stud passed by, and took 10 or 20 for it)
            _, _, XL = _crossing(A["o"], A["u"], ln["p"], u)
            skip = {r_["id"].split(":")[0].split(".")[0] for r_ in ln["on"] if r_["what"] in ("axle", "pin + axle")}
            seen_ = set()
            for flip in flips:
                for ra in ga.rings:
                    for rb in gb.rings:
                        for sd in ((float(gb.face),) if gb.face else (1.0, -1.0)):
                            c = XL - u * flip * _cross_fit(gb, rb, ra.r_pitch, sd * 1000.0)[4]
                            m, _ = _pair(A, dict(k=-1, g=gb, o=c, u=u * flip))
                            t = float((c - p0) @ u)
                            if m is None or m.how != "crossed" or (round(t, 1), flip) in seen_:
                                continue
                            seen_.add((round(t, 1), flip))
                            ins = trial(c, u * flip)
                            found.append(dict(line=ln, flip=flip, t=t, mesh=m, blocked=blockers(ins, skip), ins=ins,
                                              span=[t, t]))
            continue
        for flip in flips:
            hits = []
            for t in np.arange(-reach, reach + 1e-9, step):
                c = p0 + u * t
                B = dict(k=-1, g=gb, o=c, u=u * flip)
                m, _ = _pair(A, B)
                if m is not None:
                    hits.append((float(t), m))
            # runs of neighbouring positions are one place: the middle of each, or the nearest to it with room
            run = []
            for h in hits + [None]:
                if h is not None and (not run or abs(h[0] - run[-1][0]) <= step + 1e-6):
                    run.append(h)
                    continue
                if run:
                    mid = (run[0][0] + run[-1][0]) / 2
                    # a shaft already on this line goes through the gear's hole: that is the joint, not a collision
                    skip = {r_["id"].split(":")[0].split(".")[0] for r_ in ln["on"] if r_["what"] in ("axle", "pin + axle")}
                    best = None
                    for t, m in sorted(run, key=lambda x: abs(x[0] - mid)):
                        ins = trial(p0 + u * t, u * flip)
                        bl = blockers(ins, skip)
                        if best is None or (not bl and best[2]):
                            best = (t, m, bl, ins)
                        if not bl:
                            break
                    found.append(dict(line=ln, flip=flip, t=best[0], mesh=best[1], blocked=best[2], ins=best[3],
                                      span=[run[0][0], run[-1][0]]))
                run = [h] if h is not None else []
    out_rows = []
    for f in sorted(found, key=lambda f: (bool(f["blocked"]), abs(f["t"]), len(f["line"]["on"]))):
        m = f["mesh"]
        new_is_a = m.a == -1
        n_new, n_old = (m.na, m.nb) if new_is_a else (m.nb, m.na)
        if m.how == "worm":
            worm_new = (new_is_a and gb.kind == "worm") or (not new_is_a and gb.kind == "worm")
            ratio = (f"{with_id} turns 1/{n_old} of a turn per turn of the new worm" if worm_new else
                     f"the new gear turns 1/{n_new} of a turn per turn of the worm {with_id}; it cannot drive the worm")
        else:
            fr = Fraction(int(n_old), int(n_new))
            ratio = f"the new gear turns {'-' if m.how == 'parallel' else ''}{fr} per turn of {with_id}" + \
                (" (the other way round)" if m.how == "parallel" else "")
        c = f["ins"].m[:3, :3] @ gb.center + f["ins"].m[:3, 3]
        on = f["line"]["on"]
        shafts = [r for r in on if r["what"] in ("axle", "pin + axle")]
        holes = [r for r in on if r["what"] in ("pin hole", "axle hole")]
        row = dict(on=[r["id"] for r in on[:4]], what=", ".join(sorted({r["what"] for r in on})),
                   gear_centre=[round(float(v), 1) for v in c], axis=[round(float(v), 3) + 0.0 for v in f["line"]["u"] * f["flip"]],
                   mesh=f"{m.how} {n_old}:{n_new}", ratio=ratio,
                   rot=[round(float(v), 6) + 0.0 for v in f["ins"].m[:3, :3].ravel()],
                   at=[round(float(v), 2) + 0.0 for v in f["ins"].m[:3, 3]])
        if f["blocked"]:
            row["no_room"] = dict(collides_with=f["blocked"][:6])
        else:
            row["room"] = True
        if m.how == "crossed":
            d_old = m.devb if new_is_a else m.deva
            if abs(d_old) >= 1.0:
                # the new gear is put where its own teeth want it; the placed one is a little off for this line
                ua_ = A["u"] * (1.0 if float((np.asarray(f["line"]["p"], float) - A["o"]) @ A["u"]) > 0 else -1.0)
                row["note"] = (f"{with_id} itself sits {abs(d_old):.1f} LDU {'nearer to' if d_old < 0 else 'further from'} "
                               f"this line than a clean mesh has it: better {abs(d_old):.1f} LDU along "
                               f"{[round(float(x), 3) + 0.0 for x in (ua_ if d_old > 0 else -ua_)]}")
        # which way round it goes on the shaft: a gear with teeth on one face has to be told (attach() takes the
        # first seat, and that was the face turned away as often as not)
        way = ""
        if gb.face and m.how == "crossed":
            own = [round(float(v), 3) + 0.0 for v in _unit(gb.axis) * gb.face]
            to_ = [round(float(v), 3) + 0.0 for v in f["ins"].m[:3, :3] @ (_unit(gb.axis) * gb.face)]
            way = f", align=[{own}, {to_}]"
            row["teeth_face"] = to_
        if shafts:
            # (the shaft that reaches this place: of two in one line, either side of a differential, the first
            # was named for both seats - and the gear, asked onto a shaft that ends 70 LDU short of its place,
            # was put at that shaft's nearest free one)
            def short_of(r_):
                u_ = _unit(np.asarray(r_["axis"], float))
                return max(0.0, abs(float((c - np.asarray(r_["at"], float)) @ u_)) - float(r_.get("length", 0.0)) / 2)
            sh = min(shafts, key=short_of)
            row["how"] = (f"a shaft is there already: attach('{gear}', onto=['{sh['id'].split(':')[0]}'], "
                          f"slide_to={row['at']}{way})")
            if short_of(sh) > 1.0:
                row["how"] += (f" - but {sh['id'].split(':')[0]} ends {short_of(sh):.0f} LDU short of the gear's "
                               f"middle here: a longer axle, or one more in line with it")
        elif holes:
            row["how"] = (f"put an axle through {holes[0]['id']} (attach(<axle>, to=['{holes[0]['id']}'])), then "
                          f"attach('{gear}', onto=[<that axle>], slide_to={row['at']}{way})")
        out_rows.append(row)
    res = dict(new=name[:-4] if name.lower().endswith(".dat") else name, meshing_with=with_id, places=out_rows[:limit],
               lines_looked_at=len(lines))
    if len(out_rows) > limit:
        res["more"] = len(out_rows) - limit
    if not out_rows:
        need = []
        r1 = lambda v: [round(float(x), 1) + 0.0 for x in v]
        nearly = []
        if ga.kind == "gear" and gb.kind == "gear":
            # a single bevel has its teeth on one face: never side by side (the mesh test says the same)
            one_face = lambda g: "bevel" in (g.title or "").lower() and "double" not in (g.title or "").lower()
            if not (one_face(ga) or one_face(gb)):
                for ra in ga.rings:
                    # (where that ring of the placed part is: a housing with a gear at each end has them a way apart)
                    at_ = A["o"] + A["u"] * (ra.s0 + ra.s1) / 2
                    for rb in gb.rings:
                        need.append(dict(teeth=[ra.n, rb.n], parallel_axles_apart=round(ra.r_pitch + rb.r_pitch, 2),
                                         **({"its_ring_is_at": r1(at_)} if len(ga.rings) > 1 else {})))
            crossed, nearly = _crossed_need(A, gb, lines, with_id)
            need += crossed
            res["its_axis"] = dict(through=r1(A["o"]), along=[round(float(x), 3) + 0.0 for x in A["u"]])
        elif "worm" in (ga.kind, gb.kind):
            g_, w_ = (gb, ga) if ga.kind == "worm" else (ga, gb)
            for r in g_.rings:
                need.append(dict(teeth=r.n, axles_at_right_angles_apart=round(r.r_pitch + w_.rings[0].r_pitch, 2)))
        elif ga.kind == "rack" and gb.kind == "gear":
            # a pinion on the placed rack: its axle square to the rack's run and across its teeth, its pitch circle
            # on the rack's pitch line - anywhere along the rack (a rack 87761 alone gave places [] and needs [],
            # and a Technic designer gave up its steering rack; round 37)
            n_, run_ = A["n"], A["u"]
            side_ = _unit(np.cross(run_, n_))
            v3 = lambda v: [round(float(x), 3) + 0.0 for x in v]
            for rb in gb.rings:
                need.append(dict(teeth=rb.n, pinion_on_the_rack=dict(
                    axle_through=r1(A["o"] + n_ * rb.r_pitch), axle_along=v3(side_),
                    over_its_pitch_line_ldu=round(float(rb.r_pitch), 2), out_of_its_teeth=v3(n_),
                    or_anywhere_along=v3(run_), half_its_toothed_length_ldu=round(float(ga.half), 1),
                    the_rack_moves_per_turn_ldu=round(2 * math.pi * float(rb.r_pitch), 1))))
        res["none"] = ("no free hole or shaft near it lies where the new part would mesh: `needs` says where its axle "
                       "has to be (side by side at that distance from the placed one's, or square to it and crossing "
                       "its axis at the point given) - add a beam or a brick with a hole there")
        res["needs"] = need[:6]
        if nearly:
            res["nearly"] = nearly[:4]
            res["none"] += ("; `nearly`: free lines that cross the placed gear's axis in the wrong place, and what "
                            "would bring the two into mesh")
    return res
