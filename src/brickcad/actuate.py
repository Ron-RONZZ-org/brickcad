"""Where a linear actuator goes. Between a part that swings and what it swings on, an actuator is the third side
of a triangle: from the pivot to the hole its body turns in, from the pivot to the hole its piston's end holds,
and its own length between those two - which the screw changes. Given the swinging part and the actuator, this
lists the pairs of free holes it fits between as the model is drawn, and for each how far the part swings over
the stroke and with what leverage. (The agent that built the third crane of the design runs wrote its own search
for this, and named a helper for it first among what it missed.)"""
from __future__ import annotations

import math

import numpy as np

from . import motion
from .ldraw import norm_name

HOLES = ("pin hole", "axle hole")
SHAFTS = ("axle", "pin + axle", "pin")
# An actuator carried by its bracket: the bracket's ears give a hinge line square to the screw, behind the
# input, and a bevel on that line drives the input however the actuator swings (the way the large actuator is
# built into the sets, and into two of the cranes of the design runs). {actuator: (bracket, how far behind
# the actuator's own origin the ears' line crosses its axis, LDU)} - measured on the bracket seated on the body.
BRACKETS = {"61927": ("61904", 50.0)}


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _mounts_of_part(s, name) -> list:
    """An actuator that is one part in the file: each pair of a hole of its body and a hole of its piston's end
    that lie parallel and across the screw - what it can be carried by - with the distance between the two
    along the screw when it is in, their distance across it, and the stroke."""
    roles = motion.actuator_roles(s, name)
    if not roles:
        return []
    conns = {f"c{c['i']}": c for c in s.connectors(norm_name(name)) if not isinstance(c["i"], str)}
    way = None
    for k in roles["inside"]:
        c = conns.get(k)
        if c is not None and "(" in c["what"] and c["length"] >= 40.0:        # the piston's slide in the body
            way = _unit(c["axis"])
            break
    if way is None and roles.get("way"):
        way = _unit(roles["way"])                   # (no slide drawn between body and piston: the table's way)
    if way is None:
        return []
    out = []
    for kb in roles["body"]:
        b = conns.get(kb)
        if b is None or b["what"] not in HOLES or abs(float(_unit(b["axis"]) @ way)) > 0.05:
            continue
        for kp in roles["piston"]:
            p = conns.get(kp)
            if p is None or p["what"] not in HOLES or abs(abs(float(_unit(p["axis"]) @ _unit(b["axis"]))) - 1) > 0.01:
                continue
            a = _unit(b["axis"])
            d = np.asarray(p["at"], float) - np.asarray(b["at"], float)
            d = d - a * float(d @ a)                               # between the two holes' lines
            along = float(d @ way)
            if along < 0:
                along = -along
            off = float(np.linalg.norm(d - way * float(d @ way)))
            same = next((m for m in out if abs(m["along"] - (along - roles["out_now_ldu"])) < 0.05 and
                         abs(m["off"] - off) < 0.05), None)
            if same is not None:                               # another pair of its holes the same distance apart
                if same["eye"] == kp:
                    same["body"] += f" or {kb}"
                else:
                    same.setdefault("or_", []).append(f"{kb} and {kp}")
                continue
            out.append(dict(body=kb, eye=kp, along=along - roles["out_now_ldu"], off=off, stroke=roles["stroke_ldu"],
                            body_what=b["what"], eye_what=p["what"]))
    stem = norm_name(name).lower().removesuffix(".dat").removesuffix("-f1").removesuffix("-f2")
    if stem in BRACKETS:
        br, behind = BRACKETS[stem]
        # (the input sits at the origin end; the piston's holes lie the other way along the screw)
        org = np.zeros(3)
        for kp in roles["piston"]:
            p = conns.get(kp)
            if p is None or p["what"] not in HOLES or abs(float(_unit(p["axis"]) @ way)) > 0.05:
                continue
            along = abs(float((np.asarray(p["at"], float) - org) @ way)) + behind
            out.append(dict(body=f"the ears of a {br} bracket on its input end (the hinge line {behind:g} LDU behind "
                                 f"the input: a bevel on that line drives it as it swings)",
                            eye=kp, along=along - roles["out_now_ldu"], off=0.0, stroke=roles["stroke_ldu"],
                            body_what="pin hole", eye_what=p["what"], bracket=br))
    out.sort(key=lambda m: -m["along"])
    return out


def _still(mech) -> set:
    """The bodies no motion of the model moves: the frame in the wide sense. (A tower held by a pin here and an
    axle there is a body of its own to the solver, kept still by the loops it is in - not part of the one body
    called the ground.)"""
    moving = set()
    for g in mech.groups():
        try:
            ms = g.motions()
        except Exception:
            ms = []
        for _, V in ms:
            for b, c in g.col.items():
                if float(np.linalg.norm(V[c:c + 6])) > 1e-7:
                    moving.add(b)
    return (set(mech.body_parts) - moving) | set(mech.grounds)


def _fixed_line(mech, body, u, still, tol=0.6):
    """The line a body turns about against the frame, if it has one along u: a joint with the frame itself, or
    with a shaft that turns in the frame on the same line. Returns a point of it, or None."""
    from .kinematics import _AXIAL
    mine = [r for r in mech.rels if body in (r.a, r.b) and r.kind in _AXIAL and r.u is not None
            and abs(abs(float(_unit(r.u) @ u)) - 1) < 1e-3]
    for r in mine:
        other = r.b if r.a == body else r.a
        if other in still:
            return np.asarray(r.p, float)
    for r in mine:
        other = r.b if r.a == body else r.a
        for q in mech.rels:
            if other in (q.a, q.b) and q is not r and q.kind in _AXIAL and q.u is not None and \
                    (q.b if q.a == other else q.a) in still and abs(abs(float(_unit(q.u) @ u)) - 1) < 1e-3:
                d = np.asarray(q.p, float) - np.asarray(r.p, float)
                if float(np.linalg.norm(d - u * float(d @ u))) <= tol:
                    return np.asarray(r.p, float)
    return None


def actuator_places(s, swings: str, actuator: str = "", closed: float | None = None, stroke: float | None = None,
                    model=None, limit: int = 12, ground: str | None = None, want_deg: float = 0.0) -> dict:
    mech, insts, owners, rep, mname = motion.build(s, model, ground or None)
    ks = [k for k, o in enumerate(owners) if o == swings or o.split(".")[0] == swings]
    if not ks:
        raise KeyError(f"no part {swings!r}")
    bb = mech.body_of(ks[0])
    still = _still(mech)
    if bb in still:
        return dict(error=f"{swings} is part of the frame here (what everything else moves against): name the part "
                          f"that should swing, or pass ground=<a part that stays still>")
    from .kinematics import _AXIAL
    piv = next((r for r in mech.rels if bb in (r.a, r.b) and r.kind in _AXIAL and r.u is not None and
                (r.b if r.a == bb else r.a) in still), None)
    P0 = None
    if piv is not None:
        u, P0 = _unit(piv.u), np.asarray(piv.p, float)
    else:
        # on a shaft that turns in the frame
        for r in mech.rels:
            if bb in (r.a, r.b) and r.kind in _AXIAL and r.u is not None:
                p_ = _fixed_line(mech, bb, _unit(r.u), still)
                if p_ is not None:
                    u, P0 = _unit(r.u), p_
                    break
    if P0 is None:
        return dict(error=f"{swings} does not swing on the frame yet: put it on its pivot first (a pin or an axle "
                          f"through it and the frame), then ask again")
    # what swings with it about that line (a boom of two beams on one axle is two bodies until something ties them)
    boom_bodies = {bb}
    for b in mech.body_parts:
        if b in still or b == bb:
            continue
        p_ = _fixed_line(mech, b, u, still)
        if p_ is not None and float(np.linalg.norm((p_ - P0) - u * float((p_ - P0) @ u))) <= 0.6:
            boom_bodies.add(b)
    # the actuator: its length between the two holes that carry it, in and out
    one_part, hinge, act_bodies, mounts, held_now = False, None, set(), [], None
    act_id = actuator if actuator and any(o.split(".")[0] == actuator for o in owners) else None
    if act_id is not None:
        ka = [k for k, o in enumerate(owners) if o.split(".")[0] == act_id]
        sc = next((x for x in mech.screws if x.pc in ka or x.pb in ka), None)
        if sc is None:
            return dict(error=f"{actuator} is no linear actuator the tables know (mechanism() lists them under "
                              f"`actuators`): give its part name, or closed= and stroke= in LDU")
        ref = s.find(act_id, model)
        one_part = motion.actuator_roles(s, ref.name) is not None
        body_b, pist_b = mech.body_of(sc.pc), mech.body_of(sc.pb)
        act_bodies = {body_b, pist_b, mech.body_of(sc.pa)}
        boom_bodies -= act_bodies
        way = _unit(sc.u)
        out_now, st_ = (sc.out or (0.0, stroke or 0.0))
        if abs(float(way @ u)) > 0.05:
            return dict(error=f"{actuator} does not lie square to the line {swings} swings about "
                              f"({[round(float(x), 3) for x in u]}): it pushes across that line or not at all")
        # the hole its piston's end holds: the piston piece's holes along the pivot's direction
        from .connect import world_connectors
        W = world_connectors(insts, s.an.cdb, mech.scope)
        mid = lambda k: W.O[k] + W.A[k] * (W.conns[k].s0 + W.conns[k].total / 2)
        eyes = [k for k in range(len(W.inst)) if mech.body_of(int(W.inst[k])) == pist_b and W.conns[k].kind == "cyl"
                and not W.conns[k].male and not W.conns[k].group and abs(abs(float(W.A[k] @ u)) - 1) < 1e-3]
        hp = _fixed_line(mech, body_b, u, still)
        if hp is None:
            return dict(error=f"{actuator} is in the model but its body does not swing on the frame yet about a line "
                              f"along {[round(float(x), 3) for x in u]}: hinge it (or its bracket) first - or give the "
                              f"part's name instead of its id to have both ends looked for")
        if not eyes:
            return dict(error=f"the piston of {actuator} has no hole along {[round(float(x), 3) for x in u]}: turn the "
                              f"actuator about its own axis so that its end's hole lies along the pivot")
        hinge = hp
        seen = set()
        own = s.connectors(act_id, model) if one_part else []       # (a one-part actuator: the part's own numbering)

        def label(k):
            if one_part:
                near_ = [c for c in own if not isinstance(c["i"], str) and "hole" in c["what"] and
                         float(np.linalg.norm(np.asarray(c["at"], float) - mid(k))) <= 1.5]
                if near_:
                    return f"{act_id}:c{near_[0]['i']}"
            return f"{owners[int(W.inst[k])]}:c{int(W.idx[k])}"
        for k in eyes:
            d = mid(k) - hp
            d = d - u * float(d @ u)
            along, off = float(d @ way), float(np.linalg.norm(d - way * float(d @ way)))
            key = (round(along, 1), round(off, 1))
            if key in seen:
                continue
            seen.add(key)
            mounts.append(dict(body="its hinge", eye=label(k), along=along - out_now, off=off, stroke=float(st_),
                               at=mid(k)))
        st_all = float(st_)
        # what its piston's end holds now, if anything of the swinging part
        for r in mech.rels:
            if pist_b in (r.a, r.b) and (r.b if r.a == pist_b else r.a) in boom_bodies and r.kind in _AXIAL \
                    and r.u is not None and abs(abs(float(_unit(r.u) @ u)) - 1) < 1e-3:
                d = np.asarray(r.p, float) - hp
                d = d - u * float(d @ u)
                along, off = float(d @ way), float(np.linalg.norm(d - way * float(d @ way)))
                held_now = dict(mnt=dict(body="its hinge", eye="", along=along - out_now, off=off, stroke=float(st_)),
                                p=np.asarray(r.p, float))
                break
    elif actuator:
        mounts = _mounts_of_part(s, s._part_name(actuator))
        if not mounts:
            return dict(error=f"{actuator} is no one-part linear actuator the tables know (61927-f1, 92693c01-f1, "
                              f"40918-f1, 43097-f1): give closed= (LDU between the two holes that carry it, piston in) "
                              f"and stroke=")
        one_part = True
        st_all = mounts[0]["stroke"]
    elif closed and stroke:
        mounts = [dict(body="", eye="", along=float(closed), off=0.0, stroke=float(stroke))]
        st_all = float(stroke)
    else:
        return dict(error="name the actuator (a part such as 61927-f1, or the id of one placed and hinged), or give "
                          "closed= and stroke= in LDU")
    e1 = _unit(np.cross(u, [1.0, 0, 0] if abs(u[0]) < 0.9 else [0, 1.0, 0]))
    e2 = np.cross(u, e1)
    flat = lambda p: np.array([float((np.asarray(p, float) - P0) @ e1), float((np.asarray(p, float) - P0) @ e2)])
    reach = max(m["along"] + m["stroke"] + m["off"] for m in mounts) + 40.0
    # (every one within reach, along the pivot's direction: the listing's usual cut at the 60 nearest left a
    # boom's far end out)
    rows = s.open_connectors([float(v) for v in P0], within=reach + 200.0, model=model,
                             axis=[float(v) for v in u], limit=None)
    sides = {"boom": [], "frame": []}
    for r in rows:
        if r["what"] not in HOLES + SHAFTS or abs(abs(float(_unit(r["axis"]) @ u)) - 1) > 1e-3:
            continue
        top = r["id"].split(":")[0]
        k = next((kk for kk, o in enumerate(owners) if o == top), None)
        if k is None:
            continue
        b = mech.body_of(k)
        if b is None:
            # a pin (it is the joint between what it goes through, no body of its own): it belongs with what
            # holds it - a pin left standing in a boom's hole carries the piston's end as well as the hole would
            b = next((x for x in (mech.body_of(j.b if j.a == k else j.a) for j in rep.joints if k in (j.a, j.b))
                      if x is not None), None)
        if b is None or b in act_bodies:
            continue
        side = "boom" if b in boom_bodies else "frame" if b in still else None
        q = flat(r["at"])
        if side is None:
            # a shaft that turns in the frame, or in the swinging part, on this very line: the line belongs to
            # what carries the shaft though the shaft turns (the crank's axle an actuator's bracket hangs on;
            # the axle through a boom's two beams that the piston's end sits on)
            from .kinematics import _AXIAL as _AX
            for rl in mech.rels:
                if b not in (rl.a, rl.b) or rl.kind not in _AX or rl.u is None or abs(abs(float(_unit(rl.u) @ u)) - 1) > 1e-3:
                    continue
                if float(np.linalg.norm(flat(rl.p) - q)) > 0.6:
                    continue
                o = rl.b if rl.a == b else rl.a
                side = "boom" if o in boom_bodies else "frame" if o in still else None
                if side:
                    break
            if side is None:
                continue
        for ln in sides[side]:
            if float(np.linalg.norm(ln["q"] - q)) <= 0.6:
                ln["on"].append(r)
                break
        else:
            sides[side].append(dict(q=q, on=[r]))
    frame_lines = sides["frame"]
    if hinge is not None:
        frame_lines = [dict(q=flat(hinge), on=[], hinge=True)]
    def weigh(mnt, F, B):
        """The triangle pivot - frame hole - swinging hole with this actuator between the two holes."""
        L = lambda e: math.hypot(mnt["off"], mnt["along"] + e)
        rf, rb = float(np.linalg.norm(F["q"])), float(np.linalg.norm(B["q"]))
        if rf < 15.0 or rb < 15.0:
            return None
        now = float(np.linalg.norm(B["q"] - F["q"]))
        lo_, hi_ = abs(rf - rb), rf + rb
        # the part of the stroke over which the three points make a triangle
        e_of = lambda Lx: math.sqrt(max(Lx * Lx - mnt["off"] ** 2, 0.0)) - mnt["along"]
        e0, e1_ = max(0.0, e_of(lo_ + 0.5)), min(mnt["stroke"], e_of(hi_ - 0.5))
        if e1_ - e0 < 5.0:
            return None
        th = lambda e: math.degrees(math.acos(max(-1.0, min(1.0, (rf * rf + rb * rb - L(e) ** 2) / (2 * rf * rb)))))
        arm = lambda e: rf * rb * math.sin(math.radians(th(e))) / max(L(e), 1e-9)
        th_now = math.degrees(math.acos(max(-1.0, min(1.0, float(F["q"] @ B["q"]) / (rf * rb)))))
        e_now = e_of(now) if now >= mnt["off"] else None
        fits = e_now is not None and -0.5 <= e_now <= mnt["stroke"] + 0.5
        as_is = fits and (abs(e_now) <= 1.0 or not one_part or act_id is not None)
        # does pushing out lift it? Turn the swinging hole a degree the way that opens the angle
        sg = 1.0 if float(F["q"][0] * B["q"][1] - F["q"][1] * B["q"][0]) >= 0 else -1.0
        a_ = math.radians(sg)
        Bq = np.array([B["q"][0] * math.cos(a_) - B["q"][1] * math.sin(a_),
                       B["q"][0] * math.sin(a_) + B["q"][1] * math.cos(a_)])
        up = float((e1 * (Bq[0] - B["q"][0]) + e2 * (Bq[1] - B["q"][1]))[1]) < 0        # +y is down
        arms = [arm(e0), arm(e1_)]
        return dict(mnt=mnt, F=F, B=B, rf=rf, rb=rb, now=now, e_now=e_now, fits=fits, as_is=as_is,
                    swing=th(e1_) - th(e0), turn=[th(e0) - th_now, th(e1_) - th_now], up=up, arms=arms, e=[e0, e1_],
                    poor=min(arms) < 8.0 or e1_ < mnt["stroke"] - 1.0 or e0 > 1.0)
    found = [f for f in (weigh(mnt, F, B) for mnt in mounts for F in frame_lines for B in sides["boom"]) if f is not None]
    # those that use the whole stroke with leverage to spare come first (a pair that goes in but comes into line
    # with the pivot after a tenth of the stroke is no place to send a designer to), of them the ones that swing
    # as far as was asked, then the ones that go in as the model stands, then by swing and leverage together:
    # the widest swing alone is the pair with the least force behind it
    found.sort(key=lambda f: (f["poor"], f["swing"] < float(want_deg or 0.0), not f["as_is"], not f["fits"],
                              -f["swing"] * min(min(f["arms"]), 60.0)))
    r1 = lambda v: round(float(v), 1) + 0.0

    def tell(f):
        mnt = f["mnt"]
        row = dict(on_swinging_part=[x["id"] for x in f["B"]["on"][:3]],
                   **({"on_frame": [x["id"] for x in f["F"]["on"][:3]]} if not f["F"].get("hinge") else {}),
                   from_pivot_ldu=dict(swinging_hole=r1(f["rb"]), frame_hole=r1(f["rf"])), apart_now_ldu=r1(f["now"]))
        if mnt["body"] and mnt["eye"] and act_id is None:
            row["carried_by"] = dict(body_hole=mnt["body"], piston_end=mnt["eye"],
                                     **({"or": mnt["or_"]} if mnt.get("or_") else {}))
        elif act_id is not None and mnt["eye"]:
            row["piston_end"] = mnt["eye"]
        if f["e_now"] is None or not f["fits"]:
            short = f["e_now"] is None or f["e_now"] < 0
            row["as_drawn"] = (f"does not go in as the model stands: the two holes are "
                               f"{'too near' if short else 'too far apart'} for it"
                               + (f" by {abs(f['e_now']) if short else f['e_now'] - mnt['stroke']:.1f} LDU" if f["e_now"] is not None else "")
                               + f" - it would with {swings} turned {f['turn'][0]:+.1f} degrees from where it is drawn "
                                 f"(piston in)")
        elif abs(f["e_now"]) <= 1.0:
            row["as_drawn"] = "goes in as the model stands, piston in"
        else:
            row["as_drawn"] = (f"fits as the model stands with the piston {f['e_now']:.1f} LDU out" +
                               (" - a one-part actuator is drawn with its piston in: turn the swinging part "
                                f"{f['turn'][0]:+.1f} degrees first, or take a pair that goes in as it is"
                                if one_part and act_id is None else ""))
        row["swings_deg"] = r1(f["swing"])
        row["from_how_it_is_drawn_deg"] = [r1(f["turn"][0]), r1(f["turn"][1])]
        row["pushing_out"] = "lifts it" if f["up"] else "lowers it"
        row["leverage_ldu"] = [r1(f["arms"][0]), r1(f["arms"][1])]
        if f["e"][1] < mnt["stroke"] - 1.0:
            row["stroke_used_ldu"] = [r1(f["e"][0]), r1(f["e"][1])]
            row["note"] = (f"the piston cannot come all the way out here: {r1(f['e'][1])} LDU of its {r1(mnt['stroke'])}, "
                           f"then pivot and both holes stand in one line")
        elif f["e"][0] > 1.0:
            row["stroke_used_ldu"] = [r1(f["e"][0]), r1(f["e"][1])]
        if min(f["arms"]) < 8.0:
            row["weak"] = ("at one end the actuator pushes nearly along the line to the pivot (leverage under 8 LDU): "
                           "little force to turn the part there, and a heavy load on the pivot")
        return row
    out_rows = [tell(f) for f in found[:limit]]
    res = dict(swings=swings, pivot=dict(through=[r1(v) for v in P0], along=[round(float(v), 3) + 0.0 for v in u]),
               actuator=dict(**({"placed": act_id} if act_id else {"part": actuator} if actuator else {}),
                             stroke_ldu=r1(st_all),
                             between_its_holes_piston_in_ldu=sorted({r1(math.hypot(m["off"], m["along"])) for m in mounts})),
               places=out_rows,
               looked_at=dict(holes_and_shafts_on_the_swinging_part=len(sides["boom"]),
                              on_the_frame=len(frame_lines) if hinge is None else "the actuator's own hinge"))
    if held_now is not None:
        f = weigh(held_now["mnt"], dict(q=flat(hinge), on=[], hinge=True), dict(q=flat(held_now["p"]), on=[]))
        if f is not None:
            row = tell(f)
            row.pop("on_swinging_part", None)
            res["as_it_is_attached_now"] = dict(at=[r1(v) for v in held_now["p"]], **row)
    if len(found) > limit:
        res["more"] = len(found) - limit
    if not out_rows:
        res["none"] = ("no pair of free holes along the pivot's direction is the right distance apart: the actuator "
                       "needs its two holes between "
                       f"{min(r1(math.hypot(m['off'], m['along'])) for m in mounts)} LDU (piston in) and "
                       f"{max(r1(math.hypot(m['off'], m['along'] + m['stroke'])) for m in mounts)} (out) apart, and "
                       "pivot and holes must not stand in one line")
    else:
        res["how"] = ("`swings_deg`: how far the part turns over the stroke; `from_how_it_is_drawn_deg`: where that "
                      "range lies from its drawn position (the way pushing out turns it is positive); "
                      "`leverage_ldu`: the actuator's lever arm about the pivot at either end - larger is easier "
                      "to lift with. A pair that goes in as the model stands needs nothing turned first.")
    return res


def actuator_plan(s, actuator: str = "", closed: float | None = None, stroke: float | None = None,
                  want_deg: float = 45.0, start_deg=(-5.0, 10.0), limit: int = 12, step: float = 20.0,
                  reach: float = 300.0, below_step: float | None = None) -> dict:
    """Before anything is built: where the actuator's hinge can stand, measured from the pivot of the part that
    is to swing, and how far along that part its piston's end goes, so that the part starts within `start_deg`
    of level with the piston in and has risen at least `want_deg` with it out. The same triangle as
    actuator_places(), on the stud lattice instead of on the holes of a model: what a designer works out on
    paper before choosing a tower's height. (Two crane designs in a row began with a search script for this.)"""
    if actuator:
        mounts = _mounts_of_part(s, s._part_name(actuator))
        if not mounts:
            return dict(error=f"{actuator} is no one-part linear actuator the tables know (61927-f1, 92693c01-f1, "
                              f"40918-f1, 43097-f1): give closed= (LDU between the two holes that carry it, piston in) "
                              f"and stroke=")
    elif closed and stroke:
        mounts = [dict(body="", eye="", along=float(closed), off=0.0, stroke=float(stroke))]
    else:
        return dict(error="name the actuator (a part such as 61927-f1), or give closed= and stroke= in LDU")
    lo_deg, hi_deg = float(min(start_deg)), float(max(start_deg))
    rows = []
    n_hx = int(reach // step)
    # (how far under the pivot the hinge can stand: on a lattice of beams 20 LDU like everything else, on a
    # tower of bricks and plates in steps of 8 - "a suggested 100 LDU cannot be built: I chose 96")
    v_step = float(below_step) if below_step else step
    for mnt in mounts:
        L = lambda e: math.hypot(mnt["off"], mnt["along"] + e)
        L0, L1 = L(0.0), L(mnt["stroke"])
        for ix in range(-n_hx, n_hx + 1):
            for iy in range(0, int(reach // v_step) + 1):
                hx, hy = ix * step, -iy * v_step            # the hinge: forward of the pivot, and below it
                rf = math.hypot(hx, hy)
                if rf < 30.0:
                    continue
                aH = math.degrees(math.atan2(hy, hx))
                for ib in range(2, int(reach // step) + 1):
                    rb = ib * step
                    if not (abs(rf - rb) + 1.0 < L0 and L1 < rf + rb - 1.0):
                        continue                            # no triangle at one end of the stroke
                    ph = lambda Lx: math.degrees(math.acos(max(-1.0, min(1.0, (rf * rf + rb * rb - Lx * Lx) / (2 * rf * rb)))))
                    t0, t1 = aH + ph(L0), aH + ph(L1)
                    if not (lo_deg <= t0 <= hi_deg) or t1 - t0 < want_deg:
                        continue
                    arm = lambda Lx: rf * rb * math.sin(math.radians(ph(Lx))) / Lx
                    a0, a1 = arm(L0), arm(L1)
                    if min(a0, a1) < 8.0:
                        continue
                    rows.append(dict(mnt=mnt, hx=hx, hy=hy, rb=rb, t=[t0, t1], arms=[a0, a1]))
    # the most leverage where it is least, then the more compact
    rows.sort(key=lambda r: (-round(min(r["arms"]) / 5.0), math.hypot(r["hx"], r["hy"]) + r["rb"]))
    r1 = lambda v: round(float(v), 1) + 0.0
    out_rows = []
    for r in rows[:limit]:
        mnt = r["mnt"]
        row = dict(hinge_from_the_pivot=dict(forward_ldu=r1(r["hx"]), below_ldu=r1(-r["hy"])),
                   piston_end_along_the_swinging_part_ldu=r1(r["rb"]),
                   swinging_part_deg=[r1(r["t"][0]), r1(r["t"][1])], swings_deg=r1(r["t"][1] - r["t"][0]),
                   leverage_ldu=[r1(r["arms"][0]), r1(r["arms"][1])])
        if mnt["body"]:
            row["carried_by"] = dict(body_hole=mnt["body"], piston_end=mnt["eye"],
                                     **({"or": mnt["or_"]} if mnt.get("or_") else {}))
        out_rows.append(row)
    res = dict(actuator=dict(**({"part": actuator} if actuator else {}), stroke_ldu=r1(mounts[0]["stroke"]),
                             between_its_holes_piston_in_ldu=sorted({r1(math.hypot(m["off"], m["along"])) for m in mounts})),
               asked=dict(starts_within_deg=[lo_deg, hi_deg], rises_at_least_deg=float(want_deg)),
               plans=out_rows, found=len(rows),
               how=("measured in the plane the part swings in, from its pivot: `forward` is the way the part points "
                    "when it lies level, `below` is down. `swinging_part_deg`: its angle above level with the piston "
                    "in and out. On the stud lattice (holes of beams a stud apart); the hinge is the hole or the axle "
                    "the actuator's body end turns on. Build the pivot and the hinge there, then actuator_places() "
                    "on the model confirms it on the real holes."))
    if not out_rows:
        res["none"] = ("no place on the stud lattice within reach gives that start and that rise with this actuator: "
                       "widen start_deg, ask for less, or take one with a longer stroke")
    return res


# ------------------------------------------------------------------- what an actuator holds, and its whole stroke
#
# A linear actuator holds what its piston's end is pinned to: the pivot the load turns on, the hinge the
# actuator's body turns on and the piston's pin are the corners of a triangle, and with the screw standing
# still none of its sides can change. That is so only while the pivot and the hinge stand on one rigid piece.
# Hinge the actuator on a shaft that is carried by a lever, or let the load's pivot ride on something that
# moves, and the three are a four-bar linkage: the load swings with the screw still - it sags, and "turn the
# knob" lowers it by gears rolling round, not by the screw. (The tracked excavator of the design runs: its
# boom dropped 18 degrees for 19 of the knob with the piston 0.2 LDU further out, every check passed and
# review() said nothing of it.) loads_not_held() asks the joints themselves: of all the motions they allow
# with every screw and every sprung slider held where it is, does one move the load against the actuator?

FREE_REL = 1e-6        # what is left of a motion of unit size between two bodies that are held to each other
DEAD = 8.0             # LDU of lever arm under which an actuator has no hold on its load (as actuator_places)


def loads_not_held(s, model=None, ground=None) -> list:
    """One row for each linear actuator whose load can still move against it with every screw still:
    {input, piston, body, load (the part at the piston's end), load_is, moves (how the load moves against the
    actuator), why (what was found loose, where it could be told), how}.
    A load that only spins on the piston's pin and is joined to nothing else - a sheave, a foot - is left
    out, and so is an actuator whose piston's end is joined to nothing (actuator_stroke() says that). Loose
    is what gets somewhere: a motion the joints allow for an instant is followed a little way with every
    screw still (_really_goes), and no shaft is taken to wander along its hole."""
    from . import kinematics
    mech, insts, owners, rep, mname = motion.build(s, model, ground)
    got = getattr(mech, "_loads_not_held", None)
    if got is not None:
        return got
    LC = kinematics.LC
    Z = np.zeros(3)
    out = []

    def title(k):
        f = s.lib.file(insts[k].part)
        return (" ".join(((f.title if f else "") or "").lstrip("=~_ ").split()))[:44]

    for g in mech.groups():
        scs = [sc for sc in g.screws if sc.rel is not None]
        if not scs:
            continue
        J, _, G, _ = g.build({})
        # A shaft does not wander along its hole - in every motion the kernel follows, and here: what stops it
        # (its own stop, a bush, the parts either side) is not in the joints. A bulldozer's blade was "loose"
        # by an axle with a stop sliding up through the beam it stands in.
        shafts = [r for r in g.rels if (r.kind == "cyl" or (r.kind == "pri" and r.lim is None))
                  and not any(r is sc.rel for sc in scs) and not any(r is x for x in g.held)]
        saved = g.held
        try:
            g.held = list(saved) + [sc.rel for sc in scs] + shafts
            H = g._held_rows({})
        finally:
            g.held = saved
        Nh = g._null(np.vstack([J, G, H]))
        if Nh.shape[1] == 0:
            continue

        def tw(b, v):
            k = g.col.get(b)
            if k is None:
                return Z, Z, np.asarray(mech.c0.get(b, Z), float)
            return v[k:k + 3] / LC, v[k + 3:k + 6], np.asarray(mech.c0[b], float)

        def at(b, v, p):                       # the velocity of the point p of body b
            w, vc, c = tw(b, v)
            return vc + np.cross(w, np.asarray(p, float) - c)

        def against(bl, bb):
            R = np.zeros((6, Nh.shape[1]))
            for j in range(Nh.shape[1]):
                wl, vl, cl = tw(bl, Nh[:, j])
                wb, vb, cb = tw(bb, Nh[:, j])
                R[:3, j] = (wl - wb) * LC
                R[3:, j] = vl - (vb + np.cross(wb, cl - cb))
            _, S, Vt = np.linalg.svd(R, full_matrices=False)
            if not len(S) or float(S[0]) < FREE_REL:
                return 0.0, None
            return float(S[0]), Nh @ Vt[0]

        def others(b, skip):
            got_ = {}
            for r in g.rels:
                if b in (r.a, r.b):
                    o = r.b if r.a == b else r.a
                    if o not in skip:
                        got_.setdefault(o, []).append(r)
            return got_

        for sc in scs:
            bc, bp, bi = mech.body_of(sc.pc), mech.body_of(sc.pb), mech.body_of(sc.pa)
            own = (bc, bp, bi)
            best = None
            for o, rs in others(bp, own).items():
                if len(others(o, ())) <= 1:
                    continue                    # (rides on the piston's pin and on nothing else: a sheave, a foot)
                mag, v = against(o, bc)
                if v is not None and (best is None or mag > best[0]):
                    best = (mag, v, o, rs[0])
            if best is None:
                continue
            mag, v, o, r = best
            if float(np.linalg.norm(tw(o, v)[0])) < 1e-12 and float(np.linalg.norm(tw(o, v)[1])) < 1e-12 \
                    and float(np.linalg.norm(tw(bc, v)[1])) < 1e-12:
                continue
            # (free for an instant by the numbers is not loose: followed a little way, does it get anywhere?)
            gets = _really_goes(g, mech, v, o, bc, scs, shafts)
            kl = r.pa if mech.body_of(r.pa) == o else r.pb
            wl, vl, cl = tw(o, v)
            wb, vb, cb = tw(bc, v)
            d = kinematics.describe_twist(wl - wb, vl - (vb + np.cross(wb, cl - cb)), cl)
            r3 = lambda x: [round(float(t), 1) for t in x]
            if d[0] == "turns" or (d[0] == "screws" and abs(d[4]) < 0.5):
                moves = f"turns against the actuator about a line along {[round(float(t), 2) for t in d[1]]} through {r3(d[2])}"
            elif d[0] == "slides":
                moves = f"slides against the actuator along {[round(float(t), 2) for t in d[1]]}"
            else:
                moves = "moves against the actuator"

            def big(b_):                        # a body by its largest part
                return owners[max(mech.body_parts[b_], key=lambda k_: _size(s, mech, insts[k_]))]

            def shaft(b_):                      # a body that is a shaft with what is on it: it turns, it carries
                return all(_shaft_part(title(k_)) for k_ in mech.body_parts[b_])

            def goes(b_):                       # the body moves, other than by turning where it is
                if b_ not in g.col:
                    return False
                w_, v_, c_ = tw(b_, v)
                if float(np.linalg.norm(w_)) * LC + float(np.linalg.norm(v_)) < 0.02 * scale:
                    return False
                if shaft(b_):                   # (a shaft that turns in place is where it was)
                    return any(float(np.linalg.norm(at(b_, v, r_.p))) > 0.05 * scale
                               for r_ in g.rels if b_ in (r_.a, r_.b) and r_.kind in ("rev", "cyl"))
                return True

            def piece(b_):
                n_ = len(mech.body_parts[b_])
                return f"{big(b_)} ({title(max(mech.body_parts[b_], key=lambda k_: _size(s, mech, insts[k_])))}" + \
                       (f", a piece of {n_} parts)" if n_ > 1 else ", a piece by itself)")

            # why: the corners of the triangle that do not stand still
            scale = max(float(np.linalg.norm(at(o, v, r.p))), 1e-9)       # how fast the piston's pin goes
            why = []
            carried = []                        # what carries the actuator's hinge, and moves
            hinge_still = False
            for o2 in others(bc, own):
                cs_ = [o2] if not shaft(o2) else [o3 for o3 in others(o2, own + (o,))]     # through the hinge shaft
                for c_ in cs_:
                    if goes(c_):
                        carried.append(piece(c_))
                    else:
                        hinge_still = True
            pivots_fixed, pivots_moving = [], []
            for o2, rs2 in others(o, own).items():
                cs_ = [(o2, rs2[0])] if not shaft(o2) else [(o3, rs2[0]) for o3 in others(o2, own + (o,))]
                for c_, r2 in cs_:
                    (pivots_moving if goes(c_) else pivots_fixed).append((piece(c_), np.asarray(r2.p, float), r2.u))
            if carried:
                why.append(f"the hinge the actuator's body turns on is not fixed: it is carried by "
                           f"{'; '.join(sorted(set(carried))[:3])}, which {'move' if len(set(carried)) > 1 else 'moves'} "
                           f"with the screw still")
            if pivots_moving:
                n_l = len(mech.body_parts[o])
                why.append(f"{owners[kl]} is {'a piece by itself' if n_l == 1 else f'a piece of {n_l} parts'} joined to "
                           f"{'; '.join(sorted({x[0] for x in pivots_moving})[:3])} by one pin each" +
                           (", and to nothing that stands still" if not pivots_fixed else "") +
                           ": a link that turns on those pins, not a part of what the actuator is there to move")
            in_line = False
            if not carried and hinge_still and pivots_fixed and not pivots_moving:
                # hinge and pivot both still, and the load free all the same: the three corners in one line
                hinge = next((np.asarray(r2.p, float) for o2, rs2 in others(bc, own).items() for r2 in rs2[:1]), None)
                P, u = pivots_fixed[0][1], pivots_fixed[0][2]
                if hinge is not None and u is not None:
                    u = _unit(u)
                    a_, q_ = hinge - P, np.asarray(r.p, float) - P
                    a_, q_ = a_ - (a_ @ u) * u, q_ - (q_ @ u) * u
                    ln = float(np.linalg.norm(q_ - a_))
                    arm = abs(float(np.cross(a_, q_) @ u)) / ln if ln > 1e-6 else 0.0
                    if arm < DEAD:
                        in_line = True
                        why.append(f"the actuator lies in line with the load's pivot (its lever arm about "
                                   f"{pivots_fixed[0][0]} is {arm:.1f} LDU): it has no hold there - move the "
                                   f"piston's pin or the hinge off that line (actuator_places() gives the lever "
                                   f"arm of every pair of holes)")
            if gets < GOES and not in_line:
                continue                        # (nowhere to go: held. In line with its pivot it rocks, and is said)
            row = dict(input=owners[sc.pa], piston=owners[sc.pb], body=owners[sc.pc], load=owners[kl],
                       load_is=title(kl), moves=f"with every screw still, {owners[kl]} {moves}",
                       why=why or None,
                       how="an actuator holds its load when the load's pivot and the hinge of the actuator's body "
                           "stand on ONE rigid piece and the piston's pin is on the load: a triangle only the "
                           "screw changes. Two beams joined by one pin turn on it; a second pin (or an axle) "
                           "off that line makes them one piece. mechanism() lists the model's free motions, "
                           "review() the frames of beams that fold")
            if owners[sc.pa] == owners[sc.pb] == owners[sc.pc]:
                row = dict(actuator=owners[sc.pa], **{k_: v_ for k_, v_ in row.items() if k_ not in ("input", "piston", "body")})
            out.append({k_: v_ for k_, v_ in row.items() if v_ is not None})
    try:
        mech._loads_not_held = out
    except Exception:
        pass
    return out


GOES = 2.0             # LDU (a turn counted at LC) a load has to get against its actuator to be loose on it


def _really_goes(g, mech, v, o, bc, scs, shafts=(), steps=4) -> float:
    """A motion the joints allow at the pose as built, followed a little way with every screw still (and no
    shaft of `shafts` sliding along its hole): how far the load `o` gets against the actuator's body `bc`
    before the joints come off or a screw would have to give (LDU; a turn counted at LC).
    Free for an instant by the numbers - a pin a hair out of its hole's line in a model drawn by hand, and the
    whole machine free to slew - is not loose. Of 25 official sets with actuators five were named, 15 loads in
    all: 12 of them get nowhere at all. Two more were a bulldozer's blade, free to nod because the two
    actuators that tilt it had not been made actuators (motion._actuators). One is left: the knee at the tip
    of 8258's crane, which is free as its file draws it. The boom this check was made for goes on - 28
    degrees in the 30 steps it was followed."""
    from .kinematics import LC
    c0 = mech.c0

    def cen(T, b):
        R, t = g._pose(T, b)
        return R @ np.asarray(c0[b], float) + t

    def rel(T):
        (Rl, _), (Rb, _) = g._pose(T, o), g._pose(T, bc)
        return Rb.T @ (cen(T, o) - cen(T, bc)), Rb.T @ Rl

    p0, _ = rel({})

    def dist(T):
        p, R = rel(T)
        ang = math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0)))
        return max(float(np.linalg.norm(p - p0)), ang * LC)

    def rate(T, z):
        Z = np.zeros(3)
        kl, kb = g.col.get(o), g.col.get(bc)
        wl, vl = (z[kl:kl + 3] / LC, z[kl + 3:kl + 6]) if kl is not None else (Z, Z)
        wb, vb = (z[kb:kb + 3] / LC, z[kb + 3:kb + 6]) if kb is not None else (Z, Z)
        return max(float(np.linalg.norm(vl - (vb + np.cross(wb, cen(T, o) - cen(T, bc))))),
                   float(np.linalg.norm(wl - wb)) * LC)

    def slid(T):
        worst = 0.0
        for sc in scs:
            r_ = sc.rel
            (Ra, ta), (Rb, tb) = g._pose(T, r_.a), g._pose(T, r_.b)
            worst = max(worst, abs(float(((Ra @ r_.p + ta) - (Rb @ r_.p + tb)) @ (Rb @ r_.u))))
        return worst

    keep = list(g.locks)
    g.locks = keep + [("slide", sc.rel) for sc in scs] + \
        [("slide", r_) for r_ in g.held if not any(r_ is sc.rel for sc in scs)] + [("slide", r_) for r_ in shafts]
    g._null0 = None
    try:
        T, z, got = {}, np.asarray(v, float), 0.0
        for _ in range(steps):
            k = rate(T, z)
            if k < 1e-9:
                break
            T2, err = g.project(g.advance(T, z / k, 1.0), None)
            d2 = dist(T2)
            if err > 0.05 or d2 < got + 0.5 or slid(T2) > 0.05:
                break
            T, got = T2, d2
            J, _, G, _ = g.build(T)
            N = g._null(np.vstack([J, G]))
            if N.shape[1] == 0:
                break
            z = N @ (N.T @ z)
        return got
    finally:
        g.locks = keep
        g._null0 = None


_SHAFT_WORDS = ("technic axle", "technic pin", "technic bush", "technic gear", "technic worm", "technic knob",
                "wedge belt wheel", "pulley", "universal joint", "technic connector", "axle joiner",
                "technic differential", "electric", "technic turntable")


def _shaft_part(title_: str) -> bool:
    t = title_.lower()
    return any(w in t for w in _SHAFT_WORDS) and "beam" not in t and "liftarm" not in t


def _size(s, mech, inst) -> float:
    try:
        lo, hi = mech.scope.flat(inst.part).bbox()
        return float(np.linalg.norm(hi - lo))
    except Exception:
        return 0.0


_HAND_WORDS = ("knob", "wedge belt wheel", "pulley", "crank", "steering wheel", "handle", "electric", "motor")


def actuator_stroke(s, actuator: str, model=None, ground=None, budget: float = 60.0) -> dict:
    """One linear actuator through its whole stroke, in one call: its input is turned each way until the
    piston is at an end of the stroke or something stops it, with contact on. What ends each way and at how
    many turns, how far each thing it moves has turned by then, what turns its input and how many turns of
    that the way takes, and whether it holds what it pushes (loads_not_held)."""
    import time as _time
    mech, insts, owners, rep, mname = motion.build(s, model, ground)
    k = motion._index(owners, actuator)
    if k is None:
        raise KeyError(f"no part {actuator!r}")
    mine = lambda sc_: owners[k] in (owners[sc_.pa], owners[sc_.pb], owners[sc_.pc])
    sc = next((x for x in mech.screws if mine(x)), None)
    if sc is None:
        st = next((x for x in mech.screws_stuck if mine(x)), None)
        if st is not None:
            return dict(actuator=actuator, cannot_turn="its input is fixed to its own body or piston: nothing can "
                                                       "turn the screw (mechanism() lists it under `actuators`)")
        return dict(error=f"{actuator} is no linear actuator of the model: mechanism() lists them under `actuators` "
                          f"(a one-part actuator by its id; one in pieces by its input, body or piston)")
    one = owners[sc.pa] == owners[sc.pb] == owners[sc.pc]
    lead = abs(float(sc.lead))
    now, stroke = (float(sc.out[0]), float(sc.out[1])) if sc.out is not None else (None, None)
    out = dict(actuator=({"id": owners[sc.pa]} if one else dict(input=owners[sc.pa], body=owners[sc.pc], piston=owners[sc.pb])),
               ldu_per_turn=round(lead, 2))
    if now is not None:
        out.update(stroke_ldu=round(stroke, 1), piston_out_now_ldu=round(now, 1))

    def title(k_):
        f = s.lib.file(insts[k_].part)
        return " ".join(((f.title if f else "") or "").lstrip("=~_ ").split())

    # what stands at either end of it
    bc, bp, bi = mech.body_of(sc.pc), mech.body_of(sc.pb), mech.body_of(sc.pa)
    g = next((g_ for g_ in mech.groups() if sc in g_.screws), None)
    pushes, hinged = [], []
    if g is not None:
        for r in g.rels:
            for b_, lst in ((bp, pushes), (bc, hinged)):
                if b_ in (r.a, r.b):
                    o = r.b if r.a == b_ else r.a
                    if o in (bc, bp, bi):
                        continue
                    k2 = r.pa if mech.body_of(r.pa) == o else r.pb
                    if owners[k2] not in lst:
                        lst.append(owners[k2])
    out["piston_end_on"] = pushes[:6] or "nothing: the piston's end is joined to no part, so it moves nothing but itself"
    out["body_hinged_on"] = hinged[:6] or "nothing but its own input"

    owner_bodies = {}
    for k_, o_ in enumerate(owners):
        owner_bodies.setdefault(o_, set()).add(mech.body_of(k_))

    def body_of_row(r):
        c = None
        for p in r.get("parts", []):
            bs = owner_bodies.get(p, set())
            c = set(bs) if c is None else (c & bs)
        return next(iter(c)) if c and len(c) == 1 else None

    def shaft_like(b_):
        return b_ is not None and all(_shaft_part(title(k_)) for k_ in mech.body_parts.get(b_, []))

    turns_all = ((stroke / lead) if stroke else 30.0) + 1.0
    ways, rows_by = {}, {}
    t_each = max(float(budget) / 2.0, 5.0)
    for sg in (1.0, -1.0):
        t0 = _time.time()
        try:
            d = motion.drive(s, owners[sc.pa], by=sg * turns_all * 360.0, ground=ground, model=model, budget=t_each)
        except Exception as e:
            ways[sg] = dict(error=str(e)[:200])
            continue
        ta = d.get("through_actuator") or {}
        if ta and ta.get("piston") != owners[sc.pb]:
            ta = next((x for x in ta.get("also", []) if x.get("piston") == owners[sc.pb]), {})
        went = float(ta.get("piston_went_ldu", 0.0) or 0.0)
        w = dict(turns_of_its_input=round(abs(float(d.get("done", 0.0) or 0.0)) / 360.0, 2),
                 piston_went_ldu=round(went, 1), seconds=round(_time.time() - t0, 1))
        if ta.get("piston_out_ldu"):
            w["piston_out_ldu"] = ta["piston_out_ldu"][1]
        st = d.get("stopped") or {}
        if d.get("locked"):
            w["ends"] = d["locked"]
        elif st.get("time_ran_out"):
            w["not_found"] = f"the {t_each:g} seconds for this way ran out before an end was reached: a larger budget"
        elif st:
            why = st.get("why", "")
            if owners[sc.pb] in why and "end of its travel" in why:
                why = "the end of its own stroke"
            if not why and st.get("by"):
                # (parts meet: the first pair said, the rest listed)
                pairs = [p_ for p_ in st["by"] if isinstance(p_, dict) and p_.get("a") and p_.get("b")]
                if pairs:
                    why = (f"{pairs[0]['a']} meets {pairs[0]['b']}"
                           + (f" (and {len(pairs) - 1} more pair{'s' if len(pairs) > 2 else ''} of parts)" if len(pairs) > 1 else ""))
                    w["meets"] = pairs[:6]
            w["ends"] = why or "stopped, for a reason drive() gives"
            for key in ("between", "parts", "collision", "at_parts"):
                if key in st:
                    w[key] = st[key]
        else:
            w["ends"] = "not stopped in the turns asked for"
        ways[sg] = w
        rows_by[sg] = (d, {body_of_row(r): r for r in d.get("moves", [])}, float(d.get("done", 0.0) or 0.0))
    # which way is out
    order = sorted(ways, key=lambda sg_: -(ways[sg_].get("piston_went_ldu", 0.0)))
    if len(order) == 2:
        out_sg, in_sg = order[0], order[1]
        out["out"], out["in"] = ways[out_sg], ways[in_sg]
        out["input_turns"] = dict(out_is=f"drive('{owners[sc.pa]}', by={'+' if out_sg > 0 else '-'}...)",
                                  whole_stroke=round(stroke / lead, 1) if stroke else None)
    else:
        out_sg = in_sg = None
        out["ways"] = list(ways.values())
    if now is not None and out_sg is not None:
        lo = now + min(ways[in_sg].get("piston_went_ldu", 0.0), 0.0)
        hi = now + max(ways[out_sg].get("piston_went_ldu", 0.0), 0.0)
        out["reach"] = dict(piston_out_ldu=[round(lo, 1), round(hi, 1)], of_stroke_ldu=round(stroke, 1))
        # (a way that the seconds ended, or that could not be driven at all, has no end found: what was gone
        # is the least of it - "only 35 of the 100 LDU can be gone as the model stands" was said of a lift
        # whose way in was still going when its 750 seconds ran out)
        open_ = [(name_, ways[sg_]) for name_, sg_ in (("out", out_sg), ("in", in_sg)) if "ends" not in ways[sg_]]
        if open_ and hi - lo < 0.9 * stroke:
            why_ = ("the seconds ran out first: a larger budget" if all("not_found" in w_ for _, w_ in open_)
                    else "see what that way says")
            which_ = f"the way {open_[0][0]} has no end found" if len(open_) == 1 else "neither way has an end found"
            out["reach"].update(
                at_least=True,
                says=f"at least {hi - lo:.0f} of the {stroke:.0f} LDU of stroke: {which_} ({why_}), so how much "
                     f"further the piston goes there is not known")
        elif hi - lo < 0.9 * stroke:
            out["reach"]["says"] = (f"only {hi - lo:.0f} of the {stroke:.0f} LDU of stroke can be gone as the "
                                    f"model stands: see what ends each way")
    # what it moves, and what turns it
    moved, turned = [], []
    if out_sg is not None:
        bodies = []
        for sg in (out_sg, in_sg):
            for b_ in rows_by.get(sg, (None, {}, 0.0))[1]:
                if b_ not in bodies:
                    bodies.append(b_)
        for b_ in bodies:
            ro = rows_by.get(out_sg, (None, {}, 0.0))[1].get(b_)
            ri = rows_by.get(in_sg, (None, {}, 0.0))[1].get(b_)
            r = ro or ri
            a_out = float((ro or {}).get("turned", 0.0) or 0.0)
            a_in = float((ri or {}).get("turned", 0.0) or 0.0)
            if b_ is None or b_ in (bi,):
                continue
            # a shaft with what is on it - or whatever goes round and round (a crank of two thin beams)
            if (shaft_like(b_) or max(abs(a_out), abs(a_in)) > 300.0) and b_ not in (bc, bp):
                ang = a_out if ro and abs(a_out) > 1e-6 else a_in
                dn = rows_by[out_sg][2] if ro and abs(a_out) > 1e-6 else rows_by[in_sg][2]
                ratio = ang / dn if abs(dn) > 1e-6 else 0.0
                hand = next((owners[k_] for k_ in mech.body_parts.get(b_, [])
                             if any(w_ in title(k_).lower() for w_ in _HAND_WORDS)), None) or \
                    next((owners[k_] for k_ in mech.body_parts.get(b_, []) if not _shaft_part(title(k_))), None)
                # (a fiftieth of a turn for each of the screw's is no shaft of its train: the input of the
                # next actuator, carried by what this one moves and rolling a little as it goes)
                if abs(ratio) > 0.02:
                    turned.append(dict(part=hand or r["parts"][0], what=r.get("what", "")[:60],
                                       turns_per_turn_of_the_screw=round(ratio, 3),
                                       **({"by_hand_or_motor": True} if hand else {}),
                                       **({"turns_for_the_whole_stroke": round(abs(ratio) * stroke / lead, 1)} if stroke else {})))
                continue
            if abs(a_out) < 0.05 and abs(a_in) < 0.05 and not (r.get("centre_moved") or 0) > 0.5:
                continue
            row = dict(parts=r["parts"][:4], n=r.get("n"), what=r.get("what", "")[:60],
                       turned_deg=dict(piston_in=round(a_in, 1), piston_out=round(a_out, 1)),
                       sweep_deg=round(abs(a_out - a_in), 1))
            if r.get("about") is not None:
                row["about"] = r["about"]
            if b_ in (bc, bp):
                row["this_is"] = "the actuator itself, swinging on its hinge as it works"
            moved.append(row)
        moved.sort(key=lambda x: (bool(x.get("this_is")), -x["sweep_deg"]))
        turned.sort(key=lambda x: (not x.get("by_hand_or_motor"), -abs(x["turns_per_turn_of_the_screw"])))
    out["moves"] = moved[:10]
    if turned:
        out["turned_through"] = turned[:8]
    # does it hold what it pushes
    if not pushes:
        out["holds"] = dict(held=None, says="the piston's end is joined to no part")
    else:
        row = next((r for r in loads_not_held(s, model, ground)
                    if r.get("actuator") == owners[sc.pa] or r.get("piston") == owners[sc.pb]), None)
        if row is None:
            out["holds"] = dict(held=True, says="with the screw still, what the piston's end is on cannot move against "
                                                "the actuator: it stays where the input leaves it")
        else:
            out["holds"] = dict(held=False, **{k_: v_ for k_, v_ in row.items()
                                               if k_ not in ("actuator", "input", "piston", "body")})
    out["read"] = ("turned_deg: how far each thing has turned from where it stands now when the piston is as far in, "
                   "and as far out, as it can go; `ends` says what stopped each way - the end of the actuator's own "
                   "stroke, or what is in the way. turned_through: the shafts that turn with the screw, those a "
                   "hand or a motor turns first")
    return out
