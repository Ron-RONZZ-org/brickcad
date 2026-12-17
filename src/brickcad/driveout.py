"""Can a vehicle in a scene drive out? A fire engine out of its bay, a car off the forecourt, a tram along its
platform: the vehicle (a placed submodel, or the loose piece a part belongs to) is pushed along the ground half a
stud at a time, and at each pose this asks what it runs into, whether each of its wheels still has something
under it, and whether it is yet clear of everything that stands over or beside it. Moving it by hand a stud at a
time and reading each verdict (what a designer did) finds the collisions but says nothing of the wheels: a fire
engine drove out "19 studs with no collision" with its front wheels 5 studs past the baseplate.

The vehicle goes as one rigid piece along a straight line, level: nothing turns, nothing steers, it climbs no
kerb (a step up under a wheel is reported as what it runs into, with how high it is)."""
from __future__ import annotations

import collections
import copy

import numpy as np

STEP = 10.0            # LDU between the poses tried: half a stud
DELTA = 0.45           # each mesh shrunk by this, as the checks do: parts that only touch do not collide
STANDS = 2.0           # LDU: a part whose top is higher than this over the wheels' bottom stands in the way of "out"
NEAR = 3.0             # LDU: wheels whose bottom is this close to the lowest one's are the ones it stands on
LOWER = (1.5, 2.5, 4.0, 6.0, 9.0, 13.0, 17.0)    # how far a wheel is let down to find what is under it
SUNK = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)   # how far it is lifted to find how deep it sits in the ground
MOST_HITS = 5
MOST_STUDS = 120
FASTENS = ("stud", "pin", "axle", "bar", "clip", "hinge", "ball", "fixed")


def _dir(toward):
    """A direction along the ground from "+x", "-z", "x", [x, y, z] ...: (unit vector, its name)."""
    if isinstance(toward, str):
        t = toward.strip().lower().replace(" ", "")
        names = {"+x": (1, 0, 0), "x": (1, 0, 0), "-x": (-1, 0, 0), "+z": (0, 0, 1), "z": (0, 0, 1),
                 "-z": (0, 0, -1)}
        if t not in names:
            raise KeyError(f"toward={toward!r}: give '+x', '-x', '+z', '-z' or [x, 0, z] (along the ground)")
        u = np.array(names[t], float)
    else:
        u = np.asarray(toward, float).reshape(-1)
        if u.shape != (3,):
            raise KeyError(f"toward={toward!r}: give '+x', '-x', '+z', '-z' or [x, 0, z] (along the ground)")
        u[1] = 0.0
        if float(np.linalg.norm(u)) < 1e-9:
            raise KeyError("toward: a direction along the ground (straight up or down drives nowhere)")
        u = u / np.linalg.norm(u)
    k = 0 if abs(u[0]) >= abs(u[2]) else 2
    name = (("+" if u[k] > 0 else "-") + "xz"[k // 2]) if abs(u[k]) > 0.9999 else \
        [round(float(u[0]), 3), 0, round(float(u[2]), 3)]
    return u, name


def _proj(lo, hi, u):
    """(least, most) of a box's corners along u (boxes as rows)."""
    a, b = lo * u, hi * u
    return np.minimum(a, b).sum(-1), np.maximum(a, b).sum(-1)


TURN_STEP = 15.0       # degrees between the poses tried as it turns at a corner of its path
MOST_LEGS = 8


def _tr(v):
    T = np.eye(4)
    T[:3, 3] = np.asarray(v, float)
    return T


def _ry(th):
    """A turn of th (radians) about the upright axis."""
    c, s_ = np.cos(th), np.sin(th)
    T = np.eye(4)
    T[0, 0], T[0, 2], T[2, 0], T[2, 2] = c, s_, -s_, c
    return T


def _about(c, th):
    return _tr(c) @ _ry(th) @ _tr(-np.asarray(c, float))


def _turn(axis, u):
    """The least turn (radians) that lays a vehicle's length - which it drives along either way - along u."""
    al = np.arctan2(axis[2], axis[0])
    be = np.arctan2(u[2], u[0])
    best = None
    for th in (al - be, al - be - np.pi):
        th = (th + np.pi) % (2 * np.pi) - np.pi
        if best is None or abs(th) < abs(best) - 1e-9:
            best = th
    return 0.0 if abs(best) < 1e-9 else float(best)


def _turn_nose(h, u):
    """The turn (radians) that brings a vehicle driving along h round to drive along u, the end that led still
    leading - at a corner it turns as a vehicle does. (_turn's least turn, which lays its length along u either
    way, left a bus's nose pointing back on its path's second leg: it drove that leg backwards - a bus depot's
    designer saw it in a render, round 35.)"""
    th = np.arctan2(h[2], h[0]) - np.arctan2(u[2], u[0])
    th = (th + np.pi) % (2 * np.pi) - np.pi
    return 0.0 if abs(th) < 1e-9 else float(th)


def _legs(path):
    """[(unit direction, its name, LDU)] of path=[["-z", 19], ["+x", 30]] or [{"toward": "-z", "studs": 19}, ...]."""
    if isinstance(path, dict) or not isinstance(path, (list, tuple)) or not path:
        raise KeyError('path: legs, each [toward, studs] - [["-z", 19], ["+x", 30]] - or {"toward": "-z", "studs": 19}')
    out = []
    for i, leg in enumerate(path):
        if isinstance(leg, dict):
            t_, n_ = leg.get("toward"), leg.get("studs")
        elif isinstance(leg, (list, tuple)) and len(leg) == 2:
            t_, n_ = leg
        else:
            raise KeyError(f"path leg {i + 1} ({leg!r}): give [toward, studs] - [\"-z\", 19] - or "
                           f"{{\"toward\": \"-z\", \"studs\": 19}}")
        try:
            n_ = float(n_)
        except (TypeError, ValueError):
            raise KeyError(f"path leg {i + 1}: studs={n_!r} - a number of studs")
        if not n_ > 0:
            raise KeyError(f"path leg {i + 1}: studs={n_:g} - more than 0")
        u_, name = _dir(t_)
        out.append((u_, name, n_ * 20.0))
    if len(out) > MOST_LEGS:
        raise KeyError(f"path: {len(out)} legs - at most {MOST_LEGS}")
    return out


def _way_there(s, mname, insts, owners, rest, hit_at, vlo, vhi, yb):
    """How wide the way is across where the vehicle met something - the free stretches at its height, a stud
    deep - against how wide it is: the gap in a railing it does not fit through, and where one it fits is."""
    from .ways import Space
    T, u, p = hit_at
    sp = Space(s, mname, insts, owners)
    up = np.array([0.0, -1.0, 0.0])
    r = np.cross(u, up)
    r = r / np.linalg.norm(r)
    corners = np.array([[x, y, z] for x in (vlo[0], vhi[0]) for y in (vlo[1], vhi[1]) for z in (vlo[2], vhi[2])])
    W = corners @ T[:3, :3].T + T[:3, 3]
    c = W.mean(0)
    g = np.array([c[0], yb + T[1, 3], c[2]])
    across = (W - g) @ r
    w0, w1 = float(across.min()), float(across.max())
    height = float(g[1] - W[:, 1].min())
    sp_ = float((np.asarray(p, float) - g) @ u)
    F = (g, r, u)
    dd, hh = (sp_ - 5.0, sp_ + 5.0), (1.0, max(2.0, height))
    reach_ = 200.0
    cand = sp.near(F, (w0 - reach_, w1 + reach_), hh, dd, cand=np.asarray(rest, int))
    runs = sp.stretches(F, w0 - reach_, w1 + reach_, hh, dd, cand=cand)
    wide = w1 - w0
    mid = (w0 + w1) / 2.0
    name = lambda v: ("+" if v[0] + v[2] > 0 else "-") + ("x" if abs(v[0]) > abs(v[2]) else "z")
    st_ = lambda ldu: f"{round(ldu / 20.0, 2):g}"     # as the numbers beside say it (a hull's 96.0016 LDU: 4.8)
    edge0, edge1 = w0 - reach_, w1 + reach_
    out = dict(its_width_studs=round(wide / 20.0, 2))

    def off_of(a, b):
        off = (a + b) / 2.0 - mid
        return (dict(toward=name(r if off > 0 else -r), studs=round(abs(off) / 20.0, 1)) if abs(off) > 5.0
                else "in line with its middle")

    def between(l_, r_):
        return [owners[x] for x in (l_, r_) if x is not None]

    # the way in line with it - the gap it was making for - and the nearest wide enough
    inline = [x for x in runs if x[0] < w1 - 1e-6 and x[1] > w0 + 1e-6]
    says_ = []
    if inline:
        a, b, l_, r_ = max(inline, key=lambda x: x[1] - x[0])
        bt = between(l_, r_)
        out["in_line"] = dict(wide_studs=round((b - a) / 20.0, 2), off_its_middle=off_of(a, b),
                              **({"between": bt} if bt else {}))
        says_.append(f"there the way in line with it is {st_(b - a)} studs wide at its height" +
                     (f" (between {' and '.join(bt)})" if bt else "") + f" - it is {st_(wide)} studs wide")
    else:
        out["in_line"] = dict(wide_studs=0.0)
        says_.append(f"there nothing in line with it is free at its height - it is {st_(wide)} studs wide")
    fit = [x for x in runs if x[1] - x[0] >= wide - 1e-6]
    if fit:
        a, b, l_, r_ = min(fit, key=lambda x: abs((x[0] + x[1]) / 2.0 - mid))
        open_ = a <= edge0 + 1e-6 or b >= edge1 - 1e-6
        o_ = off_of(a, b)
        out["nearest_wide_enough"] = dict(wide_studs=round((b - a) / 20.0, 2), off_its_middle=o_,
                                          **({"open_beyond": True} if open_ else {}))
        where = (f"{o_['studs']:g} studs toward {o_['toward']} of its middle" if isinstance(o_, dict) else
                 "in line with it")
        says_.append(f"the nearest way wide enough is {'more than ' if open_ else ''}{st_(b - a)} studs, "
                     f"{where}")
    else:
        says_.append(f"no way wide enough within {reach_ / 20.0:g} studs either side")
    out["wide_enough"] = bool(inline) and max(x[1] - x[0] for x in inline) >= wide - 1e-6
    out["_says"] = "; ".join(says_)
    return out


def drive_out(s, vehicle, toward=None, studs=None, model=None, apply=False, path=None, gone=()) -> dict:
    # gone: parts (by their index in the model's flat list) driven as if they had gone first - the vehicle a
    # queue's next one waits behind (ways.vehicle_ways)
    from .collide import Collider
    from .fits import classify
    from .analysis import joint_holds
    mname = s._model_name(model) if model else s.main
    insts, owners, rep = s._report(mname)
    refs = {r.id: r for r in s.models[mname].refs}
    ids = [vehicle] if isinstance(vehicle, str) else list(vehicle or [])
    ids = [str(x).strip() for x in ids if str(x).strip()]
    if not ids:
        raise KeyError("vehicle: the id of the placed submodel it is (or the name of a submodel placed once), "
                       "or the id of one of its parts when it is built of loose parts")
    scope = s.doc().scope
    titles = {}

    def what(k):
        nm = insts[k].part
        if nm not in titles:
            f = scope.file(nm)
            titles[nm] = " ".join((f.title if f else "").lstrip("~=_ ").split())[:48]
        return titles[nm]

    solid = np.array([i.role in ("part", "chain") for i in insts])
    veh, move_refs, how = set(), [], ""
    for x in ids:
        if x not in refs and "." in x and x.split(".")[0] in refs:
            # a vehicle in a placed submodel - a fire engine parked in a block brought into a scene goes by
            # "p5970.p5932": it drives out of its bay in the scene, the block staying where it is (its id alone was
            # refused - "give 'p5970'", the whole block - and a seaside town's merge measured the way out by hand,
            # round 34)
            if not any(o == x or o.startswith(x + ".") for o in owners):
                raise KeyError(f"no part {x!r} in {mname}")
            if not any(o.startswith(x + ".") for o in owners):
                # a part of a placed submodel: the submodel goes, when all of it is in the piece the part is in (a
                # car built as a submodel); a vehicle of loose parts in a block brought in goes as that piece
                up_ = x.rsplit(".", 1)[0]
                k0 = owners.index(x)
                piece0 = next((set(p) for p in rep.pieces if k0 in p), {k0})
                if {k for k, o in enumerate(owners) if o.startswith(up_ + ".")} <= piece0:
                    raise KeyError(f"{x!r} is a part of the submodel placed as {up_}: give {up_!r} - the submodel "
                                   f"drives out as one")
        elif x not in refs:
            sub = s._model_name(x)
            hit = [r.id for r in refs.values() if isinstance(r.name, str) and s._model_name(r.name) == sub]
            if len(hit) != 1:
                raise KeyError(f"{x!r}: give the id of a placed submodel or part (or the name of a submodel "
                               f"placed once){' - it is placed ' + str(len(hit)) + ' times' if hit else ''}")
            x = hit[0]
        ks = [k for k, o in enumerate(owners) if o == x or o.startswith(x + ".")]
        is_sub = any(o.startswith(x + ".") for o in owners)
        if len(ids) == 1 and not is_sub and ks:
            # one loose part: the vehicle is the piece it is in (what joints hold to it)
            piece = next((p for p in rep.pieces if ks[0] in p), ks)
            if len(piece) > 0.5 * int(solid.sum()) and len(piece) > 30:
                held = {}
                for j in rep.joints:
                    if j.kind != "align" and joint_holds(j) and ((j.a in ks) != (j.b in ks)):
                        o_ = owners[j.b] if j.a in ks else owners[j.a]
                        held[o_] = held.get(o_, 0) + 1
                raise KeyError(f"{x!r} is joined to most of the model ({len(piece)} of {int(solid.sum())} parts in "
                               f"one piece{': to ' + ', '.join(sorted(held)[:6]) if held else ''}): a vehicle "
                               f"that drives out stands loose on its wheels. Give all of its parts (vehicle=[ids]) "
                               f"or build it as a submodel")
            ks = list(piece)
            how = f"the piece {x} is in ({len(ks)} parts)"
        veh.update(ks)
        for k in ks:
            r_ = owners[k].split(".")[0]
            if r_ not in move_refs:
                move_refs.append(r_)
    # what rides on it: parts held to it and to nothing else (a driver placed in the scene on its seat)
    riders = []
    near = set().union(*[set(p) for p in rep.pieces if veh & set(p)]) - veh if rep.pieces else set()
    n_rest = int(solid.sum()) - len(veh)
    if near and len(near) <= 30 and len(near) < 0.25 * max(n_rest, 1):
        riders = sorted(near)
        veh |= near
        for k in riders:
            r_ = owners[k].split(".")[0]
            if r_ not in move_refs:
                move_refs.append(r_)
    # what moves when it is applied: the largest wholes all in the vehicle - a placed submodel by its id, one
    # parked in a block brought in by its dotted id (the block stays)
    heads_ = lambda o: [".".join(o.split(".")[:j]) for j in range(1, o.count(".") + 2)]
    all_n = collections.Counter(h for o in owners for h in heads_(o))
    veh_n = collections.Counter(h for k in veh for h in heads_(owners[k]))
    move_refs = []
    for k in sorted(veh):
        h = next(h for h in heads_(owners[k]) if veh_n[h] == all_n[h])
        if h not in move_refs:
            move_refs.append(h)
    V = np.array(sorted(k for k in veh if solid[k]), int)
    away = {int(k) for k in gone}
    R = np.array([k for k in range(len(insts)) if solid[k] and k not in veh and k not in away], int)
    if not len(V):
        raise KeyError(f"{ids}: no solid parts to drive")
    col = Collider(lambda ins: scope.flat(ins.part), s.an.cache)
    keys = [s.an._key(scope, i.part) for i in insts]
    lo, hi = col.aabbs(insts, keys, delta=DELTA)              # shrunk: what can collide at all
    tlo, thi = col.aabbs(insts, keys, delta=0.0)              # as they are
    okv = np.isfinite(tlo[V]).all(1)
    V = V[okv]
    R = R[np.isfinite(tlo[R]).all(1)] if len(R) else R
    # (the rest's boxes the tests go through: all of them at first, then those the drive can reach - a truck in a
    # town of 20,000 parts had each of its 300 parts' boxes held against all 20,000 at every half stud)
    cur = dict(R=R, lo=lo[R], hi=hi[R])
    up = np.array([0.0, -1.0, 0.0])

    def collide(ks, o, skip=frozenset(), first=False, only=None, past=frozenset()):
        """(vehicle part, part of the rest, a contact point) for the parts ks moved by o. past: parts of the
        rest not to test again (what it has already been found to run into)."""
        ks = np.asarray(ks, int)
        Rc, Rlo, Rhi = cur["R"], cur["lo"], cur["hi"]
        if not len(ks) or not len(Rc):
            return []
        a0, a1 = lo[ks] + o, hi[ks] + o
        M = (Rlo[None, :, :] <= a1[:, None, :]).all(2) & (Rhi[None, :, :] >= a0[:, None, :]).all(2)
        out = []
        for i, j in zip(*np.nonzero(M)):
            k, q = int(ks[i]), int(Rc[j])
            if (k, q) in skip or q in past or (only is not None and q not in only):
                continue
            mv = copy.copy(insts[k])
            mv.m = insts[k].m.copy()
            mv.m[:3, 3] = mv.m[:3, 3] + o
            pts = col.test(mv, insts[q], keys[k], keys[q], delta=DELTA)
            if pts is not None:
                out.append((k, q, np.asarray(pts[0], float)))
                if first:
                    return out
        return out

    # ---- the wheels it stands on
    kinds = {int(k): classify(what(k)) for k in V}
    wheels = [int(k) for k in V if kinds[int(k)] in ("tyre", "rim")]
    if wheels:
        yw = max(float(thi[k, 1]) for k in wheels)
        feet = [k for k in wheels if thi[k, 1] >= yw - NEAR]
        if any(kinds[k] == "tyre" for k in feet):
            feet = [k for k in feet if kinds[k] == "tyre"]
    else:
        yl = float(thi[V, 1].max())
        feet = [int(k) for k in V if thi[k, 1] >= yl - 1.0]
    feet = feet[:12]
    yb = max(float(thi[k, 1]) for k in feet)                  # the wheels' bottom (LDraw y points down)

    # ---- where it is to go
    vlo, vhi = tlo[V].min(0), thi[V].max(0)
    legs = _legs(path) if path else None
    if legs and (toward is not None and not (isinstance(toward, str) and not toward.strip()) or studs):
        raise KeyError("path= gives the way leg by leg: leave toward= and studs= out")
    if legs:
        u, tname = legs[0][0], legs[0][1]
        chose = ""
    elif toward is None or (isinstance(toward, str) and not toward.strip()):
        # along its length, toward the nearer edge of the model
        la = 0 if (vhi[0] - vlo[0]) >= (vhi[2] - vlo[2]) else 2
        mlo = tlo[R].min(0) if len(R) else vlo
        mhi = thi[R].max(0) if len(R) else vhi
        c = (vlo[la] + vhi[la]) / 2
        u = np.zeros(3)
        u[la] = 1.0 if (mhi[la] - c) <= (c - mlo[la]) else -1.0
        u, tname = _dir(u)
        chose = "along its length, toward the nearer edge of the model"
    else:
        u, tname = _dir(toward)
        chose = ""
    right = np.cross(u, up)

    # ---- how it stands now: joined to the rest? sunk into the ground? touching something?
    fastened = {}
    for j in rep.joints:
        if j.kind in FASTENS and joint_holds(j) and ((j.a in veh) != (j.b in veh)):
            o_ = owners[j.b] if j.a in veh else owners[j.a]
            fastened.setdefault(o_, {}).setdefault(j.kind, 0)
            fastened[o_][j.kind] += 1
    start = collide(V, np.zeros(3))
    under = {(k, q) for k, q, p in start if p[1] >= yb - 3.0 and tlo[q, 1] >= yb - 9.0}
    lift = 0.0
    if under:
        ks_ = sorted({k for k, _ in under})
        qs_ = {q for _, q in under}
        for h in SUNK:
            if not collide(ks_, np.array([0.0, -h, 0.0]), only=qs_, first=True):
                lift = h
                break
        else:
            lift = None
    skip = set()
    overlaps0 = []
    for k, q, p in start:
        if lift and (k, q) in under:
            continue
        skip.add((k, q))
        overlaps0.append(dict(part=owners[k], what=what(k), into=owners[q], into_what=what(q),
                              at=[round(float(v), 1) for v in p]))
    base = np.array([0.0, -(lift or 0.0), 0.0])

    # what each wheel stands on, and how far below it that is
    gap0, on0 = {}, {}
    for k in feet:
        for g in LOWER:
            got = collide([k], base + np.array([0.0, g, 0.0]), skip=skip, first=True)
            if got:
                gap0[k], on0[k] = g, got[0][1]
                break

    # ---- the path
    if legs:
        D = float(sum(L_ for _, _, L_ in legs))
    elif studs:
        D = float(studs) * 20.0
    else:
        # until all of it is past the far edge of the model
        far = float(_proj(tlo[R], thi[R], u)[1].max()) if len(R) else 0.0
        rear = float(_proj(tlo[V], thi[V], u)[0].min())
        D = STEP * np.ceil(max(20.0, far - rear + 20.0) / STEP - 1e-9)
    D = float(min(D, MOST_STUDS * 20.0))
    n = int(np.ceil(D / STEP - 1e-9))
    dists = [min(STEP * (i + 1), D) for i in range(n)]
    # the rest the drive can reach: what lies in the box it sweeps (its wheels felt for as far as 20 LDU down)
    if len(R):
        a0, a1 = lo[V].min(0), hi[V].max(0)
        if legs:
            # (turned about its middle, no part's box reaches further from it than its own box's corners)
            cen0 = (vlo + vhi) / 2.0
            rho = float(np.linalg.norm(((vhi - vlo) / 2.0)[[0, 2]])) + 1.0
            pts = [cen0 + base]
            for u_, _, L_ in legs:
                pts.append(pts[-1] + u_ * L_)
            P = np.array(pts)
            s0 = np.array([P[:, 0].min() - rho, a0[1] + base[1] - 1.0, P[:, 2].min() - rho])
            s1 = np.array([P[:, 0].max() + rho, a1[1] + base[1] + 21.0, P[:, 2].max() + rho])
        else:
            s0 = a0 + base + np.minimum(0.0, u * D) - 1.0
            s1 = a1 + base + np.maximum(0.0, u * D) + np.array([1.0, 21.0, 1.0])
        keep = (lo[R] <= s1).all(1) & (hi[R] >= s0).all(1)
        cur.update(R=R[keep], lo=lo[R][keep], hi=hi[R][keep])

    stand = np.array([q for q in R if tlo[q, 1] < yb - STANDS], int)

    def out_at(o):
        if not len(stand):
            return True
        a0, a1 = vlo + o + 0.5, vhi + o - 0.5
        m = (tlo[stand, 0] <= a1[0]) & (thi[stand, 0] >= a0[0]) & (tlo[stand, 2] <= a1[2]) & (thi[stand, 2] >= a0[2])
        return not bool(m.any())

    def boxes_T(ks, T, L0=None, H0=None):
        """The boxes of parts ks carried by T (their corners carried)."""
        L0 = lo[ks] if L0 is None else L0
        H0 = hi[ks] if H0 is None else H0
        C = np.stack([np.stack([(H0 if b & 1 else L0)[:, 0], (H0 if b & 2 else L0)[:, 1],
                                (H0 if b & 4 else L0)[:, 2]], -1) for b in range(8)], 1)
        W = C @ T[:3, :3].T + T[:3, 3]
        return W.min(1), W.max(1)

    def collide_T(ks, T, skip=frozenset(), first=False):
        """collide() for the parts ks carried by a rigid motion T (a 4 x 4: turned and moved)."""
        ks = np.asarray(ks, int)
        Rc, Rlo, Rhi = cur["R"], cur["lo"], cur["hi"]
        if not len(ks) or not len(Rc):
            return []
        a0, a1 = boxes_T(ks, T)
        M = (Rlo[None, :, :] <= a1[:, None, :]).all(2) & (Rhi[None, :, :] >= a0[:, None, :]).all(2)
        out = []
        for i, j in zip(*np.nonzero(M)):
            k, q = int(ks[i]), int(Rc[j])
            if (k, q) in skip:
                continue
            mv = copy.copy(insts[k])
            mv.m = T @ insts[k].m
            pts = col.test(mv, insts[q], keys[k], keys[q], delta=DELTA)
            if pts is not None:
                out.append((k, q, np.asarray(pts[0], float)))
                if first:
                    return out
        return out

    def out_T(T):
        if not len(stand):
            return True
        a0, a1 = boxes_T(None, T, vlo[None, :], vhi[None, :])
        a0, a1 = a0[0] + 0.5, a1[0] - 0.5
        m = (tlo[stand, 0] <= a1[0]) & (thi[stand, 0] >= a0[0]) & (tlo[stand, 2] <= a1[2]) & (thi[stand, 2] >= a0[2])
        return not bool(m.any())

    hits = []
    clear_for = None
    out_after = 0.0 if out_at(base) else None
    left, last_on, miss, drops = {}, dict(on0), {}, {}
    hit_at = None                      # (the pose it met something in, the way it was going, where they met)
    legs_out, turns, T_end = [], [], None
    for d in (dists if not legs else ()):
        o = base + u * d
        got = collide(V, o, skip=skip)
        if got:
            # what it runs into first, all that is there at that pose; past it nothing is followed (driven on
            # through a wall, everything inside the building would be "run into", and its wheels would stand
            # on the furniture)
            clear_for = max(0.0, d - STEP)
            hit_at = (_tr(o), u, got[0][2])
            seen = set()
            for k, q, p in got:
                if owners[q] in seen:
                    continue
                seen.add(owners[q])
                row = dict(after_studs=round(d / 20.0, 1), runs_into=owners[q], what=what(q),
                           with_its=owners[k], its_what=what(k), at=[round(float(v), 1) for v in p])
                top = float(tlo[q, 1])
                if k in feet and yb - top <= 9.0:
                    row["a_step_up_ldu"] = round(yb - top, 1)
                hits.append(row)
                if len(hits) >= MOST_HITS:
                    break
            break
        if out_after is None and out_at(o):
            out_after = d
        for k in feet:
            if k not in gap0 or k in left:
                continue
            got = collide([k], o + np.array([0.0, gap0[k] + 1.0, 0.0]), skip=skip, first=True)
            if not got:
                # nothing just under it: something lower down (off the paving onto the baseplate)?
                for g in LOWER:
                    if g > gap0[k] + 1.0:
                        got = collide([k], o + np.array([0.0, g, 0.0]), skip=skip, first=True)
                        if got:
                            drop = float(tlo[got[0][1], 1] - tlo[last_on[k], 1])
                            if drop > 1.0:
                                drops.setdefault(k, (d, drop))
                            gap0[k] = g
                            break
            if got:
                last_on[k] = got[0][1]
                miss.pop(k, None)
            else:
                miss.setdefault(k, d)
                if d - miss[k] >= 20.0 - 1e-6 or d >= D - 1e-6:
                    left[k] = miss[k]
    if legs:
        # ---- along a path: leg by leg, turned in place at each corner to drive along the next
        def feel(Tp, dist):
            for k in feet:
                if k not in gap0 or k in left:
                    continue
                got = collide_T([k], _tr([0.0, gap0[k] + 1.0, 0.0]) @ Tp, skip=skip, first=True)
                if not got:
                    for g in LOWER:
                        if g > gap0[k] + 1.0:
                            got = collide_T([k], _tr([0.0, g, 0.0]) @ Tp, skip=skip, first=True)
                            if got:
                                drop = float(tlo[got[0][1], 1] - tlo[last_on[k], 1])
                                if drop > 1.0:
                                    drops.setdefault(k, (dist, drop))
                                gap0[k] = g
                                break
                if got:
                    last_on[k] = got[0][1]
                    miss.pop(k, None)
                else:
                    miss.setdefault(k, dist)
                    if dist - miss[k] >= 20.0 - 1e-6 or dist >= D - 1e-6:
                        left[k] = miss[k]

        def record(got, dist, extra):
            seen = set()
            for k, q, p in got:
                if owners[q] in seen:
                    continue
                seen.add(owners[q])
                row = dict(after_studs=round(dist / 20.0, 1), runs_into=owners[q], what=what(q),
                           with_its=owners[k], its_what=what(k), at=[round(float(v), 1) for v in p], **extra)
                top = float(tlo[q, 1])
                if k in feet and yb - top <= 9.0 and "turning_degrees" not in extra:
                    row["a_step_up_ldu"] = round(yb - top, 1)
                hits.append(row)
                if len(hits) >= MOST_HITS:
                    break

        T = _tr(base)
        axis = np.zeros(3)
        axis[0 if (vhi[0] - vlo[0]) >= (vhi[2] - vlo[2]) else 2] = 1.0
        done, stop = 0.0, False
        T_end = T
        heading = None                                   # (the way it drives: its first leg's, then each next one)
        for i, (ui, ni, Li) in enumerate(legs):
            if done >= D - 1e-6:
                break
            Li = min(Li, D - done)
            th = _turn(axis, ui) if heading is None else _turn_nose(heading, ui)
            heading = ui
            if abs(th) > 1e-6:
                c = T[:3, :3] @ ((vlo + vhi) / 2.0) + T[:3, 3]
                nst = int(np.ceil(abs(th) / np.radians(TURN_STEP) - 1e-9))
                for j in range(1, nst + 1):
                    got = collide_T(V, _about(c, th * j / nst) @ T, skip=skip)
                    if got:
                        record(got, done, dict(on_leg=i + 1, turning_degrees=round(float(np.degrees(th * j / nst)))))
                        stop = True
                        break
                turns.append(dict(before_leg=i + 1, degrees=round(float(np.degrees(th))), clear=not stop))
                if stop:
                    clear_for = done
                    legs_out.append(dict(toward=ni, studs=round(Li / 20.0, 1), drove=0.0))
                    break
                T = _about(c, th) @ T
                axis = _ry(th)[:3, :3] @ axis
                T_end = T
            drove = Li
            for j in range(int(np.ceil(Li / STEP - 1e-9))):
                dl = min(STEP * (j + 1), Li)
                Td = _tr(ui * dl) @ T
                got = collide_T(V, Td, skip=skip)
                if got:
                    record(got, done + dl, dict(on_leg=i + 1))
                    drove = max(0.0, dl - STEP)
                    clear_for = done + drove
                    hit_at = (Td, ui, got[0][2])
                    stop = True
                    break
                if out_after is None and out_T(Td):
                    out_after = done + dl
                feel(Td, done + dl)
            legs_out.append(dict(toward=ni, studs=round(Li / 20.0, 1), drove=round(drove / 20.0, 1)))
            T_end = _tr(ui * drove) @ T
            if stop:
                break
            T = _tr(ui * Li) @ T
            done += Li
        if clear_for is None:
            clear_for = done
    if not hits:
        for k, d0 in miss.items():
            left.setdefault(k, d0)
    if clear_for is None:
        clear_for = D

    # ---- how wide the way is where it met something, against how wide it is
    way_there = None
    if hits and hit_at is not None and "a_step_up_ldu" not in hits[0]:
        way_there = _way_there(s, mname, insts, owners, R, hit_at, vlo, vhi, yb)

    # ---- the wheels, by where they are on it
    cen = (vlo + vhi) / 2.0
    pos = {k: ((tlo[k] + thi[k]) / 2.0 - cen) for k in feet}
    along = sorted({round(float(pos[k] @ u) / 10.0) for k in feet})

    def place(k):
        a = round(float(pos[k] @ u) / 10.0)
        fb = "front" if a == along[-1] and len(along) > 1 else "rear" if a == along[0] and len(along) > 1 else \
            "middle" if len(along) > 2 else ""
        sd = float(pos[k] @ right)
        lr = "right" if sd > 5.0 else "left" if sd < -5.0 else ""
        return " ".join(x for x in (fb, lr) if x) or "wheel"

    wrows = []
    for k in sorted(feet, key=lambda k_: -float(pos[k_] @ u)):
        row = dict(wheel=place(k), part=owners[k], what=what(k))
        if k in on0:
            row["on_at_the_start"] = owners[on0[k]]
            row["on_what"] = what(on0[k])
            if k in drops:
                row["steps_down"] = dict(after_studs=round(drops[k][0] / 20.0, 1), ldu=round(drops[k][1], 1))
            if k in left:
                row["nothing_under_it_after_studs"] = round(left[k] / 20.0, 1)
                row["last_on"] = owners[last_on[k]]
        else:
            row["touches_nothing_at_the_start"] = f"nothing within {LOWER[-1]:.0f} LDU under it"
        wrows.append(row)
    first_off = min(left.values()) if left else None

    # ---- what it comes to
    st = lambda d: f"{round(d / 20.0, 2):g} stud{'s' if abs(d - 20.0) > 1e-6 else ''}"
    says = []
    if fastened:
        says.append("it is joined to " + ", ".join(f"{o_} ({', '.join(f'{v} {k_}' for k_, v in kk.items())})"
                                                   for o_, kk in list(fastened.items())[:4]) +
                    ": held there, it does not drive off - loosen it (only its wheels on the ground)")
    if lift is None:
        says.append(f"it sits more than {SUNK[-1]:g} LDU into what is under it")
    elif lift:
        says.append(f"it sits {lift:g} LDU into what is under its wheels: driven {lift:g} LDU higher")
    way = tname if isinstance(tname, str) else "that way"
    if legs:
        way = "along its path (" + ", then ".join(
            (f"turned {t_['degrees']:+d} degrees, " if t_ else "") + f"{l_['toward']} {l_['drove']:g}" +
            (f" of {l_['studs']:g}" if l_["drove"] < l_["studs"] - 1e-6 else "")
            for l_, t_ in ((l_, next((t for t in turns if t["before_leg"] == i + 1), None))
                           for i, l_ in enumerate(legs_out))) + ")"
    if not hits:
        says.append(f"it drives {st(D)} {way} clear of everything")
    else:
        h0 = hits[0]
        more = [h["runs_into"] for h in hits[1:]]
        says.append((f"it runs into {h0['runs_into']} ({h0['what']}) at once" if clear_for <= 0 and
                     "turning_degrees" not in h0 else
                     f"it drives {st(clear_for)} {way}, then " +
                     (f"turning ({h0['turning_degrees']:+d} degrees of {next(t['degrees'] for t in turns if t['before_leg'] == h0['on_leg']):+d}) " if "turning_degrees" in h0 else "") +
                     f"runs into {h0['runs_into']} ({h0['what']})") +
                    f" with {h0['with_its']} ({h0['its_what']})" +
                    (f" - a step up of {h0['a_step_up_ldu']:g} LDU under a wheel" if 'a_step_up_ldu' in h0 else "") +
                    (f" (there too: {', '.join(more)})" if more else "") + " - nothing further was followed")
        if way_there:
            says.append(way_there.pop("_says"))
    floating = [r_ for r_ in wrows if "touches_nothing_at_the_start" in r_]
    if floating and len(floating) == len(wrows):
        says.append("none of its wheels stands on anything: it rests on something else (a lift, its body)")
    elif floating:
        says.append(", ".join(r_["wheel"] for r_ in floating) + " wheel touches nothing")
    if out_after is not None and out_after > 0:
        says.append(f"it is out (nothing standing over or beside it) after {st(out_after)}")
    elif out_after is not None:
        says.append("it stands in the open from the start")
    elif not hits:
        says.append(f"it is not yet out after {st(D)}: something stands over or beside it all the way")
    if first_off is not None:
        who = [r_["wheel"] for r_ in wrows if r_.get("nothing_under_it_after_studs") == round(first_off / 20.0, 1)]
        says.append(f"its {' and '.join(who[:2])} wheel{'s' if len(who) > 1 else ''} "
                    f"{'have' if len(who) > 1 else 'has'} nothing under {'them' if len(who) > 1 else 'it'} after "
                    f"{st(first_off)}" +
                    (f", {st(out_after - first_off)} before it is out: what it drives on ends too soon for "
                     f"its length" if out_after is not None and out_after > first_off else
                     ", before it is out" if out_after is None and not hits else ""))
    ends_ = legs_out[-1]["toward"] if legs and legs_out and not (turns and not turns[-1]["clear"]) else None
    if legs and turns:
        says.append("at each corner it turns on the spot about its middle, the end that led on its first leg "
                    "leading on" + (f" - it ends facing {ends_}" if ends_ else ""))
    out = dict(says="; ".join(says) + ".", vehicle=ids[0] if len(ids) == 1 else ids,
               toward=tname if not legs else [n_ for _, n_, _ in legs],
               **({"chosen": chose} if chose else {}), studs=round(D / 20.0, 1),
               clear_for_studs=round(clear_for / 20.0, 1), runs_into=hits,
               out_after_studs=None if out_after is None else round(out_after / 20.0, 1),
               wheels_stand_for_studs=None if first_off is None else round(first_off / 20.0, 1),
               wheels=wrows)
    if legs:
        out["path"] = legs_out
        if turns:
            out["turns"] = turns
        # (which way it faces where it ends: the way it drove its last leg - "the final heading isn't reported",
        # a bus depot's designer, round 35)
        if ends_:
            out["ends_facing"] = ends_
    if way_there:
        out["way_there"] = way_there
    if how:
        out["the_vehicle"] = how
    if riders:
        out["goes_along"] = sorted({owners[k] for k in riders})[:12]
    if fastened:
        out["joined_to"] = fastened
    if lift:
        out["sits_into_the_ground_ldu"] = lift
    if overlaps0:
        out["overlapping_at_the_start"] = overlaps0[:6]
    if apply and legs:
        T = T_end if T_end is not None else np.eye(4)
        T = T.copy()
        T[:3, 3] -= base                       # (the lift onto the ground was only for the drive)
        T[:3, :3] = np.where(np.abs(T[:3, :3]) < 1e-9, 0.0, T[:3, :3])
        T[:3, :3] = np.where(np.abs(np.abs(T[:3, :3]) - 1.0) < 1e-9, np.sign(T[:3, :3]), T[:3, :3])
        if clear_for <= 0 and not any(t["clear"] for t in turns):
            out["moved"] = "not moved: it runs into something at once"
        else:
            s._snapshot()
            shared = set()
            for rid in move_refs:
                if "." in rid:
                    sub_, r_, F_ = s.locate(rid, mname)
                    F_ = np.asarray(F_, float)
                    r_.m[:] = np.linalg.inv(F_) @ T @ F_ @ np.asarray(r_.m, float)
                    if s.placed(sub_, mname) > 1:
                        shared.add(sub_)
                else:
                    r_ = s.find(rid, mname)
                    r_.m[:] = T @ np.asarray(r_.m, float)
            s._doc_cache = None
            if shared:
                out["moved_in"] = dict(submodels=sorted(shared), what="moved in the submodel that places it, "
                                       "which stands here more than once: every copy's moved")
            c0 = (vlo + vhi) / 2.0
            out["moved"] = (f"moved {clear_for / 20.0:g} studs along its path"
                            f"{' (as far as it goes clear)' if clear_for < D - 1e-6 else ''}: one undo() takes it "
                            f"back")
            out["moved_by_ldu"] = [round(float(v), 2) for v in (T[:3, :3] @ c0 + T[:3, 3] - c0)]
            turned = sum(t["degrees"] for t in turns if t["clear"])
            if turned:
                out["turned_degrees"] = turned
    elif apply:
        to = clear_for
        if to <= 0:
            out["moved"] = "not moved: it runs into something at once"
        else:
            s._snapshot()
            off = u * to
            shared = set()
            for rid in move_refs:
                if "." in rid:
                    # (in the submodel that places it, by the way that submodel stands here)
                    sub_, r_, F_ = s.locate(rid, mname)
                    r_.m[:3, 3] = r_.m[:3, 3] + np.asarray(F_, float)[:3, :3].T @ off
                    if s.placed(sub_, mname) > 1:
                        shared.add(sub_)
                else:
                    r_ = s.find(rid, mname)
                    r_.m[:3, 3] = r_.m[:3, 3] + off
            s._doc_cache = None
            if shared:
                out["moved_in"] = dict(submodels=sorted(shared), what="moved in the submodel that places it, "
                                       "which stands here more than once: every copy's moved")
            out["moved"] = (f"moved {to / 20.0:g} studs {tname if isinstance(tname, str) else 'that way'}"
                            f"{' (as far as it goes clear)' if to < D - 1e-6 else ''}: one undo() takes it back")
            out["moved_by_ldu"] = [round(float(v), 2) for v in off]
    return out
