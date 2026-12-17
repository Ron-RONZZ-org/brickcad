"""What the studio page draws: the model's parts as instances of meshes, the colours, and the plan for replaying
its building - which parts each step adds, where each lies on the table before it is picked up, and the way
it goes in (the direction the assembly check found it can be pushed in along, so a part comes down onto its
studs, slides onto its axle, goes in sideways under a ledge)."""
from __future__ import annotations

import hashlib
import math
import time

import numpy as np

from .meshes import mesh_key


def _cols(m: np.ndarray) -> list:
    """A 4x4 matrix as 16 numbers, column by column (three.js Matrix4.fromArray)."""
    return [round(float(v), 5) for v in np.asarray(m, float).T.reshape(-1)]


def colour_table(lib) -> dict:
    out = {}
    for code, c in lib.colours.by_code.items():
        out[str(code)] = dict(name=c.name, rgb=[round(x / 255, 4) for x in c.rgb],
                              edge=[round(x / 255, 4) for x in c.edge], alpha=round(c.alpha / 255, 3),
                              material=c.material or "")
    return out


def _corners(lo, hi) -> np.ndarray:
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)


def _world_corners(scope, insts) -> np.ndarray:
    """(n, 8, 3): the corners of each instance's box where it stands (NaN for one with no shape) - a kind of part
    at a time, all its instances at once."""
    W = np.full((len(insts), 8, 3), np.nan)
    by: dict = {}
    for k, ins in enumerate(insts):
        by.setdefault(ins.part, []).append(k)
    for part, ks in by.items():
        f = scope.flat(part)
        if f is None or not (len(f.tris) or len(f.lines)):
            continue
        c = _corners(*f.bbox())
        M = np.stack([insts[k].m for k in ks]).astype(float)
        W[ks] = np.matmul(c[None], np.transpose(M[:, :3, :3], (0, 2, 1))) + M[:, None, :3, 3]
    return W


def listed(s, mname: str) -> tuple[list, list, list]:
    """The model's instances as the page draws them - the list its mechanism moves (motion.build): one for
    each part, and for a part LDraw gives as one assembly whose pieces move against each other (a shock
    absorber, a linear actuator, a universal joint) one for each piece, all under the part's id. With them
    the ids, and for each piece (the assembly's name, which piece, its colour in the assembly's file).
    (Drawn as the one part each, a motion's frames - numbered by the mechanism's list - moved other parts
    than its own in every model that has such a part, and no actuator was ever seen to go out.)"""
    from .. import motion
    insts, owners = s._instances_of(mname)
    pieces: list = []
    out_i, out_o = motion._expand(s, s.doc().scope, insts, owners, pieces=pieces)[:2]
    return out_i, out_o, pieces


def scene(s, model: str | None = None) -> dict:
    """The parts of a model as the page builds them: each instance with its mesh key, colour and world matrix
    (LDraw units, -y up), grouped into units - what the top-level model places, one part or a whole
    submodel - with the step each comes in. A piece of a one-part assembly has `of` (the part it is a piece
    of), `piece` (which: 0 stands for the part where parts are counted) and `paint` (its own colour, where the
    assembly's file gives it one)."""
    mname = s._model_name(model) if model else s.main
    insts, owners, pieces = listed(s, mname)
    scope = s.doc().scope
    mdl = s.models[mname]
    by_unit: dict[str, list] = {}
    rows = []
    # (the parts' boxes, mesh keys and matrices a kind of part at a time, all at once - the same numbers: a scene
    # of 375,000 parts was 5.4 s here, its page waiting on it - round 36)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    n = len(insts)
    if n:
        WC = _world_corners(scope, insts)
        ok = ~np.isnan(WC[:, 0, 0])
        if ok.any():
            lo, hi = WC[ok].reshape(-1, 3).min(0), WC[ok].reshape(-1, 3).max(0)
        MA = np.stack([np.asarray(i.m, float) for i in insts]).transpose(0, 2, 1).reshape(n, 16)
        # (a matrix of whole numbers - most parts' - is its own rounding: 6 million round() calls a second less)
        whole = (MA == np.round(MA)).all(1).tolist()
        MT = MA.tolist()
    keyof: dict = {}
    for k, (ins, o) in enumerate(zip(insts, owners)):
        unit = o.split(".")[0]
        kk = keyof.get(ins.part)
        if kk is None:
            kk = keyof[ins.part] = mesh_key(scope, ins.part)
        rows.append(dict(i=k, id=o, unit=unit, part=ins.part, key=kk, color=int(ins.color),
                         m=MT[k] if whole[k] else [round(v, 5) for v in MT[k]], role=ins.role))
        if pieces[k] is not None:
            of, which, paint = pieces[k]
            rows[-1].update(of=of, piece=which)
            if paint != 16 and paint != int(ins.color):
                rows[-1]["paint"] = paint
            if which == 0:
                fa = scope.file(of)
                rows[-1]["of_title"] = (fa.title if fa else "").lstrip("~=_ ")
        by_unit.setdefault(unit, []).append(k)
    if not np.isfinite(lo).all():
        lo, hi = np.zeros(3), np.zeros(3)
    units = []
    for r in mdl.refs:
        f = scope.file(r.name)
        units.append(dict(id=r.id, name=r.name, title=(f.title if f else "").lstrip("~=_ "), color=int(r.color),
                          step=int(r.step), m=_cols(r.m), parts=by_unit.get(r.id, [])))
    out = dict(model=mname, models=list(s.models), rev=s.rev, source=getattr(s, "path", "") or "",
               instances=rows, units=units, bbox=[lo.round(2).tolist(), hi.round(2).tolist()],
               floor_y=round(float(hi[1]), 3), steps=sorted({u["step"] for u in units}),
               n_parts=sum(1 for r in rows if not r.get("piece")),
               n_meshes=len({r.get("of") or r["part"] for r in rows}))
    try:
        out["strings"] = rods_at(s, model)
    except Exception:
        out["strings"] = []
    return out


def rods_at(s, model=None, T=None) -> list:
    """Strings and rubber belts (no parts of the file) as straight rods: [[ax, ay, az, bx, by, bz, radius]]."""
    mname = s._model_name(model) if model else s.main
    mdl = s.models[mname]
    s._poses(mdl)
    if not getattr(mdl, "strings", None) and not getattr(mdl, "belts", None):
        return []
    from .. import motion, strings as _strings
    mech, insts, owners, rep, _ = motion.build(s, model)
    rods = []
    if getattr(mdl, "strings", None):
        rods += _strings.segments(s, mech, insts, owners, T or {}, model)
    if getattr(mdl, "belts", None):
        rods += motion.belt_rods(s, mech, insts, T or {})
    return [_rod_row(r) for r in rods if r is not None]


def _rod_row(r) -> list:
    m = r.m
    a = m[:3, 3]
    b = a + m[:3, 1]
    rad = float(np.linalg.norm(m[:3, 0]))
    return [round(float(v), 3) for v in (*a, *b)] + [round(rad, 3)]


# ---------------------------------------------------------------- the build, replayed

_DOWNS = [np.eye(3)]
for _ax in range(3):
    for _sg in (1.0, -1.0):
        # the rotation that turns the part's own axis `_ax` (sign _sg) to point down (+y)
        _v = np.zeros(3); _v[_ax] = _sg
        _t = np.array([0.0, 1.0, 0.0])
        _c = float(_v @ _t)
        if abs(_c - 1.0) < 1e-9:
            continue
        if abs(_c + 1.0) < 1e-9:
            _R = np.diag([1.0, -1.0, -1.0])
        else:
            _k = np.cross(_v, _t); _s = float(np.linalg.norm(_k)); _k /= _s
            _K = np.array([[0, -_k[2], _k[1]], [_k[2], 0, -_k[0]], [-_k[1], _k[0], 0]])
            _R = np.eye(3) + _s * _K + (1 - _c) * _K @ _K
        _DOWNS.append(_R)


def _rest(points: np.ndarray, single: bool) -> np.ndarray:
    """How a loose part lies on the table: on whichever face makes it lowest (a beam on its side, a tyre flat,
    a brick on its tubes) - as drawn when that is about as low. A sub-assembly stands as it is built."""
    if not single:
        return np.eye(3)
    best, R0 = None, np.eye(3)
    h0 = float(np.ptp((points @ R0.T)[:, 1]))
    for R in _DOWNS:
        h = float(np.ptp((points @ R.T)[:, 1]))
        if best is None or h < best[0] - 1e-6:
            best = (h, R)
    return R0 if h0 <= best[0] * 1.12 + 0.5 else best[1]


def _yaw(rid: str) -> float:
    h = int(hashlib.md5(rid.encode()).hexdigest()[:8], 16)
    return (h % 3600) / 10.0 - 180.0


# a scene bigger than this is planned lightly: what the replay brings in at once is a block of it, a building,
# a tree - at most UNITS_MOST of them - and each comes in from above. (A campus of 375,000 parts was 352,871
# units, each with the way in worked out: 163 s before the build bar could be used, 14 MB for the page.)
BIG = 40000
UNITS_MOST = 4000


def _replay_units(s, mname: str, owners: list, most: int | None = None) -> tuple[list, set]:
    """What the replay brings in one at a time: the parts and submodels the model places - and inside a
    submodel that holds much of the model (a truck whose main model places the whole truck), its own parts
    and submodels, in its own steps after the steps before it. Each: dict(id, name, m (its frame), key (the
    steps on the way down), order, parts (instance indices)). Also the top-level ids so taken apart.
    most: no more units than that - the biggest submodels opened first, a round at a time (a huge scene)."""
    scope = s.doc().scope
    total = max(len(owners), 1)
    pos: dict[str, list] = {}
    for k, o in enumerate(owners):
        parts = o.split(".")
        for d in range(1, len(parts) + 1):
            pos.setdefault(".".join(parts[:d]), []).append(k)
    mdl = s.models[mname]
    units = [dict(id=r.id, name=r.name, m=np.asarray(r.m, float), key=(int(r.step),), order=(i,))
             for i, r in enumerate(mdl.refs)]
    opened = set()
    for _ in range(8):
        out, changed = [], False
        can = None
        if most is not None:
            # (which may be opened this round within the limit: the biggest first)
            cand = []
            for i, u in enumerate(units):
                ks = pos.get(u["id"], [])
                sub = None if scope.is_part(u["name"]) else s.models.get(u["name"])
                if sub is not None and len(sub.refs) > 1 and len(ks) > 4 and \
                        (len(ks) >= 30 or len(ks) >= 0.25 * total):
                    cand.append((-len(ks), i, len(sub.refs)))
            n_, can = len(units), set()
            for _, i, k in sorted(cand):
                if n_ + k - 1 <= most:
                    can.add(i)
                    n_ += k - 1
        for i, u in enumerate(units):
            ks = pos.get(u["id"], [])
            sub = None if scope.is_part(u["name"]) else s.models.get(u["name"])
            if sub is not None and len(sub.refs) > 1 and len(ks) > 4 and (len(ks) >= 30 or len(ks) >= 0.25 * total) \
                    and (can is None or i in can):
                opened.add(u["id"].split(".")[0])
                for j, c in enumerate(sub.refs):
                    out.append(dict(id=f"{u['id']}.{c.id}", name=c.name, m=u["m"] @ np.asarray(c.m, float),
                                    key=u["key"] + (int(c.step),), order=u["order"] + (j,)))
                changed = True
            else:
                out.append(u)
        units = out
        if not changed:
            break
    for u in units:
        u["parts"] = pos.get(u["id"], [])
    return [u for u in units if u["parts"]], opened


def build_plan(s, model: str | None = None, budget: float = 40.0) -> dict:
    """The model built step by step: `steps` (the units each adds, in order) and `units`: for each, its frame
    (`m`), its instances (`parts`, indices into the scene's instances), its pose on the table before it is
    picked up (`pile`) and the way it goes in (`frm`: the direction from its place back out to where it
    comes from; `turn`: [how far out along `frm`, the way it then goes on], when it goes in round a corner).
    The steps are the model's own - inside a big submodel, that submodel's - or, for a model with none, the
    steps plan_steps() would cut, nothing written."""
    t0 = time.time()
    mname = s._model_name(model) if model else s.main
    insts, owners, _ = listed(s, mname)
    if not owners:
        return dict(model=mname, rev=s.rev, steps=[], units={}, source="empty")
    from .. import assembly
    big = len(owners) > BIG
    runits, opened = _replay_units(s, mname, owners, most=UNITS_MOST if big else None)
    by_id = {u["id"]: u for u in runits}
    seq = [u["id"] for u in sorted(runits, key=lambda u: (u["key"], u["order"]))]
    step_key = {u["id"]: u["key"] for u in runits}
    source = "model" if not opened else "model, inside its submodels"
    if not opened and len({u["key"] for u in runits}) <= 1 and len(runits) > 6 and not big:
        try:
            p = assembly.plan_steps(s, mname, max_parts=6, apply=False, budget=min(budget, 30.0))
            got = {u: row["step"] for row in p.get("by_step", []) if "parts" in row for u in row["parts"]}
            flat_order = []

            def walk(x):
                for y in x:
                    if isinstance(y, list):
                        walk(y)
                    elif y != "...":
                        flat_order.append(y)
            walk(p.get("order", []))
            if got:
                last = 1
                for u in sorted(runits, key=lambda u: u["order"]):
                    last = got.get(u["id"], last)
                    step_key[u["id"]] = (last,)
                at = {u: i for i, u in enumerate(flat_order)}
                seq = sorted(step_key, key=lambda u: (step_key[u], at.get(u, 10 ** 6), by_id[u]["order"]))
                source = "planned"
        except Exception:
            pass
    steps = []
    for u in seq:
        if not steps or steps[-1]["key"] != step_key[u]:
            steps.append(dict(key=step_key[u], units=[]))
        steps[-1]["units"].append(u)
    for i, st in enumerate(steps):
        st["n"] = i + 1
        st["step"] = list(st.pop("key"))
    # ---- the way each goes in, given what is in place before it (the assembly check's units: the parts and
    # submodels of the model, and of the submodels it was taken into)
    ways: dict[str, dict] = {}
    A = None
    try:
        # (a huge scene: each comes in from above - the assembly check of 375,000 parts alone is minutes)
        A = None if big else assembly.Assembly(s, mname, dissolve=opened)
    except Exception:
        A = None
    present = np.zeros(len(A.order), bool) if A is not None else None
    up = [0.0, -1.0, 0.0]
    timed_out = False
    seen_g: dict = {}
    for u in seq:
        row = dict(frm=up, turn=None, how="from above")
        ks_ = by_id[u]["parts"]
        if len(ks_) == 1 and insts[ks_[0]].role == "sticker":
            # a sticker is pressed onto its face: it comes from in front of it (its printed side looks along -y)
            n_ = -np.asarray(insts[ks_[0]].m, float)[:3, 1]
            n_ = n_ / max(float(np.linalg.norm(n_)), 1e-9)
            ways[u] = dict(frm=[round(float(x), 4) + 0.0 for x in n_], turn=None, how="pressed onto its face")
            continue
        if A is not None:
            try:
                g = A._find(A._unit_of(owners[by_id[u]["parts"][0]]))
                gi = A.gid.get(g)
                if g in seen_g:
                    row = dict(seen_g[g])                     # (a piece of one the check takes whole)
                elif gi is not None:
                    if present.any() and time.time() - t0 < budget:
                        A.turned_off = None
                        ok, v = A.goes_in(g, present)
                        if ok:
                            v = np.asarray(v, float)
                            row = dict(frm=[round(float(x), 4) for x in v], turn=None, how="as the assembly check found")
                            if A.turned_off is not None:
                                far, w = A.turned_off
                                row["turn"] = [float(far), [round(float(x), 4) for x in np.asarray(w, float)]]
                        else:
                            row["how"] = "no straight way in was found: shown from above"
                    elif present.any():
                        timed_out = True
                    present[gi] = True
                    seen_g[g] = row
            except Exception:
                pass
        ways[u] = row
    # ---- where each lies on the table before it is picked up: in rows in front of the model (-z), by step
    scope = s.doc().scope
    if big:
        # (the parts' corners worked out at once, a kind of part at a time: the scene's box, and each unit's)
        WC = _world_corners(scope, insts)
        ok_ = ~np.isnan(WC[:, 0, 0])
        lo_ = WC[ok_].reshape(-1, 3).min(0) if ok_.any() else np.zeros(3)
        hi_ = WC[ok_].reshape(-1, 3).max(0) if ok_.any() else np.zeros(3)
        lo, hi = lo_.round(2), hi_.round(2)
        floor_y = round(float(hi_[1]), 3)
    else:
        sc = scene(s, model)
        floor_y = sc["floor_y"]
        lo, hi = np.asarray(sc["bbox"][0]), np.asarray(sc["bbox"][1])
    rest_rows = []
    for u in runits:
        Binv = np.linalg.inv(u["m"])
        if big:
            ks_ = [k for k in u["parts"] if ok_[k]]
            P = (WC[ks_].reshape(-1, 3) @ Binv[:3, :3].T + Binv[:3, 3]) if ks_ else np.zeros((1, 3))
            R = _rest(P, single=len(u["parts"]) == 1)
            a = math.radians(_yaw(u["id"]))
            Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
            rest_rows.append((u["id"], Ry @ R, P @ (Ry @ R).T))
            continue
        pts = []
        for k in u["parts"]:
            f = scope.flat(insts[k].part)
            if f is None or not (len(f.tris) or len(f.lines)):
                continue
            L = Binv @ insts[k].m
            pts.append(_corners(*f.bbox()) @ L[:3, :3].T + L[:3, 3])
        P = np.vstack(pts) if pts else np.zeros((1, 3))
        R = _rest(P, single=len(u["parts"]) == 1)
        a = math.radians(_yaw(u["id"]))
        Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        rest_rows.append((u["id"], Ry @ R, P @ (Ry @ R).T))
    # the parts come in bags, as a set's do: the steps in runs of about BAG parts, a bag opened when the one
    # before is used up - and only its parts lie on the desk, in rows in front of the model (-z), the first
    # to go in nearest (1,171 parts at once covered the desk)
    BAG = 48
    bag_of, bag, n_in = {}, 0, 0
    for st in steps:
        n_st = sum(len(by_id[u]["parts"]) for u in st["units"])
        if n_in and n_in + n_st > BAG:
            bag, n_in = bag + 1, 0
        for u in st["units"]:
            bag_of[u] = bag
        n_in += n_st
        st["bag"] = bag
    gap = 4.0
    order_ = {u: i for i, u in enumerate(seq)}
    rest_rows.sort(key=lambda t: order_.get(t[0], 0))
    area = {}
    for rid, _, Q in rest_rows:
        area[bag_of.get(rid, 0)] = area.get(bag_of.get(rid, 0), 0.0) + (np.ptp(Q[:, 0]) + gap) * (np.ptp(Q[:, 2]) + gap)
    units = {}
    cur_bag = None
    for rid, Rm, Q in rest_rows:
        b = bag_of.get(rid, 0)
        if b != cur_bag:
            cur_bag = b
            width = max(float(hi[0] - lo[0]) * 1.2, 320.0, math.sqrt(area.get(b, 0.0)) * 1.25)
            x0 = float(lo[0] + hi[0]) / 2 - width / 2
            z = float(lo[2]) - 40.0
            x = x0
            row_depth = 0.0
        w, d = float(np.ptp(Q[:, 0])), float(np.ptp(Q[:, 2]))
        if x + w > x0 + width and x > x0:
            x = x0
            z -= row_depth + gap
            row_depth = 0.0
        cx = x + w / 2
        cz = z - d / 2
        t = np.array([cx - (Q[:, 0].max() + Q[:, 0].min()) / 2, floor_y - Q[:, 1].max(),
                      cz - (Q[:, 2].max() + Q[:, 2].min()) / 2])
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = Rm, t
        u = by_id[rid]
        units[rid] = dict(m=_cols(u["m"]), parts=u["parts"], name=u["name"], pile=_cols(M), bag=b,
                          **ways.get(rid, dict(frm=up, turn=None, how="from above")))
        x += w + gap
        row_depth = max(row_depth, d)
    return dict(model=mname, rev=s.rev, source=source, steps=steps, units=units, floor_y=floor_y, bags=bag + 1,
                **({"opened": sorted(opened)} if opened else {}),
                seconds=round(time.time() - t0, 2), **({"ways_cut_short": True} if timed_out else {}),
                **({"ways": f"from above: a scene of {len(owners)} parts is brought in a block, a building, a "
                            f"tree at a time, each from above"} if big else {}))
