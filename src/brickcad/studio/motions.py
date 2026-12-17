"""The model's mechanisms for the studio: what can be set going, and for one of them the whole motion from one
end of its travel to the other as poses of the parts that move - the same motion drive() and travel() follow
(gear trains, linkages, worms, actuators, strings, hanging parts), sampled for playing back."""
from __future__ import annotations

import base64
import json
import math

import numpy as np

MAX_FRAMES = 1500                               # over the whole range; a page interpolates between them
MAX_TURN_DEG = 30.0                             # a frame is kept once a part has turned this far since the last
MAX_SHIFT_LDU = 3.0                             # ... or moved this far
MIN_FRAMES_A_WAY = 24


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.float32).tobytes()).decode()


def list_motions(s, model: str | None = None) -> dict:
    """What a hand can set going: each motion mechanism() lists (a crank and its gear train, a steering
    knob), each part that turns on its own (a wheel, a rotor), each swivel on a ball."""
    from .. import mcp_server as m
    # (the session given - maybe a copy of the one the agent works in - not the agent's own)
    try:
        mech = json.loads(m._j(s.mechanism(model or None, None)))
    except KeyError as e:
        mech = dict(error=str(e))
    rows = []
    strings_by = {}
    for st in mech.get("strings", []) or []:
        w = str(st.get("wound_by", ""))
        if w.startswith("drive('"):
            strings_by.setdefault(w.split("'")[1], []).append(st.get("name"))
    for i, mo in enumerate(mech.get("motions", []) or []):
        d = mo.get("drive") or {}
        if not d.get("part"):
            continue
        moves = mo.get("moves", [])
        what = next((r["what"] for r in moves if d["part"] in r.get("parts", [])), "")
        n = sum(r.get("n", 1) for r in moves)
        rows.append(dict(key=f"m{i}", part=d["part"], about=d.get("about"), mode="slide" if d.get("slide") else "turn",
                         title=what.split(",")[0][:60] or d["part"], what=what[:120], n_parts=n,
                         moves=[dict(parts=r.get("parts", [])[:6], what=r.get("what", "")[:70], does=r.get("does"),
                                     ratio=r.get("ratio")) for r in moves[:8]],
                         **({"held": d["with_held"]} if d.get("with_held") else {}),
                         **({"strings": strings_by[d["part"]]} if d["part"] in strings_by else {}),
                         kind="mechanism"))
    for i, r in enumerate(mech.get("turns_freely", []) or []):
        rows.append(dict(key=f"f{i}", part=r["part"], about=r.get("about"), mode="turn",
                         title=r.get("what", r["part"]).split(",")[0][:60], what=r.get("what", "")[:120],
                         n_parts=r.get("n", 1), kind="turns freely",
                         **({"strings": [r["winds_the_string"]]} if r.get("winds_the_string") else {})))
    diffs = mech.get("differentials") or []
    return dict(model=model or s.main, rev=s.rev, motions=rows, degrees_of_freedom=mech.get("degrees_of_freedom"),
                **({"differentials": diffs} if diffs else {}),
                **({"note": mech["note"]} if mech.get("note") else {}))


def stand_after(prev, part: str, about, mode: str, q: float, model: str | None = None):
    """A copy of the session `prev` standing as the motion (part, about, mode) leaves it when it is taken `q`
    (degrees or LDU) from where `prev` stands - its pose kept beside the model (Session._stand), the model's
    own lines untouched: the next motion goes on from there. With it, what came of the drive."""
    from .. import motion
    from .server import _frozen
    c = _frozen(prev)
    mname = c._model_name(model) if model else c.main
    was = getattr(prev, "_stand", None)
    c._stand = (mname, None if was is None or was[0] != mname or was[1] is None else list(was[1]))
    note = dict(part=part, asked=round(float(q), 3))
    if abs(float(q)) < 1e-6:
        return c, dict(note, done=0.0)
    try:
        r = motion.drive(c, part, float(q), about=about, slide=mode == "slide", model=model, collisions=False,
                         apply=True, settle_most=1500, budget=60.0)
    except (KeyError, ValueError) as e:
        return c, dict(note, error=str(e.args[0] if e.args else e)[:200])
    if r.get("error") or r.get("locked"):
        return c, dict(note, error=str(r.get("error") or r.get("locked"))[:200])
    note["done"] = r.get("done", r.get("turned", q))
    try:
        _carry_loops(prev, c, model)
    except Exception:
        pass
    try:
        _carry_stickers(prev, c, model)
    except Exception:
        pass
    if r.get("reached") is False:
        note["stopped_short"] = True
    if r.get("warning"):
        note["warning"] = str(r["warning"])[:200]
    return c, note


def _loops(s, insts) -> list:
    """The treads and chains among the instances `insts` as they stand, each as tread.find_loops gives it."""
    from .. import tread as _tr
    from ..gears import Gears, belt_wheels
    scope = s.doc().scope
    an = s.an
    frames, M, by_part = {}, {}, {}
    for k, i in enumerate(insts):
        if i.role not in ("part", "chain", "flex") or an.kind_of(i, scope).kind != "chain":
            continue
        if i.part not in by_part:
            try:
                by_part[i.part] = _tr.link_frame(s.connectors(i.part))
            except Exception:
                by_part[i.part] = None
        if by_part[i.part] is not None:
            frames[k], M[k] = by_part[i.part], np.asarray(i.m, float)
    if len(M) < 8:
        return []
    return _tr.find_loops(M, frames, belt_wheels(insts, scope, Gears(an)))


def _spins_in_place(R, t, o, u) -> bool:
    """Whether a wheel moved by (R, t) has only turned about its own axle (through o, along u)."""
    R, t = np.asarray(R, float), np.asarray(t, float)
    return float(np.linalg.norm(R @ u - u)) < 1e-3 and float(np.linalg.norm(R @ o + t - o)) < 0.5


def _carry_loops(prev, c, model=None):
    """After a motion: the links of every tread and chain put where the turn of their wheels leaves them, in
    the pose `c` keeps beside its model (the kernel turns the wheels and leaves the links where they are drawn)."""
    from .. import motion, tread as _tr
    st = getattr(c, "_stand", None)
    if st is None or st[1] is None:
        return
    _, insts, _, _, _ = motion.build(prev, model)
    if len(insts) != len(st[1]):
        return
    new, moved = list(st[1]), False
    for lp in _loops(prev, insts):
        for (kw, o, uw, per_turn, dirn) in lp["wheels"]:
            W0, W1 = np.asarray(insts[kw].m, float), np.asarray(new[kw], float)
            D = W1 @ np.linalg.inv(W0)
            if np.allclose(D, np.eye(4), atol=1e-7):
                continue
            if _spins_in_place(D[:3, :3], D[:3, 3], o, uw):
                slots = dirn * _tr.turned_about(D[:3, :3], uw) * per_turn / (2 * math.pi)
                for kk, Mk in _tr.advanced(lp, slots).items():
                    new[kk] = Mk
                moved = True
            break
    if moved:
        c._stand = (st[0], new)
        c._mech_cache = c._mech_cache_road = None


def _carry_stickers(prev, c, model=None):
    """After a motion: each sticker where the part it is stuck on has gone, in the pose `c` keeps beside its
    model (the kernel moves the bodies of the mechanism; a sticker is none of them - it holds nothing)."""
    from .. import motion
    st = getattr(c, "_stand", None)
    if st is None or st[1] is None:
        return
    pairs = prev.stuck_deep(model)
    if not pairs:
        return
    _, insts, owners, _, _ = motion.build(prev, model)
    if len(insts) != len(st[1]):
        return
    idx = {o: k for k, o in enumerate(owners)}
    new, moved = list(st[1]), False
    for so, co in pairs.items():
        ks, kc = idx.get(so), idx.get(co)
        if ks is None or kc is None:
            continue
        C0, C1 = np.asarray(insts[kc].m, float), np.asarray(new[kc], float)
        if np.allclose(C0, C1, atol=1e-7) or not np.allclose(np.asarray(new[ks], float), insts[ks].m, atol=1e-7):
            continue
        new[ks] = C1 @ np.linalg.solve(C0, np.asarray(insts[ks].m, float))
        moved = True
    if moved:
        c._stand = (st[0], new)
        c._mech_cache = c._mech_cache_road = None


def stand_rows(base, stood, model: str | None = None) -> dict | None:
    """Where the parts of the session `stood` stand that are not where the model `base` has them: `moved`
    (indices into the scene's instances) and `mats` (12 numbers each, as a motion's frames), with the strings
    and belts as they run in that pose. None when every part is where it was drawn."""
    from .scene import listed, rods_at
    mname = base._model_name(model) if model else base.main
    st = getattr(stood, "_stand", None)
    if st is None or st[0] != mname or st[1] is None:
        return None
    insts, _, _ = listed(base, mname)
    moved = [k for k, (ins, W) in enumerate(zip(insts, st[1])) if not np.allclose(ins.m, W, atol=1e-4)]
    if not moved:
        return None
    mats = np.zeros((len(moved), 12), np.float32)
    for j, k in enumerate(moved):
        mats[j] = np.asarray(st[1][k], np.float32)[:3, :4].T.reshape(-1)
    out = dict(moved=moved, mats=_b64(mats))
    mdl = base.model(model)
    if getattr(mdl, "strings", None) or getattr(mdl, "belts", None):
        try:
            out["rods"] = rods_at(stood, model)
        except Exception:
            out["rods"] = []
    return out


def motion_frames(s, part: str, about: str | None = None, mode: str = "turn", model: str | None = None,
                  max_frames: int = MAX_FRAMES) -> dict:
    """The whole travel of one motion as frames: the driver's value at each (degrees or LDU), the world matrix
    of every instance that moves (12 numbers each: the 3 x 4 of a 4 x 4, column by column), and the strings
    and belts as rods. A motion with no ends is followed as far as travel() follows it (the slowest gear
    once round) and is meant to be played in a loop."""
    from .. import motion, strings as _strings
    from ..kinematics import LC
    from .scene import _rod_row
    coarse = {}

    def keep(way, **k):
        coarse[way] = k
    slide = mode == "slide"
    t = motion.travel(s, part, about=about, slide=slide, model=model, on_frames=keep)
    if t.get("error") or t.get("locked"):
        return dict(error=t.get("error") or t.get("locked"), part=part,
                    **({"would_move_without": t["would_move_without"]} if t.get("would_move_without") else {}))
    if not coarse:
        return dict(error="nothing moves", part=part)
    lo, hi = (t.get("range") or [None, None])
    free = lo is None and hi is None
    to_deg = (lambda q: math.degrees(q)) if not slide else (lambda q: q)
    # travel() found the ends; its frames are as sparse as a long sweep makes them (a hoist's crank 282
    # degrees apart). Each way is driven again to its end, in steps the fastest part turns at most 30
    # degrees in, the settling of what hangs or slides on a string done at every one of them
    w_max, v_max = 1e-3, 1e-3
    for k in coarse.values():
        g = k.get("g")
        for _, _, V in k["frames"][:: max(1, len(k["frames"]) // 50)]:
            for b, c in (g.col.items() if g is not None else ()):
                w_max = max(w_max, float(np.linalg.norm(V[c:c + 3])) / LC)
                v_max = max(v_max, float(np.linalg.norm(V[c + 3:c + 6])))
    if slide:
        step = min(math.radians(30.0) / w_max, 6.0 / v_max, 20.0)
        step = max(step, 0.1)
    else:
        step = max(min(30.0 / max(w_max, 1.0), 30.0, math.degrees(6.0 / v_max)), 0.25)
    runs = {}
    for way, k in sorted(coarse.items()):
        if free and way < 0:
            continue                                   # (a motion with no ends: one way round, played in a loop)
        end = (lo if way < 0 else hi)
        if end is None:
            end = to_deg(k["frames"][-1][0]) if k["frames"] else 0.0
        if abs(end) < 1e-6:
            continue
        fine = {}
        try:
            motion.drive(s, part, float(end), about=about, slide=slide, model=model,
                         step=min(step, abs(float(end)) / MIN_FRAMES_A_WAY), collisions=False,
                         settle_most=1500, budget=60.0, probe=lambda **k_: fine.update(k_))
        except Exception:
            fine = {}
        runs[way] = fine if fine.get("frames") else k
    if not runs:
        runs = coarse
    mdl = s.model(model)
    has_rods = bool(getattr(mdl, "strings", None) or getattr(mdl, "belts", None))
    any_run = next(iter(runs.values()))
    insts, owners = any_run["insts"], any_run["owners"]
    turn = mode != "slide"
    shown = (lambda q: math.degrees(q)) if turn else (lambda q: q)
    # the two runs, end to end: from the far end of the negative way back through the pose as built to the
    # far end of the positive way
    seq = []
    for way in (-1.0, 1.0):
        k = runs.get(way)
        if not k:
            continue
        fr = k["frames"]
        idx = list(range(len(fr)))
        part_ = [(shown(fr[i][0]), way, i) for i in idx]
        if way < 0:
            seq += list(reversed(part_[1:] if runs.get(1.0) else part_))
        else:
            seq += part_
    if not seq:
        return dict(error="no frames", part=part)
    # stickers ride on the parts they are stuck on: each goes as its part's body goes (no body of the
    # mechanism themselves - they hold nothing)
    try:
        pairs = s.stuck_deep(model)
        if pairs:
            idx = {o: k_ for k_, o in enumerate(owners)}
            for k in runs.values():
                bk = k["body_k"] = dict(k["body_k"])     # (a copy: the kernel's own is not to be added to)
                for so, co in pairs.items():
                    ks, kc = idx.get(so), idx.get(co)
                    if ks is not None and kc in bk and ks not in bk:
                        bk[ks] = bk[kc]
    except Exception:
        pass
    # what moves: every instance whose body is carried in any frame of either run
    moving = set()
    for way, k in runs.items():
        bk = k["body_k"]
        for _, T, _ in k["frames"]:
            moving.update(i for i, b in bk.items() if b in T)
    # a tread or a chain runs round with its wheels. Its links are no bodies of the mechanism - the kernel
    # turns the wheels and leaves the links where they are drawn - so each is put where the loop, so many slots
    # further on, has a link: by the turn of the first of its wheels that moves
    from .. import tread as _tr
    carried = []
    try:
        for lp in _loops(s, insts):
            w = next((w_ for w_ in lp["wheels"] if w_[0] in moving), None)
            if w is not None:
                carried.append((lp, w))
                moving.update(lp["links"])
    except Exception:
        carried = []
    moving = sorted(moving)
    # frames kept wherever something has turned far since the last kept one (a crank geared up three times
    # turns 100 degrees while a slow drum turns one: frames evenly spaced in the driver's angle made the
    # fast parts look as if they turned back), at most max_frames of them
    I3 = np.eye(3)

    def rot(fr):
        # each body's turn, and where its own middle has gone (a gear turning on its axle stays where it is)
        k = runs[fr[1]]
        c0 = getattr(k.get("mech"), "c0", {}) or {}
        out = {}
        for b, T_ in k["frames"][fr[2]][1].items():
            R_, t_ = np.asarray(T_[0], float), np.asarray(T_[1], float)
            c = np.asarray(c0.get(b, np.zeros(3)), float)
            out[b] = (R_, R_ @ c + t_ - c)
        return out

    def apart(Ra, Rb):
        turn, shift = 0.0, 0.0
        for b in set(Ra) | set(Rb):
            A, ta = Ra.get(b, (I3, np.zeros(3)))
            B, tb = Rb.get(b, (I3, np.zeros(3)))
            c = (float(np.trace(A.T @ B)) - 1.0) / 2.0
            turn = max(turn, math.degrees(math.acos(max(-1.0, min(1.0, c)))))
            shift = max(shift, float(np.linalg.norm(ta - tb)))
        return turn, shift
    # (the pose the motion begins from - the model as it stands - is always one of them: a page shows that pose
    # exactly, not a pose between the frames either side of it)
    pick = [seq[0]]
    last = rot(seq[0])
    for fr in seq[1:-1]:
        R_ = rot(fr)
        tn, sh = apart(last, R_)
        if tn >= MAX_TURN_DEG or sh >= MAX_SHIFT_LDU or fr[2] == 0:
            pick.append(fr)
            last = R_
    pick.append(seq[-1])
    if len(pick) > max_frames:
        step = math.ceil(len(pick) / max_frames)
        thin = pick[:-1:step] + [pick[-1]]
        zero = [fr for fr in pick if fr[2] == 0 and fr not in thin][:1]
        pick = sorted(thin + zero, key=lambda fr: fr[0]) if zero else thin
    from ..motion import _mat
    mats = np.zeros((len(pick), len(moving), 12), np.float32)
    # how far each loop has run at each frame kept: its wheel's turn, counted on from the pose the motion
    # begins at (a turn read off one frame alone is only known to within whole turns)
    col = {ii: j for j, ii in enumerate(moving)}
    runs_on = []
    for lp, (kw, o, uw, per_turn, dirn) in carried:
        raw, ok = [], True
        for q, way, i in pick:
            k = runs[way]
            T = k["frames"][i][1]
            b = k["body_k"].get(kw)
            if b in T:
                ok = ok and _spins_in_place(T[b][0], T[b][1], o, uw)
                raw.append(_tr.turned_about(T[b][0], uw))
            else:
                raw.append(0.0)
        if not ok:
            runs_on.append(None)                    # (a wheel that is itself carried about: the links stay)
            continue
        z = next((n for n, fr in enumerate(pick) if fr[2] == 0), 0)
        ang = list(raw)
        for n in range(z + 1, len(raw)):
            ang[n] = ang[n - 1] + (raw[n] - raw[n - 1] + math.pi) % (2 * math.pi) - math.pi
        for n in range(z - 1, -1, -1):
            ang[n] = ang[n + 1] + (raw[n] - raw[n + 1] + math.pi) % (2 * math.pi) - math.pi
        runs_on.append([dirn * a * per_turn / (2 * math.pi) for a in ang])
    rods = []
    qs = []
    for fi, (q, way, i) in enumerate(pick):
        k = runs[way]
        T = k["frames"][i][1]
        bk, ins_ = k["body_k"], k["insts"]
        for j, ii in enumerate(moving):
            b = bk.get(ii)
            M = _mat(T[b]) @ ins_[ii].m if b in T else ins_[ii].m
            mats[fi, j] = np.asarray(M[:3, :4], np.float32).T.reshape(-1)
        for (lp, _), sl in zip(carried, runs_on):
            if sl is not None:
                for kk, Mk in _tr.advanced(lp, sl[fi]).items():
                    mats[fi, col[kk]] = np.asarray(Mk[:3, :4], np.float32).T.reshape(-1)
        qs.append(round(float(q), 3))
        if has_rods:
            try:
                rr = _strings.segments(s, k["mech"], insts, owners, T, model) if getattr(mdl, "strings", None) else []
                if getattr(mdl, "belts", None):
                    rr += motion.belt_rods(s, k["mech"], insts, T)
                rods.append([_rod_row(r) for r in rr if r is not None])
            except Exception:
                rods.append([])
    ends = t.get("ends", [])
    return dict(part=part, about=about, mode=mode, unit=t.get("unit"), driver=t.get("driver"),
                range=[qs[0], qs[-1]], stops=[lo, hi], free=free, step=round(step, 3),
                ends=[{k_: v for k_, v in e.items() if k_ in ("way", "at", "by", "why", "free")} for e in ends],
                q=qs, moving=moving, mats=_b64(mats), n_frames=len(qs),
                **({"rods": rods} if has_rods else {}),
                bodies=[{k_: b.get(k_) for k_ in ("parts", "what", "does", "at_the_ends", "ratio")}
                        for b in t.get("bodies", [])[:12]],
                **({"gravity": t["gravity"]} if t.get("gravity") else {}))
