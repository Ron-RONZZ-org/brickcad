"""What the person does to the model in brickcad studio: the page's editing buttons, on the session an agent may be
working in too (the server takes them one at a time, between the agent's tool calls).

Each request is one step of the session's history - undo takes it back whole, however many parts it moved - and
changes(since=rev) tells an agent what the person did. Poses are in the frame of the model the page shows (LDraw
units, -y up); a part inside a placed submodel ("p4.p2", as the page names it) is edited in that submodel, so
every copy of the submodel changes with it."""
from __future__ import annotations

import collections
import json
import math
from pathlib import Path

import numpy as np


def edit(st, s, req: dict) -> dict:
    op = req.get("op")
    fn = OPS.get(op)
    if fn is None:
        raise ValueError(f"unknown edit {op!r}")
    model = req.get("model") or None
    if model is not None and s._model_name(model) not in s.models:
        raise KeyError(f"no model {model!r} in this document")
    out = fn(st, s, req, model) or {}
    out.setdefault("ok", True)
    out["rev"] = s.rev
    return out


def _ids(req, what="part") -> list[str]:
    ids = req.get("ids")
    if ids is None and req.get("id"):
        ids = [req["id"]]
    ids = [str(i) for i in (ids or [])][:500]
    if not ids:
        raise ValueError(f"no {what} picked")
    return ids


def _distinct(s, ids, model, moved: bool = True) -> list[str]:
    """The ids with one for each line of the file: a part picked in two copies of a submodel ("p69.p68" and
    "p70.p68") is one part of that submodel, to be moved once; a sticker picked with the part it is on goes
    with that part (moved by itself as well, it would go twice as far) - when it is `moved`: recoloured, it is
    one of them."""
    out, seen = [], set()
    for i in ids:
        key = i
        if "." in i:
            top, inner = i.split(".", 1)
            try:
                key = (s.find(top, model).name, inner)
            except KeyError:
                pass
        if key not in seen:
            seen.add(key)
            out.append(i)
    if len(out) > 1 and moved:
        on = s.stuck_deep(model)
        mine = set(out)
        out = [i for i in out if on.get(i) not in mine]
    return out


def _world(s, rid: str, model) -> np.ndarray:
    """Part `rid` as it stands in the model shown - one inside a placed submodel too."""
    if "." in rid:
        insts, owners = s._instances_of(s._model_name(model) if model else s.main)
        for ins, o in zip(insts, owners):
            if o == rid:
                return np.asarray(ins.m, float)
        raise KeyError(f"no part {rid!r}")
    return np.asarray(s.find(rid, model).m, float)


def _verdict(s, ids, model) -> dict:
    v = s.verdict(ids, model)
    return {k: v[k] for k in ("joined", "collisions", "misaligned", "joined_to_main", "pieces", "not_joined_yet",
                              "ok", "error", "warnings") if k in v}


def _rotation(axis, deg: float) -> np.ndarray:
    a = np.asarray(axis, float)
    n = float(np.linalg.norm(a))
    if n < 1e-9:
        raise ValueError("no axis to turn about")
    a = a / n
    t = math.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K
    # (a quarter turn about an axis of the model is exact: 0 and 1, not 6e-17)
    return np.where(np.abs(R - np.round(R)) < 1e-9, np.round(R), R)


def _square(R) -> np.ndarray:
    """An orientation that is square to the model's axes to within 1e-4 written exactly (0 and 1, as a seat's
    2.6e-6 would otherwise stay in the file); any other left as it is."""
    Q = np.round(R)
    if np.all(np.abs(R - Q) < 1e-4) and abs(abs(float(np.linalg.det(Q))) - 1) < 1e-9:
        return Q
    return R


def _box(scope, part: str, M) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = scope.flat(part).bbox()
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    w = c @ np.asarray(M, float)[:3, :3].T + np.asarray(M, float)[:3, 3]
    return w.min(0), w.max(0)


# ---------------------------------------------------------------------------------------------- the edits
def _move(st, s, req, model):
    ids = _ids(req)
    by = [float(v) for v in req["by"]]
    with s.one_step():
        for i in _distinct(s, ids, model):
            s.move(i, by=by, model=model)
    return dict(verdict=_verdict(s, ids, model))


def _rotate(st, s, req, model):
    """Turn the parts a quarter (or `deg`) about `axis`: one part about its own origin (where LDraw puts a part's
    pivot), several about their middle, on the half-stud grid."""
    ids = _ids(req)
    R = _rotation(req.get("axis", [0, -1, 0]), float(req.get("deg", 90)))
    poses = {i: _world(s, i, model) for i in _distinct(s, ids, model)}
    if len(poses) == 1:
        p = next(iter(poses.values()))[:3, 3].copy()
    else:
        c = np.mean([M[:3, 3] for M in poses.values()], axis=0)
        p = np.array([round(c[0] / 10) * 10, round(c[1] / 4) * 4, round(c[2] / 10) * 10], float)
    with s.one_step():
        for i, M in poses.items():
            N = M.copy()
            N[:3, :3] = _square(R @ M[:3, :3])
            N[:3, 3] = np.round(R @ (M[:3, 3] - p) + p, 4)
            s.move(i, m=N, model=model)
    return dict(verdict=_verdict(s, ids, model))


def _remove(st, s, req, model):
    ids = _ids(req)
    with s.one_step():
        # (a part inside a submodel before the submodel's own placement, if both were picked)
        for i in sorted(_distinct(s, ids, model), key=lambda x: -x.count(".")):
            try:
                s.remove(i, model)
            except KeyError:
                if "." not in i or i.split(".")[0] not in ids:
                    raise
    return dict(removed=ids)


def _recolor(st, s, req, model):
    ids = _ids(req)
    color = req["color"]
    with s.one_step():
        for i in _distinct(s, ids, model, moved=False):
            s.recolor(i, color, model)
    return dict(recoloured=ids, colour=s.lib.colours.name(s._color(color)))


def _add(st, s, req, model):
    """A part put down by itself: where `at` says, or on the desk beside the model (at the origin in an empty
    one) - to be moved into place, or snapped."""
    part = req["part"]
    color = req.get("color", 16)
    at = req.get("at")
    if at is None:
        at = _beside(s, part, model)
    rid = s.add(part, color, at=[float(v) for v in at], model=model)
    return dict(id=rid, verdict=_verdict(s, [rid], model))


def _beside(s, part: str, model) -> list[float]:
    mname = s._model_name(model) if model else s.main
    insts, _ = s._instances_of(mname)
    if not insts:
        return [0.0, 0.0, 0.0]
    scope = s.doc().scope
    plo, phi = _box(scope, s._part_name(part), np.eye(4))
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for ins in insts:
        a, b = _box(scope, ins.part, ins.m)
        lo, hi = np.minimum(lo, a), np.maximum(hi, b)
    # two studs to the right of the model, its underside on the model's floor (-y is up), on the stud grid
    x = math.ceil((hi[0] + 40 - plo[0]) / 20 - 1e-6) * 20
    z = round(((lo[2] + hi[2]) - (plo[2] + phi[2])) / 2 / 20) * 20
    return [float(x), float(hi[1] - phi[1]), float(z)]


def _seats(st, s, req, model):
    """Where the chosen part can go on the picked parts: up to 12 seats, each a pose the page draws as a ghost;
    attach takes one."""
    from .meshes import mesh_key
    part = req["part"]
    color = req.get("color", 16)
    onto = _ids(req, "part to put it on")
    ss = s.seats(part, onto=onto, color=color, model=model, limit=int(req.get("limit", 12)), budget=8.0)
    st.seats = dict(part=part, color=color, seats=ss, rev=s.rev, model=model, session=id(s))
    rows = []
    for k, q in enumerate(ss):
        kinds = collections.Counter(str(j["kind"]) for j in q.joints)
        M = np.asarray(q.m, float)
        rows.append(dict(i=k, joints=len(q.joints), to=sorted({str(j["to"]) for j in q.joints}), kinds=dict(kinds),
                         at=[round(float(v), 1) for v in M[:3, 3]], m=[round(float(v), 5) for v in M.T.ravel()]))
    return dict(seats=rows, key=mesh_key(s.doc().scope, s._part_name(part)),
                why=getattr(s, "seats_info", {}).get("why", "") if not rows else "")


def _attach(st, s, req, model):
    got = getattr(st, "seats", None)
    if not got or got["rev"] != s.rev or got["session"] != id(s) or got["model"] != model:
        raise ValueError("the model has changed since the seats were listed: list them again")
    k = int(req["seat"])
    if not 0 <= k < len(got["seats"]):
        raise IndexError(f"no seat {k}")
    rid = s.add(got["part"], req.get("color", got["color"]), m=got["seats"][k].m, model=model)
    st.seats = None
    return dict(id=rid, verdict=_verdict(s, [rid], model))


def _snap(st, s, req, model):
    rid = _ids(req)[0]
    out = s.snap(rid, model=model)
    if out.get("error"):
        raise ValueError(out["error"])
    return dict(snap={k: v for k, v in out.items() if k != "verdict"}, verdict=_verdict(s, [rid], model))


def _swing(st, s, req, model):
    """Turn a part on its joint with another (a hinge, a pin, an axle) - and what hangs on it."""
    rid = _ids(req)[0]
    out = s.turn(rid, str(req["about"]), float(req.get("deg", 15)), model,
                 until_contact=bool(req.get("until_contact", False)))
    if out.get("error"):
        raise ValueError(out["error"])
    return dict(turn={k: v for k, v in out.items() if k in ("turned", "axis", "moved", "stopped_by_contact",
                                                            "touched", "locked", "note")},
                verdict=_verdict(s, [rid], model))


def _state(s, model) -> dict:
    try:
        return {r.id: (r.name, int(r.color), np.round(np.asarray(r.m, float), 3).tobytes()) for r in s.model(model).refs}
    except KeyError:
        return {}


def _undo(st, s, req, model, redo=False):
    """Undo (or redo) the last change - whoever made it: the session's history is the agent's too. Says which
    parts of the model shown it brought back, moved or recoloured."""
    before = _state(s, model)
    ok = s.redo() if redo else s.undo()
    after = _state(s, model)
    return dict(ok=ok, touched=[i for i, v in after.items() if before.get(i) != v][:200])


def _redo(st, s, req, model):
    return _undo(st, s, req, model, redo=True)


def _check(st, s, req, model):
    return dict(check=s.check(model))


def _verdict_op(st, s, req, model):
    return dict(verdict=_verdict(s, _ids(req), model))


def _search(st, s, req, model):
    return json.loads(st.m.parts_search(str(req.get("q", "")), limit=int(req.get("limit", 30))))


def _colours(st, s, req, model):
    return json.loads(st.m.colours(part=str(req.get("part", "")), limit=int(req.get("limit", 40))))


def _save(st, s, req, model):
    """Save the model: where it was saved before, or where the person says - a name alone goes into the folder
    brickcad works in (an agent's project; the suggestion is a name not taken there). Another file already there is
    replaced only when the person says so (replace=true)."""
    path = req.get("path") or None
    if path is None and s.path is None:
        # (a model opened from a file in that folder: that file - saved over it once the person says so; one
        # opened from elsewhere, or a new one: a name of its own there)
        here, src = st.m._here().resolve(), getattr(s, "source", None)
        if src is not None and Path(src).suffix.lower() in (".mpd", ".ldr") and Path(src).resolve().is_relative_to(here):
            suggest = Path(src).resolve()
        else:
            suggest = _free(here / f"{Path(src).stem if src is not None else Path(s.main).stem}.mpd")
        return dict(ok=False, need_path=True, suggest=str(suggest))
    p = Path(path).expanduser() if path else Path(s.path)
    if not p.is_absolute():
        p = st.m._here() / p
    if p.suffix.lower() not in (".mpd", ".ldr"):
        p = p.with_suffix(".mpd")
    if not p.parent.is_dir():
        raise FileNotFoundError(f"no folder {p.parent}")
    if p.exists() and not req.get("replace") and (s.path is None or p.resolve() != Path(s.path).resolve()):
        return dict(ok=False, exists=True, path=str(p))
    return dict(saved=str(Path(s.save(p)).resolve()))


def _free(p: Path) -> Path:
    """`p`, or p's name with -2, -3 ... when that file is there already."""
    k = 2
    q = p
    while q.exists():
        q = p.with_name(f"{p.stem}-{k}{p.suffix}")
        k += 1
    return q


def _code_of(s, v):
    """A colour as the page's palette knows it: an LDraw code - or "#RRGGBB" / "clear", as it was given."""
    if v in (None, ""):
        return None
    t = str(v).strip()
    if t.startswith("#") or t.lower() in ("clear", "none", "transparent"):
        return t
    try:
        return int(s.lib.colours.find(t))
    except (KeyError, ValueError):
        return None


def _sticker_faces(st, s, req, model):
    """The faces of the picked part a sticker can go on (Session.sticker_faces) - or, the picked part being a
    sticker, how it was put on (Session.sticker_info, its colours as codes) and the faces of the part it is on."""
    rid = _ids(req)[0]
    from ..ldraw import role
    _, r, _ = s.locate(rid, model)
    if role(r.name, s.doc().scope.file(r.name), s.lib) == "sticker":
        info = s.sticker_info(rid, model)
        d = info.get("design") or {}
        if d:
            info["colours"] = dict(background=_code_of(s, d.get("background", "White")),
                                   ink=_code_of(s, d.get("color", "Black")))
        out = dict(sticker=info)
        if info.get("on"):
            out.update(s.sticker_faces(info["on"], model))
        return out
    return s.sticker_faces(rid, model)


def _sticker(st, s, req, model):
    """A sticker put on a face of the picked part, drawn from the person's words and colours - or, `replace`
    naming a sticker, that one drawn again (its face, place and turn kept unless given): one step either way."""
    rep = req.get("replace")
    on = req.get("on")
    kw = {}
    old_design = {}
    if rep:
        info = s.sticker_info(str(rep), model)
        on = on or info.get("on")
        kw = dict(face=info.get("face"), at=info.get("at"), turn=info.get("turn", 0))
        if info.get("size"):
            kw["size"] = info["size"]           # (its size on its face: drawn again, as large as it was)
        old_design = {k: v for k, v in (info.get("design") or {}).items() if k not in ("text", "size")}
    if not on:
        raise ValueError("pick the part to put the sticker on")
    if req.get("face") not in (None, "") and kw.get("face") not in (None, str(req["face"])):
        # (drawn again on another face: where it was on the old one, and its turn there, mean nothing on this one)
        for k in ("at", "turn", "size"):
            kw.pop(k, None)
    for k in ("face", "at", "turn", "size"):
        if req.get(k) not in (None, ""):
            kw[k] = req[k]
    text = str(req.get("text") or "")
    # (drawn again: what the panel has no field for - shapes, a picture, padding, alignment, weight, a border's
    # width - as it was; what the panel says, as it says)
    design = dict(old_design)
    for k in ("background", "font", "align"):
        if req.get(k) not in (None, ""):
            design[k] = req[k]
    if req.get("ink") not in (None, ""):
        design.pop("color", None)
        design["ink"] = req["ink"]
    for k in ("bold", "vertical"):
        if k in req and req[k] is not None:
            design[k] = bool(req[k])
    if "border" in req:
        if req["border"]:
            if req["border"] is not True:
                design["border"] = req["border"]
            elif not design.get("border"):
                design["border"] = design.get("ink") or design.get("color") or "Black"
        else:
            design.pop("border", None)
    design.setdefault("background", "White")
    with s.one_step():
        if rep:
            s.remove(str(rep), model)
        out = s.stick(str(on), text=text, model=model, **kw, **design)
    return dict(id=out["sticker"], face=out["face"], size=out["size"],
                **{k: out[k] for k in ("covered_by", "overhang", "over_stickers", "characters_no_font_has") if k in out})


OPS = dict(move=_move, rotate=_rotate, remove=_remove, recolor=_recolor, add=_add, seats=_seats, attach=_attach,
           snap=_snap, swing=_swing, undo=_undo, redo=_redo, check=_check, verdict=_verdict_op, search=_search,
           colours=_colours, save=_save, sticker_faces=_sticker_faces, sticker=_sticker)
