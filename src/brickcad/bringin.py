"""Bring a model from another file into the scene: its main model becomes a submodel placed at a plot, with every
submodel and sticker it carries. Several designers on one scene (round 33: a city centre's site planner lays the
streets and the plots, a builder each builds a block in a file of their own, then each block is brought in at its
plot) - until now a model from another file could only be rebuilt by hand, part by part.

The brought file's names that the scene already uses are renamed (`renamed`), and every brickcad id in it is
given anew after the scene's own, so the comment lines that name parts (the stickers' parts, named poses, parts
meant to lie loose) go on naming the same parts."""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from .ldraw import norm_name


def _rot_y(turn) -> np.ndarray:
    """A quarter turn about the vertical as add_part's turn="y90" makes it: +x to -z, +z to +x."""
    t = int(turn) % 360
    if t % 90:
        raise ValueError("turn is 0, 90, 180 or 270")
    c, s_ = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}[t]
    return np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]], float)


def _blocks(text: str, fname: str) -> list[str]:
    """The names of a file's blocks (0 FILE / 0 !DATA) as written, the main first."""
    out = []
    for raw in text.splitlines():
        st = raw.strip()
        if st.startswith("0 FILE ") or st.startswith("0 !DATA "):
            out.append(st.split(None, 2)[2].strip())
    return out or [fname]


def bring_in(s, path, cell=None, level=0, turn=0, name="", model=None, step=0) -> dict:
    from .session import Session
    p = Path(str(path)).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"no file {p}")
    if p.suffix.lower() not in (".mpd", ".ldr", ".dat"):
        raise ValueError("path: an .mpd or .ldr file (a Studio .io: open_model it and save_model it as .mpd first)")
    text = p.read_text(encoding="utf-8", errors="replace").lstrip("﻿")
    scene = s._model_name(model) if model else s.main
    if scene not in s.models:
        raise KeyError(f"no model {model!r} here")
    # what the file holds: its models, the parts it carries (stickers), its data blocks
    t0 = Session(lib=s.lib, analyzer=s.an)
    t0.dirs = [p.resolve().parent]
    t0._load_text(text, p.name)
    if not t0.main or t0.main not in t0.models:
        raise ValueError(f"{p.name}: no model in it")
    data0 = {norm_name(d): d for d, _b, _n in getattr(t0, "data_blocks", [])}
    used = set(s.models) | set(s.embedded) | {norm_name(d) for d, _b, _n in getattr(s, "data_blocks", [])}
    stem = re.sub(r"[^a-z0-9_-]+", "-", norm_name(name or p.stem).removesuffix(".ldr").removesuffix(".mpd")).strip("-") \
        or "brought"
    new_main = stem + ".ldr"
    k = 2
    while new_main in used:
        new_main = f"{stem}-{k}.ldr"
        k += 1
    rename = {t0.main: new_main}
    taken = used | {new_main}

    def fresh(n):
        base = f"{stem}-{n}"
        x, j = base, 2
        while x in taken:
            stem_, dot, ext = base.rpartition(".")
            x = f"{stem_}-{j}.{ext}" if dot else f"{base}-{j}"
            j += 1
        taken.add(x)
        return x
    for n in t0.models:
        if n != t0.main and n in used:
            rename[n] = fresh(n)
    for n, body in t0.embedded.items():
        if n in s.embedded and s.embedded[n] != body:
            rename[n] = fresh(n)
    for n in data0:
        if n in used and not any(norm_name(d) == n and b == next(b_ for d_, b_, _ in t0.data_blocks if norm_name(d_) == n)
                                 for d, b, _ in getattr(s, "data_blocks", [])):
            rename[n] = fresh(n)
    # every brickcad id in it anew, after the scene's own: each moved on by one number, the scene's count - a
    # script that kept the file's ids finds each part again by adding it (they were given in a row before, and
    # a harbour's designer worked out from a count where the crane's crank and drum had gone; round 33)
    ids_in = sorted({int(x) for x in re.findall(r"^\s*0 !BRICKCAD ID p(\d+)", text, flags=re.M)})
    base_n = s._n
    idmap = {f"p{k_}": f"p{base_n + k_}" for k_ in ids_in}
    rn = lambda nm: rename.get(norm_name(nm), nm)
    out_lines = []
    for raw in text.splitlines():
        st = raw.strip()
        if st.startswith("0 FILE ") or st.startswith("0 !DATA "):
            head, nm = st.split(None, 2)[:2], st.split(None, 2)[2]
            raw = " ".join(head) + " " + rn(nm)
        elif st.startswith("0 Name:"):
            nm = st[len("0 Name:"):].strip()
            raw = "0 Name: " + rn(nm)
        elif st.startswith("1 "):
            w = st.split(None, 14)
            if len(w) == 15 and norm_name(w[14]) in rename:
                raw = " ".join(w[:14]) + " " + rename[norm_name(w[14])]
        elif st.startswith("0 !BRICKCAD "):
            raw = re.sub(r"\bp\d+\b", lambda mo: idmap.get(mo.group(0), mo.group(0)), raw)
        elif st.startswith("0 !TEXMAP ") or st.startswith("0 PE_TEX_PATH"):
            w = raw.rsplit(None, 1)
            if len(w) == 2 and norm_name(w[1]) in rename:
                raw = w[0] + " " + rename[norm_name(w[1])]
        out_lines.append(raw)
    if not any(l.strip().startswith("0 FILE ") for l in out_lines):
        out_lines = ["0 FILE " + new_main] + out_lines           # (a single .ldr: one block, under its new name)
    t = Session(lib=s.lib, analyzer=s.an)
    t.dirs = [p.resolve().parent]
    t._n = base_n + (max(ids_in) if ids_in else 0)
    t._load_text("\n".join(out_lines) + "\n", new_main)
    if new_main not in t.models:
        raise ValueError(f"{p.name}: its main model was not read")
    # into the scene: one change undo() takes back
    s._snapshot()
    for n, mdl in t.models.items():
        s.models[n] = mdl
        mdl.carriers_todo = True
    for n, body in t.embedded.items():
        if n not in s.embedded:
            s.embedded[n] = body
            s.embedded_names = getattr(s, "embedded_names", {})
            s.embedded_names[n] = getattr(t, "embedded_names", {}).get(n, n)
            s.embedded_nofile = getattr(s, "embedded_nofile", {})
            s.embedded_nofile[n] = getattr(t, "embedded_nofile", {}).get(n, True)
    s.data_blocks = getattr(s, "data_blocks", [])
    have = {norm_name(d) for d, _b, _n in s.data_blocks}
    for d, b, nf in getattr(t, "data_blocks", []):
        if norm_name(d) not in have:
            s.data_blocks.append((d, b, nf))
    s._n = max(s._n, t._n)
    s._doc_cache = None
    # where it goes: its footprint's least corner at `cell`, its level 0 at `level`
    insts = [i_ for i_ in s._item(new_main, 16) if i_.role in ("part", "chain")]
    if not insts:
        raise ValueError(f"{p.name}: no part in its main model")
    los, his = [], []
    for i_ in insts:
        # (its shape as it lies, as review() measures what reaches past a base: the box of a part turned some way
        # round its own box's corners is larger - the campus's blocks A, G and H came in a row past their plots,
        # [96, -1], with nothing past them by review(); round 35)
        p_ = s._hull(i_.part)
        if not len(p_):
            p_ = np.zeros((1, 3))
        w = p_ @ i_.m[:3, :3].T + i_.m[:3, 3]
        los.append(w.min(0))
        his.append(w.max(0))
    lo, hi = np.min(los, 0), np.max(his, 0)
    # (half an LDU past a cell's edge is not a row more - review() and the scene tools say "past the base" from
    # half an LDU on: a city centre's block came in a row larger for a figure's hand 0.4 LDU over; round 33)
    a0, a1 = math.floor(lo[0] / 20 + 0.025), math.ceil(hi[0] / 20 - 0.025) - 1
    b0, b1 = math.floor(lo[2] / 20 + 0.025), math.ceil(hi[2] / 20 - 0.025) - 1
    R = _rot_y(turn)
    corners = np.array([[20.0 * a0, 0, 20.0 * b0], [20.0 * (a1 + 1), 0, 20.0 * (b1 + 1)],
                        [20.0 * a0, 0, 20.0 * (b1 + 1)], [20.0 * (a1 + 1), 0, 20.0 * b0]]) @ R.T
    if cell is not None:
        ci, ck = int(cell[0]), int(cell[1])
        T = np.array([20.0 * ci - corners[:, 0].min(), -8.0 * float(level), 20.0 * ck - corners[:, 2].min()])
    else:
        T = np.array([0.0, -8.0 * float(level), 0.0])
    m = np.eye(4)
    m[:3, :3] = R
    m[:3, 3] = T
    rid = s._add_raw(new_main, 16, m, scene, step or None)
    # its strings at the scene's level too (each part of the way by its id in the scene): a string is read in
    # the model it is noted in, and the harbour's mechanism() did not see the crane's hoist line - its hook block
    # counted as a loose piece (round 33). In the brought model they stay as they were.
    lifted = {}
    try:
        import copy as _copy
        sc_ = s.models[scene]
        s._poses(sc_)
        s._poses(s.models[new_main])
        for nm_, st_ in list(getattr(s.models[new_main], "strings", {}).items()):
            st2 = _copy.deepcopy(st_)
            st2["path"] = [f"{rid}.{x_}" for x_ in st_["path"]]
            nm2, j_ = nm_, 2
            while nm2 in sc_.strings:
                nm2, j_ = f"{nm_}_{j_}", j_ + 1
            sc_.strings[nm2] = st2
            lifted[nm2] = st2["path"]
        if lifted:
            s._mech_cache = s._mech_cache_road = s._mech_cache_slide = s._parts_cache = None
    except Exception:
        lifted = {}
    c2 = corners + T
    ni, nk = int(round((c2[:, 0].max() - c2[:, 0].min()) / 20)), int(round((c2[:, 2].max() - c2[:, 2].min()) / 20))
    i0, k0 = int(round(c2[:, 0].min() / 20)), int(round(c2[:, 2].min() / 20))
    n_parts = len(insts)
    from . import stickers as _stk
    out = dict(brought=new_main, id=rid, into=scene, path=str(p),
               submodels=sorted(n for n in t.models if n != new_main),
               stickers=sorted(n for n in t.embedded if n.startswith(_stk.PREFIX)),
               footprint=[[i0, k0], [i0 + ni - 1, k0 + nk - 1]], level=level, turn=int(turn) % 360,
               renamed={norm_name(k_): v for k_, v in rename.items() if k_ != t0.main})
    if idmap:
        k1 = ids_in[0]
        out["ids_anew"] = dict(add=base_n, n=len(idmap),
                               what=f"each id of the file is {base_n} on: p{k1} of the file is p{k1 + base_n} in "
                                    f"{new_main}, {rid}.p{k1 + base_n} in {scene} (a part in one of its submodels: "
                                    f"each id of its dotted path so)")
    if lifted:
        out["strings"] = dict(names=sorted(lifted), what=f"its strings, noted in {scene} too by the ids there: "
                                                          f"mechanism() and drive() of {scene} follow them")
    out["parts"] = n_parts
    try:
        # what makes the footprint larger than the block's own base: by id in the scene, and how far
        from .mcp_server import _past_the_base
        past_ = _past_the_base(s, new_main)
    except Exception:
        past_ = None
    if past_:
        out["reaches_past_its_base"] = dict(
            n=past_["n"], parts=[dict(x, id=f"{rid}.{x['id']}") for x in past_["parts"][:8]],
            what=f"{past_['what']}: the footprint is the box of all its parts, these with it")
    return out
