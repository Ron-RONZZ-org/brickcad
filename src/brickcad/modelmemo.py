"""The step planner's, the assembly check's and the booklet check's answers for one model, kept on disk by what the
model is: a submodel that has not changed since they were last worked out is not worked out again.

A street of twelve storeys and roofs, each a submodel: plan_steps() went through every one of them (which parts the
booklet would draw hidden, and where they can go instead: 20 of its 23 seconds), assembly_check() and
make_instructions(dry_run=True) through the model they are asked of - and the designer mends one roof and asks
again. Here each such pass over one model is kept under the model's content (its parts as they stand - each one's
id, part, colour, place, step, its lines before it - its step lines, and the same of every submodel it places,
the stickers' own part files and pictures), the pass and its arguments, and brickcad's own files and the parts
library (diskmemo.version). The same model asked again gets the answer kept, and what the pass changed in the model
(the steps it gave the parts, the order they stand in) is done to it as the pass did it - checked: the model is
then what the pass left it, or it is put back and the pass made after all.

Not kept: a pass that took near its time budget (another run might have got further). BRICKCAD_MODEL_MEMO=0 turns
it off.
"""
from __future__ import annotations

import copy
import hashlib
import os
import pickle
import sqlite3
import time
import zlib
from pathlib import Path

_DB: dict = {}


def on() -> bool:
    return os.environ.get("BRICKCAD_MODEL_MEMO", "1") != "0"


def _db():
    out = Path(os.environ.get("BRICKCAD_OUT", "brickcad_out"))
    p = out / ".brickcad-cache" / "models.sqlite"
    c = _DB.get(str(p))
    if c is None:
        p.parent.mkdir(parents=True, exist_ok=True)
        c = sqlite3.connect(str(p), timeout=30, isolation_level=None, check_same_thread=False)
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("CREATE TABLE IF NOT EXISTS memo (key TEXT PRIMARY KEY, value BLOB, used REAL)")
        _DB[str(p)] = c
    return c


def digest(s, mname: str, _seen: dict | None = None) -> str:
    """The model as it stands - its parts and steps, and those of every submodel it places - as one short name."""
    seen = {} if _seen is None else _seen
    if mname in seen:
        return seen[mname]
    seen[mname] = "(placed in itself)"
    mdl = s.models[mname]
    h = hashlib.sha1()
    h.update(repr((mname, mdl.display, mdl.end_step, sorted(mdl.step_lines.items()))).encode())
    emb = getattr(s, "embedded", {}) or {}
    for r in mdl.refs:
        h.update(repr((r.id, r.name, r.color, r.step, r.note, tuple(r.pre or ()))).encode())
        h.update(r.m.tobytes())
        if r.name in s.models:
            h.update(digest(s, r.name, seen).encode())
        elif r.name in emb:
            h.update(repr(emb[r.name]).encode())
    seen[mname] = h.hexdigest()
    return seen[mname]


def _base(s) -> str:
    from . import diskmemo
    h = hashlib.sha1(diskmemo.version(s.lib).encode())
    db = getattr(s, "data_blocks", None)
    if db:
        h.update(repr(db).encode())
    return h.hexdigest()


def key(s, mname: str, what: str, args) -> str:
    h = hashlib.sha1()
    for x in (_base(s), what, repr(args), digest(s, mname)):
        h.update(str(x).encode())
        h.update(b"\0")
    return h.hexdigest()


def get(k):
    try:
        row = _db().execute("SELECT value FROM memo WHERE key=?", (k,)).fetchone()
    except sqlite3.Error:
        return None
    return pickle.loads(zlib.decompress(row[0])) if row else None


def put(k, value):
    try:
        _db().execute("INSERT OR REPLACE INTO memo VALUES (?, ?, ?)",
                      (k, zlib.compress(pickle.dumps(value, protocol=5), 1), time.time()))
    except (sqlite3.Error, pickle.PicklingError, TypeError, AttributeError):
        pass


def _steps_of(s) -> dict:
    """What a pass may change: every model's parts' order and steps, and its step lines."""
    return {n: ([r.id for r in md.refs], [r.step for r in md.refs], dict(md.step_lines), md.end_step)
            for n, md in s.models.items()}


def _set_steps(s, st: dict):
    for n, (ids, steps, lines, end) in st.items():
        md = s.models[n]
        by = {r.id: r for r in md.refs}
        md.refs[:] = [by[i] for i in ids]
        for r, k in zip(md.refs, steps):
            r.step = k
        md.step_lines = dict(lines)
        md.end_step = end
    s._doc_cache = None


def _under(s, mname: str) -> list:
    """The model and every submodel it places, at any depth."""
    seen, todo = [mname], [mname]
    while todo:
        for r in s.models[todo.pop()].refs:
            if r.name in s.models and r.name not in seen:
                seen.append(r.name)
                todo.append(r.name)
    return seen


def run(s, mname: str, what: str, args, work, budget: float = 60.0, changes: bool = False):
    """work() - a pass over the model `mname` (with its submodels) - or its answer kept from before. changes: the
    pass may change the parts' steps and order in them (and take an undo snapshot first), and that is kept with
    it; a pass that changed anything else, or any other model, is not kept."""
    if not on():
        return work()
    try:
        k = key(s, mname, what, args)
    except Exception:
        return work()
    hit = get(k)
    if hit is not None:
        if not changes:
            return copy.deepcopy(hit["answer"])
        keep_models = copy.deepcopy(s.models)
        try:
            if hit["snapshots"]:
                s._snapshot()
            _set_steps(s, hit["steps"])
            if digest(s, mname) == hit["after"]:
                return copy.deepcopy(hit["answer"])
        except Exception:
            pass
        # (not what the pass left: put back, and made after all)
        s.models = keep_models
        s._doc_cache = None
    before = _steps_of(s) if changes else None
    n_snap = [0]
    if changes:
        orig = s._snapshot

        def counted():
            n_snap[0] += 1
            return orig()
        s._snapshot = counted
    t = time.time()
    try:
        out = work()
    finally:
        if changes:
            del s._snapshot
    took = time.time() - t
    if took < 0.4 * budget:
        try:
            val = dict(answer=copy.deepcopy(out))
            if changes:
                after = _steps_of(s)
                sub = set(_under(s, mname))
                if set(after) != set(before) or any(after[n] != before[n] for n in after if n not in sub):
                    return out
                val.update(snapshots=n_snap[0], steps={n: after[n] for n in sub}, after=digest(s, mname))
            put(k, val)
        except Exception:
            pass
    return out
